"""Обучение с нуля (случайные веса).

Одна видеокарта или процессор:  python -m net.train --data /tmp/bdd_yolo --out runs/scratch
Две видеокарты (DDP):           torchrun --nproc_per_node 2 -m net.train --data ... --out ...

Обучение ограничено временем (--hours), а не эпохами: learning rate идёт по доле израсходованного
времени, мозаика выключается на последних 10%, эпоха не начинается, если не успеет закончиться.
После каждой эпохи: валидация EMA-модели, last.pt / best.pt / results.csv, при --hf-repo — загрузка на HF.
"""
import argparse
import copy
import csv
import math
import os
import threading
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from net.data import BDD, CLASSES, collate, frame_size, list_images, worker_init
from net.loss import DetLoss
from net.metrics import evaluate, table
from net.model import Detector


def parser():
    """Общие аргументы; net.tpu_train добавляет к ним свои."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="папка с images/{train,val} и labels/{train,val}")
    p.add_argument("--out", default="runs/scratch")
    p.add_argument("--imgsz", type=int, default=960, help="ширина входа; высота — 9/16, кратно 32")
    p.add_argument("--batch", type=int, default=32, help="суммарный на все видеокарты")
    p.add_argument("--hours", type=float, default=10.5)
    p.add_argument("--epochs", type=int, default=1000, help="верхняя граница; обычно раньше кончается время")
    p.add_argument("--workers", type=int, default=2, help="загрузчиков на процесс")
    p.add_argument("--width", type=float, default=0.5)
    p.add_argument("--depth", type=float, default=0.33)
    p.add_argument("--lr0", type=float, default=0.01)
    p.add_argument("--lrf", type=float, default=0.01, help="lr в конце = lr0 · lrf")
    p.add_argument("--warmup", type=float, default=3, help="эпох разогрева")
    p.add_argument("--close-mosaic", type=float, default=0.1, help="доля времени в конце без мозаики")
    p.add_argument("--train-limit", type=int, default=0, help="взять только первые N кадров (проверка)")
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="продолжить с <out>/last.pt")
    p.add_argument("--hf-repo", default="", help="репозиторий HF для весов после каждой эпохи")
    return p


class EMA:
    """Экспоненциальное среднее весов: оценивается и сохраняется оно, а не текущие веса — у него ниже шум SGD.
    Коэффициент растёт от 0 к decay, чтобы в начале среднее не тянуло к случайной инициализации."""

    def __init__(self, model, decay=0.9999, tau=2000, updates=0):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.updates = updates
        self.decay = lambda x: decay * (1 - math.exp(-x / tau))

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay(self.updates)
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)


def param_groups(model, wd):
    """Без weight decay — веса BatchNorm и смещения: их уменьшение не борется с переобучением, а ломает нормировку."""
    bn, weights, biases = [], [], []
    for m in model.modules():
        for name, p in m.named_parameters(recurse=False):
            if name == "bias":
                biases.append(p)
            elif isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                bn.append(p)
            else:
                weights.append(p)
    return [{"params": bn, "weight_decay": 0.0}, {"params": weights, "weight_decay": wd}, {"params": biases, "weight_decay": 0.0}]


def upload(repo, files):
    def job():
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            for f in files:
                api.upload_file(path_or_fileobj=str(f), path_in_repo=f"train/{f.name}", repo_id=repo, repo_type="model")
        except Exception as e:  # обучение не должно падать из-за сети
            print("HF:", e, flush=True)
    t = threading.Thread(target=job, daemon=True)
    t.start()
    return t


def main():
    a = parser().parse_args()
    ddp = "LOCAL_RANK" in os.environ
    rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", rank) if torch.cuda.is_available() else torch.device("cpu")
    amp = device.type == "cuda"
    if ddp:
        # gloo — чтобы ветку DDP можно было проверить на процессоре двумя процессами
        dist.init_process_group("nccl" if amp else "gloo")
        if amp:
            torch.cuda.set_device(rank)
    world = dist.get_world_size() if ddp else 1
    main_proc = rank == 0
    torch.manual_seed(rank)
    torch.backends.cudnn.benchmark = True  # размер входа постоянный — cuDNN подберёт самые быстрые свёртки
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    W, H = frame_size(a.imgsz)
    train_ds = BDD(list_images(Path(a.data) / "images/train", a.train_limit), (W, H), train=True)
    bs = a.batch // world
    sampler = DistributedSampler(train_ds, shuffle=True) if ddp else None
    loader = DataLoader(train_ds, bs, shuffle=sampler is None, sampler=sampler, num_workers=a.workers,
                        collate_fn=collate, pin_memory=amp, drop_last=True, worker_init_fn=worker_init)
    if main_proc:
        val_ds = BDD(list_images(Path(a.data) / "images/val", a.val_limit), (W, H))
        val_loader = DataLoader(val_ds, bs * 2, num_workers=a.workers, collate_fn=collate, pin_memory=amp,
                                worker_init_fn=worker_init)
        print(f"обучение {len(train_ds)} кадров, валидация {len(val_ds)}, вход {W}×{H}, батч {a.batch} ({world} × {bs})", flush=True)

    model = Detector(len(CLASSES), a.width, a.depth).to(device)
    ema = EMA(model) if main_proc else None
    # Шаг оптимизатора — раз в 64 кадра при любом батче; weight decay — пропорционально
    accumulate = max(round(64 / a.batch), 1)
    wd = 5e-4 * a.batch * accumulate / 64
    opt = torch.optim.SGD(param_groups(model, wd), lr=a.lr0, momentum=0.937, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    crit = DetLoss()

    start_epoch, used, best = 0, 0.0, -1.0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, used, best = ck["epoch"] + 1, ck["used"], ck["best"]
        if ema:
            ema.ema.load_state_dict(ck["ema"])
            ema.updates = ck["ema_updates"]
        if main_proc:
            print(f"продолжаем с эпохи {start_epoch + 1}, уже потрачено {used / 3600:.2f} ч", flush=True)

    raw = model
    if ddp:
        # BatchNorm по всему батчу двух карт: при 16 кадрах на карту статистика шумнее
        if amp:  # SyncBatchNorm есть только на CUDA
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model, device_ids=[rank] if amp else None)
        raw = model.module

    budget = a.hours * 3600
    nb = len(loader)
    n_warmup = max(round(a.warmup * nb), 100)
    it = start_epoch * nb
    t0 = time.time() - used
    log = out / "results.csv"
    if main_proc and not log.exists():
        log.write_text("epoch,hours,box_loss,cls_loss,lr,P,R,mAP50,mAP50-95\n")

    for epoch in range(start_epoch, a.epochs):
        t_epoch = time.time()
        train_ds.mosaic = (time.time() - t0) / budget < 1 - a.close_mosaic
        if sampler:
            sampler.set_epoch(epoch)
        model.train()
        mean = torch.zeros(2, device=device)
        t_log, n_img = time.time(), 0
        for i, (imgs, targets, _) in enumerate(loader):
            # lr линейно от lr0 к lr0·lrf по доле израсходованного времени; первые эпохи — разогрев
            prog = min((time.time() - t0) / budget, 1.0)
            lr = a.lr0 * ((1 - prog) * (1 - a.lrf) + a.lrf)
            f = min(it / n_warmup, 1.0)
            for j, g in enumerate(opt.param_groups):
                # смещения разогреваются сверху (0.1 -> lr), чтобы голова сразу сдвинулась с априорных значений
                g["lr"] = (0.1 + (lr - 0.1) * f) if j == 2 else lr * f
                g["momentum"] = 0.8 + (0.937 - 0.8) * f

            imgs = imgs.to(device, non_blocking=True).float() / 255
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp):
                cls, boxes, anchors = model(imgs)
            loss, parts = crit(cls, boxes, anchors, targets)
            # Потери на кадр умножаются на суммарный батч (как в YOLO): под это подобран lr0 = 0.01
            scaler.scale(loss * bs * world).backward()

            it += 1
            if it % accumulate == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(raw.parameters(), 10.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if ema:
                    ema.update(raw)

            mean = (mean * i + parts) / (i + 1)
            n_img += len(imgs) * world
            if main_proc and (i % 100 == 0 or i == nb - 1):
                speed = n_img / (time.time() - t_log)
                print(f"эпоха {epoch + 1} {i + 1}/{nb}  box {mean[0]:.3f} cls {mean[1]:.3f}  lr {lr:.5f}  "
                      f"{speed:.0f} кадров/с  {(time.time() - t0) / 3600:.2f} ч  мозаика {train_ds.mosaic}", flush=True)
                t_log, n_img = time.time(), 0

        stop = False
        if main_proc:
            stats = evaluate(ema.ema, val_loader, device, len(CLASSES), half=amp)
            r = stats.compute()
            print(table(r, CLASSES), flush=True)
            used = time.time() - t0
            fitness = 0.1 * r["mAP50"] + 0.9 * r["mAP"]
            ck = {"model": raw.state_dict(), "ema": ema.ema.state_dict(), "ema_updates": ema.updates,
                  "opt": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "used": used,
                  "best": max(best, fitness), "args": vars(a), "names": CLASSES}
            torch.save(ck, out / "last.pt")
            files = [out / "last.pt", log]
            if fitness > best:
                best = fitness
                torch.save({"ema": ck["ema"], "args": vars(a), "names": CLASSES, "epoch": epoch}, out / "best.pt")
                files.append(out / "best.pt")
            with log.open("a") as fh:
                csv.writer(fh).writerow([epoch + 1, f"{used / 3600:.3f}", f"{mean[0]:.4f}", f"{mean[1]:.4f}", f"{lr:.6f}",
                                         f"{r['mP']:.4f}", f"{r['mR']:.4f}", f"{r['mAP50']:.4f}", f"{r['mAP']:.4f}"])
            if a.hf_repo:
                upload(a.hf_repo, files)
            # следующая эпоха с запасом 5% должна уложиться в бюджет
            stop = used + (time.time() - t_epoch) * 1.05 > budget
            print(f"эпоха {epoch + 1}: {(time.time() - t_epoch) / 60:.1f} мин, mAP50 {r['mAP50']:.3f}, "
                  f"потрачено {used / 3600:.2f} из {a.hours} ч", flush=True)
        if ddp:
            flag = torch.tensor([float(stop)], device=device)
            dist.broadcast(flag, 0)
            stop = bool(flag.item())
        if stop:
            break

    if main_proc and a.hf_repo:
        upload(a.hf_repo, [out / "last.pt", out / "best.pt", log]).join()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
