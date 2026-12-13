"""Обучение с нуля на TPU (TorchTPU, Colab TPU v5e-1). Сеть, потери, данные и расписание — те же, что в net.train.

python -m net.tpu_train --data /content/bdd_yolo --out /content/train --batch 16 --hours 10.5

Отличия от GPU-версии — только то, что требует XLA:
- формы постоянные: цели всегда дополняются до --max-obj рамок, последний батч валидации — пустыми кадрами;
- forward + потери — один граф `torch.compile`, клиппинг + SGD + EMA — второй, forward EMA для валидации — третий;
- lr, momentum и коэффициент EMA меняются каждый шаг, поэтому идут в графы тензорами: питоновское число
  стало бы константой графа и вызывало перекомпиляцию;
- bf16 вместо fp16: GradScaler не нужен; NMS и mAP — на CPU.

Чекпоинты в том же формате, что у net.train: best.pt читают net.evaluate, net.export и sim/.
Проверка без TPU: --device cpu --backend aot_eager --strict (граф собирается так же, разрыв графа или
перекомпиляция — ошибка).
"""
import csv
import math
import os
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("TORCH_TPU_DEFER_AND_FUSE", "1")

import torch
from torch.utils.data import DataLoader

from net.data import BDD, CLASSES, collate, frame_size, list_images, worker_init
from net.loss import DetLoss
from net.metrics import Stats, postprocess, table
from net.model import Detector
from net.train import param_groups, parser, upload


class SGDEMA:
    """clip_grad_norm_ + SGD с моментом Нестерова (как torch.optim.SGD) + EMA весов одной функцией.
    lr (по группе), momentum и коэффициент EMA приходят тензорами."""

    def __init__(self, groups, ema_pairs, max_norm=10.0):
        self.params = [g["params"] for g in groups]
        self.wd = [g["weight_decay"] for g in groups]
        self.buf = [[torch.zeros_like(p) for p in g] for g in self.params]
        self.ema_pairs = ema_pairs  # (тензор EMA, тензор модели), только float — веса и статистики BatchNorm
        self.max_norm = max_norm

    @torch.no_grad()
    def step(self, lrs, momentum, ema_d):
        grads = [p.grad for g in self.params for p in g]
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(x) for x in grads]))
        coef = (self.max_norm / (norm + 1e-6)).clamp(max=1.0)
        for gi, g in enumerate(self.params):
            for p, buf in zip(g, self.buf[gi]):
                d = p.grad * coef
                if self.wd[gi]:
                    d = d + self.wd[gi] * p
                buf.mul_(momentum).add_(d)
                p.sub_(lrs[gi] * (d + momentum * buf))
        for e, s in self.ema_pairs:
            e.mul_(ema_d).add_(s.detach() * (1 - ema_d))
        return norm

    def zero_grad(self):
        for g in self.params:
            for p in g:
                p.grad = None


def float_pairs(dst, src):
    sd, ss = dst.state_dict(), src.state_dict()
    return [(sd[k], ss[k]) for k in sd if sd[k].dtype.is_floating_point]


def make_eval(model, device, backend="tpu", amp=True, fullgraph=False):
    """Оценка модели на TPU: forward одним графом, NMS и метрики на CPU. Возвращает f(loader, batch) -> Stats."""
    model = model.to(device).eval()

    def forward(imgs):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            return model(imgs.float() / 255).float()

    fwd = torch.compile(forward, backend=backend, dynamic=False, fullgraph=fullgraph)

    @torch.no_grad()
    def run(loader, batch):
        stats = Stats(model.nc)
        for imgs, targets, _ in loader:
            n = len(imgs)
            if n < batch:  # последний неполный батч дополняем пустыми кадрами, чтобы форма не менялась
                imgs = torch.cat([imgs, imgs.new_zeros(batch - n, *imgs.shape[1:])])
            out = fwd(imgs.to(device)).cpu()[:n]
            for p, t in zip(postprocess(out), targets):
                stats.add(p.numpy(), t[t[:, 0] >= 0].numpy())
        return stats

    return run


def main():
    p = parser()
    p.add_argument("--device", default="tpu")
    p.add_argument("--backend", default="tpu", help="torch.compile backend; на CPU для проверки — aot_eager")
    p.add_argument("--max-obj", type=int, default=128, help="до скольки рамок дополнять цели кадра")
    p.add_argument("--strict", action="store_true", help="разрыв графа или перекомпиляция — ошибка")
    p.add_argument("--check", type=int, default=0, help="первые N шагов печатать, конечны ли выходы, потери и градиенты")
    p.add_argument("--eager", action="store_true", help="без torch.compile (для поиска ошибок компиляции)")
    a = p.parse_args()
    device = torch.device(a.device)
    amp = device.type != "cpu"
    if a.strict:
        torch._dynamo.config.error_on_recompile = True
    compile_ = (lambda f: f) if a.eager else partial(torch.compile, backend=a.backend, dynamic=False, fullgraph=a.strict)
    torch.manual_seed(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    W, H = frame_size(a.imgsz)
    bs = a.batch
    train_ds = BDD(list_images(Path(a.data) / "images/train", a.train_limit), (W, H), train=True)
    loader = DataLoader(train_ds, bs, shuffle=True, num_workers=a.workers, collate_fn=partial(collate, max_obj=a.max_obj),
                        drop_last=True, worker_init_fn=worker_init, prefetch_factor=4 if a.workers else None)
    val_ds = BDD(list_images(Path(a.data) / "images/val", a.val_limit), (W, H))
    val_loader = DataLoader(val_ds, bs, num_workers=a.workers, collate_fn=collate, worker_init_fn=worker_init)
    print(f"обучение {len(train_ds)} кадров, валидация {len(val_ds)}, вход {W}×{H}, батч {bs}, "
          f"устройство {device}, загрузчиков {a.workers}", flush=True)

    model = Detector(len(CLASSES), a.width, a.depth)
    ema = Detector(len(CLASSES), a.width, a.depth)
    accumulate = max(round(64 / bs), 1)
    wd = 5e-4 * bs * accumulate / 64

    start_epoch, used, best, ema_updates, bufs = 0, 0.0, -1.0, 0, None
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        start_epoch, used, best, ema_updates, bufs = ck["epoch"] + 1, ck["used"], ck["best"], ck["ema_updates"], ck["opt"]
        print(f"продолжаем с эпохи {start_epoch + 1}, уже потрачено {used / 3600:.2f} ч", flush=True)
    else:
        ema.load_state_dict(model.state_dict())
    model.to(device).train()
    ema.to(device).eval()
    for q in ema.parameters():
        q.requires_grad_(False)

    opt = SGDEMA(param_groups(model, wd), float_pairs(ema, model))
    if bufs:
        for dst, src in zip(opt.buf, bufs):
            for d, s in zip(dst, src):
                d.copy_(s)
    crit = DetLoss()

    def forward_loss(imgs, targets):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            cls, boxes, anchors = model(imgs.float() / 255)
        loss, parts = crit(cls, boxes, anchors, targets)
        # для --check: конечны ли логиты и рамки, диапазон рамок
        diag = torch.stack([cls.isfinite().all().float(), boxes.isfinite().all().float(), boxes.min(), boxes.max()])
        # Потери на кадр умножаются на батч (как в YOLO): под это подобран lr0 = 0.01
        return loss * bs, parts, diag

    step_loss = compile_(forward_loss)
    step_opt = compile_(opt.step)
    validate = make_eval(ema, device, a.backend, amp, a.strict)
    t = lambda x: torch.tensor(x, dtype=torch.float32, device=device)  # noqa: E731

    budget = a.hours * 3600
    nb = len(loader)
    n_warmup = max(round(a.warmup * nb), 100)
    it = start_epoch * nb
    t0 = time.time() - used
    log = out / "results.csv"
    if not log.exists():
        log.write_text("epoch,hours,box_loss,cls_loss,lr,P,R,mAP50,mAP50-95\n")

    for epoch in range(start_epoch, a.epochs):
        if time.time() - t0 > 0.98 * budget:  # продолжение после обрыва, когда время уже израсходовано
            print("бюджет времени израсходован", flush=True)
            break
        t_epoch = time.time()
        train_ds.mosaic = (time.time() - t0) / budget < 1 - a.close_mosaic
        model.train()
        total = torch.zeros(2, device=device)
        t_log, n_img, t_wait, t_get = time.time(), 0, 0.0, time.time()
        for i, (imgs, targets, _) in enumerate(loader):
            t_wait += time.time() - t_get
            # lr линейно от lr0 к lr0·lrf по доле израсходованного времени; первые эпохи — разогрев
            prog = min((time.time() - t0) / budget, 1.0)
            lr = a.lr0 * ((1 - prog) * (1 - a.lrf) + a.lrf)
            f = min(it / n_warmup, 1.0)
            # смещения разогреваются сверху (0.1 -> lr), чтобы голова сразу сдвинулась с априорных значений
            lrs = t([lr * f, lr * f, 0.1 + (lr - 0.1) * f])
            momentum = 0.8 + (0.937 - 0.8) * f

            loss, parts, diag = step_loss(imgs.to(device), targets.to(device))
            loss.backward()
            total += parts
            it += 1
            norm = None
            if it % accumulate == 0:
                ema_updates += 1
                norm = step_opt(lrs, t(momentum), t(0.9999 * (1 - math.exp(-ema_updates / 2000))))
                if i < a.check:
                    bad = sum(int(not torch.isfinite(q).all()) for q in model.parameters())
                    print(f"    норма градиента {norm.item():.4g}, параметров с NaN после шага: {bad}", flush=True)
                opt.zero_grad()
            if i < a.check:
                d = diag.cpu().tolist()
                print(f"  check {i}: box/cls {parts.cpu().tolist()}, логиты конечны {d[0]:.0f}, рамки конечны {d[1]:.0f}, "
                      f"рамки {d[2]:.1f}…{d[3]:.1f}", flush=True)
            if epoch == start_epoch and i < 3 * accumulate:  # первые шаги — с синхронизацией: видно время компиляции
                print(f"  шаг {i}: {time.time() - t_get:.1f} с, box/cls {parts.cpu().tolist()}", flush=True)

            n_img += len(imgs)
            if i % 100 == 0 or i == nb - 1:
                mean = (total / (i + 1)).cpu()  # синхронизация раз в 100 шагов
                speed = n_img / (time.time() - t_log)
                print(f"эпоха {epoch + 1} {i + 1}/{nb}  box {mean[0]:.3f} cls {mean[1]:.3f}  lr {lr:.5f}  "
                      f"{speed:.0f} кадров/с  ожидание данных {t_wait:.0f} с  {(time.time() - t0) / 3600:.2f} ч  "
                      f"мозаика {train_ds.mosaic}", flush=True)
                t_log, n_img = time.time(), 0
            t_get = time.time()

        mean = (total / nb).cpu()
        r = validate(val_loader, bs).compute()
        print(table(r, CLASSES), flush=True)
        used = time.time() - t0
        fitness = 0.1 * r["mAP50"] + 0.9 * r["mAP"]
        cpu = lambda m: {k: v.detach().cpu() for k, v in m.state_dict().items()}  # noqa: E731
        ema_sd = cpu(ema)
        ck = {"model": cpu(model), "ema": ema_sd, "ema_updates": ema_updates,
              "opt": [[b.cpu() for b in g] for g in opt.buf], "epoch": epoch, "used": used,
              "best": max(best, fitness), "args": vars(a), "names": CLASSES}
        torch.save(ck, out / "last.pt")
        files = [out / "last.pt", log]
        if fitness > best:
            best = fitness
            torch.save({"ema": ema_sd, "args": vars(a), "names": CLASSES, "epoch": epoch}, out / "best.pt")
            files.append(out / "best.pt")
        with log.open("a") as fh:
            csv.writer(fh).writerow([epoch + 1, f"{used / 3600:.3f}", f"{mean[0]:.4f}", f"{mean[1]:.4f}", f"{lr:.6f}",
                                     f"{r['mP']:.4f}", f"{r['mR']:.4f}", f"{r['mAP50']:.4f}", f"{r['mAP']:.4f}"])
        if a.hf_repo:
            upload(a.hf_repo, files)
        print(f"эпоха {epoch + 1}: {(time.time() - t_epoch) / 60:.1f} мин (ожидание данных {t_wait / 60:.1f}), "
              f"mAP50 {r['mAP50']:.3f}, потрачено {used / 3600:.2f} из {a.hours} ч", flush=True)
        # следующая эпоха с запасом 5% должна уложиться в бюджет
        if used + (time.time() - t_epoch) * 1.05 > budget:
            break

    if a.hf_repo:
        upload(a.hf_repo, [out / "last.pt", out / "best.pt", log]).join()


if __name__ == "__main__":
    main()
