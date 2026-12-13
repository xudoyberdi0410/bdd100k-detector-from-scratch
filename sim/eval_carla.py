"""Сравнение моделей на кадрах CARLA с автоматической разметкой.

1) collect — едем на автопилоте, каждые --every тиков сохраняем кадр RGB и маску
   instance segmentation. Из маски получаются рамки видимых частей объектов.
   .venv/bin/python eval_carla.py collect --out data/day --weather 0 --n 300
2) eval — прогоняем модели на одних и тех же кадрах, считаем AP50 и recall.
   .venv/bin/python eval_carla.py eval data/day data/night --models models/run1_best_ncnn_model models/yolo11s_ncnn_model

Классы сведены в три группы, потому что граница car/truck в CARLA и в BDD/COCO разная:
pedestrian, vehicle (car+truck+bus), two-wheeler (motorcycle+bicycle+rider).
"""
import argparse
import json
import queue
import random
import sys
from pathlib import Path

import cv2
import numpy as np

W, H = 1280, 720
# семантические теги CARLA (как в Cityscapes) -> группа
TAGS = {12: "pedestrian", 13: "two-wheeler", 14: "vehicle", 15: "vehicle", 16: "vehicle",
        18: "two-wheeler", 19: "two-wheeler"}
GROUPS = {"pedestrian": "pedestrian", "rider": "two-wheeler", "car": "vehicle", "truck": "vehicle",
          "bus": "vehicle", "motorcycle": "two-wheeler", "bicycle": "two-wheeler"}
MIN_H = 20  # рамки ниже 20 px не считаем (и не штрафуем модель за них)


def boxes_from_instances(seg):
    """seg: HxWx4 BGRA маска CARLA. R — тег, G и B — номер экземпляра."""
    tag = seg[:, :, 2].astype(np.int32)
    inst = (seg[:, :, 1].astype(np.int32) << 8) | seg[:, :, 0]
    key = tag * 65536 + inst
    mask = np.isin(tag, list(TAGS))
    out = []
    for k in np.unique(key[mask]):
        ys, xs = np.nonzero(key == k)
        if len(xs) < 30:
            continue
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
        if y2 >= H - 2 and y1 > 0.75 * H:  # капот своей машины
            continue
        out.append([TAGS[k // 65536], int(x1), int(y1), int(x2), int(y2)])
    # две части одного объекта (велосипед и велосипедист) — оставляем как есть: группа одна
    return out


def collect(args):
    import carla
    from demo import WEATHERS, spawn_traffic

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    client = carla.Client("localhost", 2000)
    client.set_timeout(120.0)
    world = client.load_world(args.map) if args.map else client.get_world()
    settings = world.get_settings()
    settings.synchronous_mode, settings.fixed_delta_seconds = True, 0.05
    world.apply_settings(settings)
    tm = client.get_trafficmanager(args.tm_port)
    tm.set_synchronous_mode(True)
    world.set_weather(WEATHERS[args.weather][1])

    actors, controllers, sensors = [], [], []
    try:
        bp = world.get_blueprint_library()
        spawns = world.get_map().get_spawn_points()
        random.shuffle(spawns)
        ego = next(a for a in (world.try_spawn_actor(bp.find("vehicle.lincoln.mkz_2020"), t) for t in spawns) if a)
        actors.append(ego)
        ego.set_autopilot(True, tm.get_port())
        others, controllers = spawn_traffic(world, client, tm, args.vehicles, args.walkers)
        actors += others

        qs = {}
        for name in ("sensor.camera.rgb", "sensor.camera.instance_segmentation"):
            cb = bp.find(name)
            cb.set_attribute("image_size_x", str(W))
            cb.set_attribute("image_size_y", str(H))
            cb.set_attribute("fov", "90")
            s = world.spawn_actor(cb, carla.Transform(carla.Location(x=1.0, z=1.5)), attach_to=ego)
            qs[name] = queue.Queue()
            s.listen(qs[name].put)
            sensors.append(s)

        labels, saved, tick = {}, 0, 0
        while saved < args.n:
            frame = world.tick()
            imgs = {}
            for name, q in qs.items():
                while True:
                    im = q.get(timeout=30)
                    if im.frame == frame:
                        break
                imgs[name] = np.frombuffer(im.raw_data, np.uint8).reshape(H, W, 4)
            tick += 1
            if tick < 60 or tick % args.every:  # первые 3 с машины разъезжаются
                continue
            fn = f"{saved:05d}.jpg"
            cv2.imwrite(str(out / fn), imgs["sensor.camera.rgb"][:, :, :3], [cv2.IMWRITE_JPEG_QUALITY, 95])
            labels[fn] = boxes_from_instances(imgs["sensor.camera.instance_segmentation"])
            saved += 1
            if saved % 50 == 0:
                print(f"{saved}/{args.n}", flush=True)
        (out / "labels.json").write_text(json.dumps(labels))
    finally:
        for s in sensors:
            s.stop()
            s.destroy()
        settings.synchronous_mode, settings.fixed_delta_seconds = False, None
        world.apply_settings(settings)
        tm.set_synchronous_mode(False)
        for c in controllers:
            c.stop()
        client.apply_batch([carla.command.DestroyActor(a) for a in controllers + actors])


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def evaluate(gt, preds, group, conf_thr):
    """AP50 (все точки, как в VOC/COCO) и P/R при пороге conf_thr для одной группы."""
    scored, n_gt = [], 0
    for fn, boxes in gt.items():
        g = [b[1:] for b in boxes if b[0] == group]
        big = [(b[3] - b[1]) >= MIN_H for b in g]
        n_gt += sum(big)
        used = [False] * len(g)
        for conf, box in sorted(((p[1], p[2:]) for p in preds[fn] if GROUPS[p[0]] == group), reverse=True):
            best, j = 0.0, -1
            for i, gb in enumerate(g):
                if not used[i]:
                    v = iou(box, gb)
                    if v > best:
                        best, j = v, i
            if best >= 0.5:
                used[j] = True
                if big[j]:
                    scored.append((conf, 1))
                # совпало с мелким объектом — не считаем ни TP, ни FP
            else:
                scored.append((conf, 0))
    scored.sort(reverse=True)
    tp = np.cumsum([s[1] for s in scored])
    fp = np.cumsum([1 - s[1] for s in scored])
    rec = tp / max(n_gt, 1)
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    ap = float(np.sum(np.diff(mrec) * mpre[1:]))
    k = sum(1 for s in scored if s[0] >= conf_thr)
    p_at = float(prec[k - 1]) if k else 0.0
    r_at = float(rec[k - 1]) if k else 0.0
    return ap, p_at, r_at, n_gt


def run_eval(args):
    from detector import Detector

    rows = []
    for d in args.data:
        d = Path(d)
        gt = json.loads((d / "labels.json").read_text())
        for m in args.models:
            det = Detector(m, size=tuple(args.size), conf=0.001)
            preds = {fn: det(cv2.imread(str(d / fn))) for fn in gt}
            for group in ("pedestrian", "vehicle", "two-wheeler"):
                ap, p, r, n = evaluate(gt, preds, group, args.conf)
                rows.append((d.name, Path(m).name, group, n, ap, p, r))
    print(f"{'данные':8} {'модель':24} {'группа':12} {'объектов':>8} {'AP50':>6} {'P@0.3':>6} {'R@0.3':>6}")
    for r in rows:
        print(f"{r[0]:8} {r[1]:24} {r[2]:12} {r[3]:8d} {r[4]:6.3f} {r[5]:6.3f} {r[6]:6.3f}")
    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["data", "model", "group", "n_gt", "AP50", "P@conf", "R@conf"])
            w.writerows([r[:4] + tuple(round(x, 4) for x in r[4:]) for r in rows])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    c.add_argument("--n", type=int, default=300)
    c.add_argument("--every", type=int, default=10, help="сохранять каждый N-й тик (тик = 0,05 с)")
    c.add_argument("--weather", type=int, default=0)
    c.add_argument("--map", default=None)
    c.add_argument("--vehicles", type=int, default=50)
    c.add_argument("--walkers", type=int, default=120)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--tm-port", type=int, default=8100)
    e = sub.add_parser("eval")
    e.add_argument("data", nargs="+")
    e.add_argument("--models", nargs="+", required=True)
    e.add_argument("--size", type=int, nargs=2, default=(640, 640))
    e.add_argument("--conf", type=float, default=0.3)
    e.add_argument("--csv", default=None)
    args = ap.parse_args()
    sys.exit(collect(args) if args.cmd == "collect" else run_eval(args))
