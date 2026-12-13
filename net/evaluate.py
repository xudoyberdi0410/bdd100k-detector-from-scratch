"""Оценка весов на тестовой выборке: метрики по классам и recall пешеходов по высоте рамки.

python -m net.evaluate <best.pt> <папка или .txt с картинками> [--imgsz 960] [--csv out.csv] [--batch 16]
"""
import argparse
import csv

import torch
from torch.utils.data import DataLoader

from net.data import BDD, collate, frame_size, list_images, worker_init
from net.metrics import evaluate, table
from net.model import Detector


def load(weights, device):
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = Detector(len(ck["names"]), a["width"], a["depth"])
    model.load_state_dict(ck["ema"])
    return model.to(device).eval(), ck["names"], a["imgsz"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("images")
    p.add_argument("--imgsz", type=int, default=0, help="по умолчанию — как при обучении")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--csv", default="")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, names, imgsz = load(a.weights, device)
    W, H = frame_size(a.imgsz or imgsz)
    ds = BDD(list_images(a.images), (W, H))
    loader = DataLoader(ds, a.batch, num_workers=a.workers, collate_fn=collate, worker_init_fn=worker_init)
    stats = evaluate(model, loader, device, len(names), half=device.type == "cuda")
    r = stats.compute()
    print(f"{len(ds)} кадров, вход {W}×{H}\n" + table(r, names))

    print(f"\nrecall пешеходов по высоте рамки (порог уверенности {r['conf']:.3f}, высота во входе {W}×{H}):")
    sizes = stats.recall_by_size(r["conf"], cls=names.index("pedestrian"))
    for lo, hi, n, rec in sizes:
        print(f"  {lo:4d}–{hi if hi < 10_000 else '∞':>4} px  {n:6d} рамок  R {rec:.3f}")

    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["class", "boxes", "P", "R", "mAP50", "mAP50-95"])
            w.writerow(["all", r["n_gt"].sum(), *(f"{r[k]:.4f}" for k in ("mP", "mR", "mAP50", "mAP"))])
            for c in r["classes"]:
                w.writerow([names[c], r["n_gt"][c], *(f"{r[k][c]:.4f}" for k in ("P", "R", "AP50", "AP"))])
            for lo, hi, n, rec in sizes:
                w.writerow([f"pedestrian_h{lo}-{hi}", n, "", f"{rec:.4f}", "", ""])


if __name__ == "__main__":
    main()
