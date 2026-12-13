"""Постобработка (NMS) и метрики: AP по классам (COCO, 101 точка), P и R в рабочей точке, recall по размеру.

Сопоставление прогнозов с разметкой и выбор рабочей точки повторяют Ultralytics, чтобы цифры
сравнивались с прогонами 1–3 напрямую (проверено на весах прогона 2, см. `python -m net.metrics`).
"""
import numpy as np
import torch
import torchvision

IOUV = np.linspace(0.5, 0.95, 10)
SIZE_BINS = [0, 16, 32, 64, 128, 10_000]  # высота рамки в пикселях входа сети


def postprocess(out, conf=0.001, iou=0.7, max_det=300):
    """out (B, 4 + nc, A) -> список (n, 6): x1, y1, x2, y2, уверенность, класс.
    Пара (точка, класс) — отдельный кандидат: одна точка может дать и rider, и bicycle."""
    res = []
    for o in out.transpose(1, 2):
        i, c = (o[:, 4:] > conf).nonzero(as_tuple=True)
        scores = o[i, 4 + c]
        if len(scores) > 30_000:
            k = scores.topk(30_000).indices
            i, c, scores = i[k], c[k], scores[k]
        xywh = o[i, :4]
        xyxy = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
        k = torchvision.ops.batched_nms(xyxy, scores, c, iou)[:max_det]
        res.append(torch.cat([xyxy[k], scores[k, None], c[k, None].float()], 1))
    return res


def iou_np(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-7)


def smooth(y, f=0.1):
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    return np.convolve(np.concatenate([p * y[0], y, p * y[-1]]), np.ones(nf) / nf, mode="valid")


def average_precision(recall, precision):
    """Площадь под огибающей P(R), 101 точка, как в COCO. За максимальным recall precision сразу ноль —
    иначе интерполяция до точки (1, 0) приписывает модели recall, которого у неё нет."""
    mrec = np.concatenate([[0.0], recall, [recall[-1]], [1.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(np.concatenate([[1.0], precision, [0.0], [0.0]]))))
    x = np.linspace(0, 1, 101)
    return np.trapezoid(np.interp(x, mrec, mpre), x)


class Stats:
    def __init__(self, nc):
        self.nc = nc
        self.tp, self.conf, self.pcls = [], [], []
        self.tcls, self.theight, self.tconf = [], [], []  # по каждой настоящей рамке: класс, высота, уверенность совпавшего прогноза

    def add(self, pred, gt):
        """pred (n, 6) x1y1x2y2/уверенность/класс, gt (m, 5) класс/x1y1x2y2 — numpy, в одних координатах."""
        correct = np.zeros((len(pred), len(IOUV)), bool)
        matched = np.zeros(len(gt))
        if len(pred) and len(gt):
            iou = iou_np(gt[:, 1:], pred[:, :4]) * (gt[:, :1] == pred[None, :, 5])
            for k, t in enumerate(IOUV):
                g, p = np.nonzero(iou >= t)
                if not len(g):
                    continue
                order = np.argsort(-iou[g, p], kind="stable")
                g, p = g[order], p[order]
                _, u = np.unique(p, return_index=True)  # прогноз — не больше одной рамки
                g, p = g[u], p[u]
                _, u = np.unique(g, return_index=True)  # рамка — не больше одного прогноза
                g, p = g[u], p[u]
                correct[p, k] = True
                if k == 0:
                    matched[g] = pred[p, 4]
        self.tp.append(correct)
        self.conf.append(pred[:, 4])
        self.pcls.append(pred[:, 5])
        self.tcls.append(gt[:, 0])
        self.theight.append(gt[:, 4] - gt[:, 2])
        self.tconf.append(matched)

    def compute(self):
        tp, conf, pcls = np.concatenate(self.tp), np.concatenate(self.conf), np.concatenate(self.pcls)
        tcls = np.concatenate(self.tcls).astype(int)
        order = np.argsort(-conf, kind="stable")
        tp, conf, pcls = tp[order], conf[order], pcls[order]

        px = np.linspace(0, 1, 1000)
        n_gt = np.bincount(tcls, minlength=self.nc)
        ap = np.zeros((self.nc, len(IOUV)))
        p_curve, r_curve = np.zeros((self.nc, 1000)), np.zeros((self.nc, 1000))
        for c in range(self.nc):
            i = pcls == c
            if not n_gt[c] or not i.any():
                continue
            tpc = tp[i].cumsum(0)
            fpc = (~tp[i]).cumsum(0)
            recall = tpc / n_gt[c]
            precision = tpc / (tpc + fpc)
            r_curve[c] = np.interp(-px, -conf[i], recall[:, 0], left=0)
            p_curve[c] = np.interp(-px, -conf[i], precision[:, 0], left=1)
            for k in range(len(IOUV)):
                ap[c, k] = average_precision(recall[:, k], precision[:, k])

        # Рабочая точка — порог уверенности с максимальным средним F1 (как P и R у Ultralytics)
        present = n_gt > 0
        f1 = 2 * p_curve * r_curve / (p_curve + r_curve + 1e-16)
        j = smooth(f1[present].mean(0)).argmax()
        return {
            "classes": np.arange(self.nc)[present],
            "n_gt": n_gt,
            "P": p_curve[:, j], "R": r_curve[:, j],
            "AP50": ap[:, 0], "AP": ap.mean(1),
            "conf": px[j],
            "mP": p_curve[present, j].mean(), "mR": r_curve[present, j].mean(),
            "mAP50": ap[present, 0].mean(), "mAP": ap[present].mean(),
        }

    def recall_by_size(self, conf, cls=0):
        """Recall класса при пороге уверенности conf по корзинам высоты рамки (IoU ≥ 0.5)."""
        tcls, h, m = np.concatenate(self.tcls), np.concatenate(self.theight), np.concatenate(self.tconf)
        rows = []
        for lo, hi in zip(SIZE_BINS[:-1], SIZE_BINS[1:]):
            i = (tcls == cls) & (h >= lo) & (h < hi)
            rows.append((lo, hi, int(i.sum()), float((m[i] >= conf).mean()) if i.any() else float("nan")))
        return rows


@torch.no_grad()
def evaluate(model, loader, device, nc, half=False):
    """Прогон модели по загрузчику (без аугментаций). Возвращает Stats."""
    model.eval()
    stats = Stats(nc)
    for imgs, targets, _ in loader:
        imgs = imgs.to(device, non_blocking=True).float() / 255
        with torch.autocast(device.type, enabled=half):
            out = model(imgs)
        for p, t in zip(postprocess(out.float()), targets):
            stats.add(p.cpu().numpy(), t[t[:, 0] >= 0].numpy())
    return stats


def table(r, names):
    lines = [f"{'класс':12s} {'рамок':>7s} {'P':>6s} {'R':>6s} {'AP50':>6s} {'AP50-95':>8s}",
             f"{'все':12s} {r['n_gt'].sum():7d} {r['mP']:6.3f} {r['mR']:6.3f} {r['mAP50']:6.3f} {r['mAP']:8.3f}"]
    for c in r["classes"]:
        lines.append(f"{names[c]:12s} {r['n_gt'][c]:7d} {r['P'][c]:6.3f} {r['R'][c]:6.3f} {r['AP50'][c]:6.3f} {r['AP'][c]:8.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    # Проверка метрик: прогнозы модели Ultralytics через наш подсчёт против её собственного val.
    # python -m net.metrics <best.pt> <data.yaml> <папка или .txt с картинками> [imgsz]
    import sys

    from ultralytics import YOLO

    from net.data import BDD, CLASSES, frame_size, list_images

    weights, yaml, src = sys.argv[1:4]
    imgsz = int(sys.argv[4]) if len(sys.argv) > 4 else 960
    W, H = frame_size(imgsz)
    yolo = YOLO(weights)
    ds = BDD(list_images(src), (W, H))
    stats = Stats(len(CLASSES))
    for i in range(len(ds)):
        img, t, _ = ds[i]
        out = yolo.predict(img.numpy().transpose(1, 2, 0)[..., ::-1], imgsz=(H, W), conf=0.001, iou=0.7,
                           max_det=300, verbose=False)[0].boxes
        pred = torch.cat([out.xyxy, out.conf[:, None], out.cls[:, None]], 1).cpu().numpy()
        stats.add(pred, t.numpy())
    print("наш подсчёт:\n" + table(stats.compute(), CLASSES))
    m = yolo.val(data=yaml, split="test", imgsz=imgsz, batch=8, conf=0.001, iou=0.7, rect=True, plots=False, verbose=False)
    print(f"Ultralytics: P {m.box.mp:.3f} R {m.box.mr:.3f} mAP50 {m.box.map50:.3f} mAP50-95 {m.box.map:.3f}")
