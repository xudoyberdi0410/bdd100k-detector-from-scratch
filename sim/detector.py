"""YOLO11 (экспорт Ultralytics в NCNN) на видеокарте через Vulkan.

Работает и с COCO-моделью, и с нашей BDD100K: имена классов берутся из
metadata.yaml и сводятся к семи классам работы, остальные отбрасываются.
"""
import sys
import time
from pathlib import Path

import cv2
import ncnn
import numpy as np
import yaml

# Классы работы и цвета рамок (BGR)
CLASSES = {
    "pedestrian": (60, 60, 255),
    "rider": (0, 140, 255),
    "car": (255, 180, 0),
    "truck": (255, 90, 0),
    "bus": (200, 0, 200),
    "motorcycle": (0, 220, 220),
    "bicycle": (80, 220, 80),
}
# COCO -> классы работы
ALIASES = {"person": "pedestrian", "motorbike": "motorcycle", "motor": "motorcycle", "bike": "bicycle"}


class Detector:
    # Размер входа: на RX 580 квадрат 640x640 (21 мс) быстрее, чем 640x384 (42 мс); 960x544 — 26 мс
    def __init__(self, model_dir, size=(640, 640), conf=0.3, iou=0.5, gpu=True):
        model_dir = Path(model_dir)
        meta = yaml.safe_load((model_dir / "metadata.yaml").read_text())
        names = {int(k): v for k, v in meta["names"].items()}
        # индекс модели -> имя класса работы (None — выкидываем)
        self.names = {i: (ALIASES.get(n, n) if ALIASES.get(n, n) in CLASSES else None) for i, n in names.items()}
        self.w, self.h = size  # кратно 32
        self.conf, self.iou = conf, iou

        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = gpu and ncnn.get_gpu_count() > 0
        self.net.opt.use_fp16_packed = True
        self.net.opt.use_fp16_storage = True
        self.net.load_param(str(model_dir / "model.ncnn.param"))
        self.net.load_model(str(model_dir / "model.ncnn.bin"))
        self.on_gpu = self.net.opt.use_vulkan_compute

    def __call__(self, bgr):
        """bgr: HxWx3 uint8. Возвращает список (класс, conf, x1, y1, x2, y2)."""
        H, W = bgr.shape[:2]
        r = min(self.w / W, self.h / H)
        nw, nh = round(W * r), round(H * r)
        dx, dy = (self.w - nw) // 2, (self.h - nh) // 2

        mat = ncnn.Mat.from_pixels_resize(bgr, ncnn.Mat.PixelType.PIXEL_BGR2RGB, W, H, nw, nh)
        mat = ncnn.copy_make_border(mat, dy, self.h - nh - dy, dx, self.w - nw - dx, ncnn.BorderType.BORDER_CONSTANT, 114.0)
        mat.substract_mean_normalize([], [1 / 255.0] * 3)

        with self.net.create_extractor() as ex:
            ex.input("in0", mat)
            _, out = ex.extract("out0")
            # копия обязательна: np.array смотрит в память Mat, которую экстрактор освобождает
            out = np.array(out).copy()  # (4 + nc, N)

        scores = out[4:]
        cls = scores.argmax(0)
        conf = scores[cls, np.arange(scores.shape[1])]
        keep = conf > self.conf
        boxes, cls, conf = out[:4, keep].T, cls[keep], conf[keep]
        if not len(conf):
            return []

        # cx, cy, w, h в letterbox -> x1, y1, x2, y2 в исходном кадре
        x1 = (boxes[:, 0] - boxes[:, 2] / 2 - dx) / r
        y1 = (boxes[:, 1] - boxes[:, 3] / 2 - dy) / r
        bw, bh = boxes[:, 2] / r, boxes[:, 3] / r
        idx = cv2.dnn.NMSBoxesBatched(np.stack([x1, y1, bw, bh], 1).tolist(), conf.tolist(), cls.tolist(), self.conf, self.iou)

        dets = []
        for i in np.array(idx).flatten():
            name = self.names.get(int(cls[i]))
            if name:
                dets.append((name, float(conf[i]), int(x1[i]), int(y1[i]), int(x1[i] + bw[i]), int(y1[i] + bh[i])))
        return dets


def draw(bgr, dets):
    for name, conf, x1, y1, x2, y2 in dets:
        color = CLASSES[name]
        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(bgr, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(bgr, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return bgr


if __name__ == "__main__":
    # Замер: python detector.py <папка модели> <картинка> [выход.jpg]
    det = Detector(sys.argv[1])
    img = cv2.imread(sys.argv[2])
    for _ in range(5):
        det(img)
    t = time.perf_counter()
    n = 50
    for _ in range(n):
        dets = det(img)
    ms = (time.perf_counter() - t) / n * 1000
    print(f"{'GPU' if det.on_gpu else 'CPU'}: {ms:.1f} мс/кадр ({1000 / ms:.0f} FPS), объектов: {len(dets)}")
    if len(sys.argv) > 3:
        cv2.imwrite(sys.argv[3], draw(img, dets))
