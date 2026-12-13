"""Датасет в формате YOLO (images/<split>/*.jpg + labels/<split>/*.txt) и аугментации.

Обучаем не на квадрате, а на прямоугольнике 16:9 (960×544 вместо 960×960): все кадры BDD100K
1280×720, и половина квадрата ушла бы на серые поля — те же ~40% лишних вычислений.
"""
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle"]
PAD = 114


def frame_size(imgsz):
    """Ширина imgsz, высота — 9/16 от неё с округлением вверх до кратного 32 (шаг самой грубой карты)."""
    return imgsz, -(-imgsz * 9 // 16 // 32) * 32


def list_images(src, limit=0):
    """Папка с картинками или .txt со списком путей."""
    src = Path(src)
    files = sorted(src.glob("*.jpg")) if src.is_dir() else [Path(l) for l in src.read_text().split() if l]
    return files[:limit] if limit else files


def label_path(img):
    p = str(img)
    i = p.rfind("/images/")
    return Path(p[:i] + "/labels/" + p[i + 8:]).with_suffix(".txt")


def read_labels(img):
    """(n, 5): класс, cx, cy, w, h в долях кадра."""
    f = label_path(img)
    if not f.exists() or f.stat().st_size == 0:
        return np.zeros((0, 5), np.float32)
    return np.loadtxt(f, dtype=np.float32, ndmin=2)


class BDD(Dataset):
    def __init__(self, files, size=(960, 544), train=False):
        self.files, self.train = files, train
        self.W, self.H = size
        self.mosaic = train  # в конце обучения выключается: тестовые кадры — не мозаика
        self.labels = [read_labels(f) for f in files]

    def __len__(self):
        return len(self.files)

    def load(self, i):
        """Кадр, вписанный в W×H с сохранением пропорций (без полей), и рамки (n, 5): класс, x1, y1, x2, y2 в пикселях."""
        img = cv2.imread(str(self.files[i]))
        h0, w0 = img.shape[:2]
        r = min(self.W / w0, self.H / h0)
        if r != 1:
            img = cv2.resize(img, (round(w0 * r), round(h0 * r)), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        h, w = img.shape[:2]
        lab = self.labels[i].copy()
        boxes = np.stack([lab[:, 0], (lab[:, 1] - lab[:, 3] / 2) * w, (lab[:, 2] - lab[:, 4] / 2) * h,
                          (lab[:, 1] + lab[:, 3] / 2) * w, (lab[:, 2] + lab[:, 4] / 2) * h], 1)
        return img, boxes

    def letterbox(self, i):
        img, boxes = self.load(i)
        h, w = img.shape[:2]
        dx, dy = (self.W - w) // 2, (self.H - h) // 2
        out = np.full((self.H, self.W, 3), PAD, np.uint8)
        out[dy:dy + h, dx:dx + w] = img
        boxes[:, [1, 3]] += dx
        boxes[:, [2, 4]] += dy
        return out, boxes

    def mosaic4(self, i):
        """Мозаика: 4 кадра на холсте 2W×2H вокруг случайного центра. Сеть видит больше объектов
        за шаг, объекты обрезаются краями, контекст у них чужой — сильная регуляризация при обучении с нуля."""
        W, H = self.W, self.H
        xc, yc = int(random.uniform(0.5 * W, 1.5 * W)), int(random.uniform(0.5 * H, 1.5 * H))
        canvas = np.full((2 * H, 2 * W, 3), PAD, np.uint8)
        out = []
        for k, j in enumerate([i] + random.choices(range(len(self)), k=3)):
            img, boxes = self.load(j)
            h, w = img.shape[:2]
            if k == 0:    # левый верхний: правым нижним углом в центр
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b = w - (x2a - x1a), h - (y2a - y1a)
            elif k == 1:  # правый верхний
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, 2 * W), yc
                x1b, y1b = 0, h - (y2a - y1a)
            elif k == 2:  # левый нижний
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(yc + h, 2 * H)
                x1b, y1b = w - (x2a - x1a), 0
            else:         # правый нижний
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, 2 * W), min(yc + h, 2 * H)
                x1b, y1b = 0, 0
            canvas[y1a:y2a, x1a:x2a] = img[y1b:y1b + y2a - y1a, x1b:x1b + x2a - x1a]
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] + x1a - x1b, x1a, x2a)
            boxes[:, [2, 4]] = np.clip(boxes[:, [2, 4]] + y1a - y1b, y1a, y2a)
            out.append(boxes)
        return canvas, np.concatenate(out)

    def affine(self, img, boxes, cx, cy, scale=0.5, translate=0.1):
        """Случайный масштаб ±50% и сдвиг ±10%, точка (cx, cy) холста уходит в центр выхода W×H.
        Масштаб важен: так сеть видит одних и тех же пешеходов и крупными, и мелкими."""
        s = random.uniform(1 - scale, 1 + scale)
        tx = random.uniform(0.5 - translate, 0.5 + translate) * self.W - s * cx
        ty = random.uniform(0.5 - translate, 0.5 + translate) * self.H - s * cy
        img = cv2.warpAffine(img, np.array([[s, 0, tx], [0, s, ty]], np.float32), (self.W, self.H), borderValue=(PAD,) * 3)

        b = boxes.copy()
        b[:, [1, 3]] = b[:, [1, 3]] * s + tx
        b[:, [2, 4]] = b[:, [2, 4]] * s + ty
        area0 = (b[:, 3] - b[:, 1]) * (b[:, 4] - b[:, 2])
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, self.W)
        b[:, [2, 4]] = b[:, [2, 4]].clip(0, self.H)
        w, h = b[:, 3] - b[:, 1], b[:, 4] - b[:, 2]
        # выкидываем рамки, от которых после обрезки осталось меньше 10% или меньше 2 px
        keep = (w > 2) & (h > 2) & (w * h > 0.1 * area0)
        return img, b[keep]

    def __getitem__(self, i):
        if not self.train:
            img, boxes = self.letterbox(i)
        else:
            if self.mosaic:
                img, boxes = self.mosaic4(i)
                img, boxes = self.affine(img, boxes, self.W, self.H)
            else:
                img, boxes = self.letterbox(i)
                img, boxes = self.affine(img, boxes, self.W / 2, self.H / 2)
            hsv(img)
            if random.random() < 0.5:
                img = img[:, ::-1]
                boxes[:, [1, 3]] = self.W - boxes[:, [3, 1]]
        img = np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1))  # BGR HWC -> RGB CHW
        return torch.from_numpy(img), torch.from_numpy(boxes.astype(np.float32)), i


def hsv(img, h=0.015, s=0.7, v=0.4):
    """Случайный сдвиг тона, насыщенности и яркости (на месте): день/ночь, фары, разные камеры."""
    r = np.random.uniform(-1, 1, 3) * [h, s, v] + 1
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    x = np.arange(256, dtype=r.dtype)
    lut_h = ((x * r[0]) % 180).astype(np.uint8)
    lut_s = np.clip(x * r[1], 0, 255).astype(np.uint8)
    lut_v = np.clip(x * r[2], 0, 255).astype(np.uint8)
    hsv_img = cv2.merge((cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s), cv2.LUT(val, lut_v)))
    cv2.cvtColor(hsv_img, cv2.COLOR_HSV2BGR, dst=img)


def collate(batch, max_obj=0):
    """Рамки разного числа дополняются до общего M строками с классом −1. M — максимум по батчу или,
    если задан max_obj, всегда max_obj (на TPU форма должна быть постоянной; лишние рамки отбрасываются —
    в мозаике BDD100K больше 85 объектов у 0,1% кадров)."""
    imgs, boxes, idx = zip(*batch)
    m = max_obj or max(len(b) for b in boxes)
    targets = torch.full((len(boxes), m, 5), -1.0)
    for k, b in enumerate(boxes):
        targets[k, :min(len(b), m)] = b[:m]
    return torch.stack(imgs), targets, torch.tensor(idx)


def worker_init(_):
    cv2.setNumThreads(0)  # у Kaggle 4 ядра на всех: пусть параллелят загрузчики, а не OpenCV внутри каждого
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)
