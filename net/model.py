"""Свой детектор: CSP-backbone, PAN-шея и развязанная голова без якорей (anchor-free).

Схема при width=0.5, depth=0.33 (11 млн параметров, по размеру близко к YOLO11s — 9,4 млн):

  вход 3 × H × W
  stem    Conv 3×3 s2               ->  32 × H/2
  stage2  Conv s2 + CSP×1           ->  64 × H/4
  stage3  Conv s2 + CSP×2           -> 128 × H/8    P3
  stage4  Conv s2 + CSP×2           -> 256 × H/16   P4
  stage5  Conv s2 + CSP×1 + SPPF    -> 512 × H/32   P5
  PAN     P5 -> P4 -> P3 (FPN, смысл сверху вниз), затем P3 -> P4 -> P5 (детали снизу вверх)
  голова  на каждом уровне две ветки: nc логитов классов и 4 расстояния от точки до сторон рамки

Каждая клетка карты признаков — точка-кандидат (центр клетки). Точка предсказывает, какой объект
её накрывает, и расстояния (l, t, r, b) от себя до его сторон в долях шага карты.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class Conv(nn.Module):
    """Свёртка + BatchNorm + SiLU."""

    def __init__(self, c1, c2, k=1, s=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, c, shortcut=True):
        super().__init__()
        self.cv1, self.cv2 = Conv(c, c, 3), Conv(c, c, 3)
        self.add = shortcut

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class CSP(nn.Module):
    """Cross Stage Partial: каналы делятся пополам, одна половина идёт через цепочку bottleneck-ов,
    выходы всех звеньев склеиваются. Градиент доходит до ранних слоёв короткими путями,
    а вычислений вдвое меньше, чем если гнать через bottleneck-и все каналы."""

    def __init__(self, c1, c2, n=1, shortcut=True):
        super().__init__()
        c = c2 // 2
        self.cv1 = Conv(c1, 2 * c)
        self.blocks = nn.ModuleList(Bottleneck(c, shortcut) for _ in range(n))
        self.cv2 = Conv((2 + n) * c, c2)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        for b in self.blocks:
            y.append(b(y[-1]))
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    """Три max-pool 5×5 подряд = окна 5, 9, 13: на самой грубой карте собирается контекст
    разного масштаба (машина целиком, улица вокруг)."""

    def __init__(self, c1, c2, k=5):
        super().__init__()
        c = c1 // 2
        self.cv1, self.cv2 = Conv(c1, c), Conv(4 * c, c2)
        self.pool = nn.MaxPool2d(k, 1, k // 2)

    def forward(self, x):
        y = [self.cv1(x)]
        for _ in range(3):
            y.append(self.pool(y[-1]))
        return self.cv2(torch.cat(y, 1))


class Head(nn.Module):
    """Развязанная голова: классификация и регрессия рамки — разные ветки, им нужны разные признаки."""

    def __init__(self, c, nc, hb, hc):
        super().__init__()
        self.box = nn.Sequential(Conv(c, hb, 3), Conv(hb, hb, 3), nn.Conv2d(hb, 4, 1))
        self.cls = nn.Sequential(Conv(c, hc, 3), Conv(hc, hc, 3), nn.Conv2d(hc, nc, 1))
        # Априорная вероятность объекта 1%: иначе на старте sigmoid(0) = 0.5 у десятка тысяч точек фона,
        # и первые сотни шагов уходят на то, чтобы погасить фон, а не учиться искать объекты
        nn.init.constant_(self.cls[-1].bias, -math.log((1 - 0.01) / 0.01))
        nn.init.zeros_(self.box[-1].bias)

    def forward(self, x):
        return self.cls(x), self.box(x)


def make_anchors(shapes, strides, device, dtype):
    """Центры клеток всех уровней в пикселях входа (A, 2) и шаг уровня каждой точки (A, 1)."""
    points, step = [], []
    for (h, w), s in zip(shapes, strides):
        y, x = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                              torch.arange(w, device=device, dtype=dtype), indexing="ij")
        points.append((torch.stack([x, y], -1).view(-1, 2) + 0.5) * s)
        step.append(torch.full((h * w, 1), s, device=device, dtype=dtype))
    return torch.cat(points), torch.cat(step)


class Detector(nn.Module):
    strides = (8, 16, 32)

    def __init__(self, nc=7, width=0.5, depth=0.33):
        super().__init__()
        self.nc = nc
        ch = [int(c * width) for c in (64, 128, 256, 512, 1024)]
        n = [max(round(x * depth), 1) for x in (3, 6, 6, 3)]

        self.stem = Conv(3, ch[0], 3, 2)
        self.stage2 = nn.Sequential(Conv(ch[0], ch[1], 3, 2), CSP(ch[1], ch[1], n[0]))
        self.stage3 = nn.Sequential(Conv(ch[1], ch[2], 3, 2), CSP(ch[2], ch[2], n[1]))
        self.stage4 = nn.Sequential(Conv(ch[2], ch[3], 3, 2), CSP(ch[3], ch[3], n[2]))
        self.stage5 = nn.Sequential(Conv(ch[3], ch[4], 3, 2), CSP(ch[4], ch[4], n[3]), SPPF(ch[4], ch[4]))

        # PAN: сверху вниз (td) и снизу вверх (bu)
        self.td4 = CSP(ch[4] + ch[3], ch[3], n[0], False)
        self.td3 = CSP(ch[3] + ch[2], ch[2], n[0], False)
        self.down3 = Conv(ch[2], ch[2], 3, 2)
        self.bu4 = CSP(ch[2] + ch[3], ch[3], n[0], False)
        self.down4 = Conv(ch[3], ch[3], 3, 2)
        self.bu5 = CSP(ch[3] + ch[4], ch[4], n[0], False)

        # Ширина веток головы одна на все уровни и привязана к P3: голова на P5 с 512 каналами
        # добавила бы ~5 млн параметров ради самых крупных объектов, которых меньше всего
        hb, hc = max(64, ch[2] // 4), max(ch[2], 128)
        self.heads = nn.ModuleList(Head(c, nc, hb, hc) for c in (ch[2], ch[3], ch[4]))

    def forward(self, x):
        p3 = self.stage3(self.stage2(self.stem(x)))
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)

        t4 = self.td4(torch.cat([F.interpolate(p5, scale_factor=2.0, mode="nearest"), p4], 1))
        n3 = self.td3(torch.cat([F.interpolate(t4, scale_factor=2.0, mode="nearest"), p3], 1))
        n4 = self.bu4(torch.cat([self.down3(n3), t4], 1))
        n5 = self.bu5(torch.cat([self.down4(n4), p5], 1))

        feats = (n3, n4, n5)
        cls, dist = [], []
        for f, head in zip(feats, self.heads):
            c, d = head(f)
            cls.append(c.flatten(2))
            dist.append(d.flatten(2))
        cls = torch.cat(cls, 2).transpose(1, 2)  # (B, A, nc) — логиты
        # Рамки — в fp32 и под autocast: у bf16 8 бит мантиссы, на координатах 1024–1280 шаг округления 8 px
        dist = torch.cat(dist, 2).transpose(1, 2).float()  # (B, A, 4)

        anchors, step = make_anchors([f.shape[2:] for f in feats], self.strides, x.device, torch.float32)
        # softplus: расстояния положительные, а градиент не обнуляется, как у ReLU
        ltrb = F.softplus(dist) * step
        boxes = torch.cat([anchors - ltrb[..., :2], anchors + ltrb[..., 2:]], -1)  # x1, y1, x2, y2 в пикселях

        if self.training:
            return cls, boxes, anchors
        # Для инференса — тот же формат, что у YOLO от Ultralytics: (B, 4 + nc, A), cx, cy, w, h и вероятности.
        # Поэтому sim/detector.py, демо и бенчмарк NCAP работают с этой моделью без изменений.
        xywh = torch.cat([(boxes[..., :2] + boxes[..., 2:]) / 2, boxes[..., 2:] - boxes[..., :2]], -1)
        return torch.cat([xywh, cls.sigmoid()], -1).transpose(1, 2)


if __name__ == "__main__":
    m = Detector()
    print(f"параметров: {sum(p.numel() for p in m.parameters()) / 1e6:.2f} млн")
    m.eval()
    with torch.no_grad():
        print(m(torch.zeros(1, 3, 544, 960)).shape)
