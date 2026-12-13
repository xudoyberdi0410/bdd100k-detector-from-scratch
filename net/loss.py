"""Функция потерь: назначение целей (Task-Aligned Assigner) + BCE по классам + CIoU по рамкам.

Главный вопрос обучения детектора — какие из ~10 000 точек отвечают за данный объект.
Здесь это решает сама сеть: берём точки внутри рамки и среди них top-k с наибольшей
согласованностью s^α · IoU^β (s — уверенность в нужном классе, IoU — точность рамки).
Точки, которые и классифицируют, и локализуют хорошо, становятся положительными.
"""
import math

import torch
import torch.nn.functional as F


def box_iou(a, b, eps=1e-7):
    """IoU рамок x1y1x2y2 с broadcast по всем осям, кроме последней."""
    lt = torch.max(a[..., :2], b[..., :2])
    rb = torch.min(a[..., 2:], b[..., 2:])
    inter = (rb - lt).clamp(0).prod(-1)
    area_a = (a[..., 2:] - a[..., :2]).clamp(0).prod(-1)
    area_b = (b[..., 2:] - b[..., :2]).clamp(0).prod(-1)
    return inter / (area_a + area_b - inter + eps)


def ciou(a, b, eps=1e-7):
    """Complete IoU: IoU − (расстояние между центрами / диагональ охватывающей рамки)² − штраф за пропорции.
    В отличие от голого IoU, даёт градиент и для непересекающихся рамок."""
    iou = box_iou(a, b, eps)
    wa, ha = a[..., 2] - a[..., 0], a[..., 3] - a[..., 1] + eps
    wb, hb = b[..., 2] - b[..., 0], b[..., 3] - b[..., 1] + eps
    cw = torch.max(a[..., 2], b[..., 2]) - torch.min(a[..., 0], b[..., 0])
    ch = torch.max(a[..., 3], b[..., 3]) - torch.min(a[..., 1], b[..., 1])
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = ((a[..., 0] + a[..., 2] - b[..., 0] - b[..., 2]) ** 2 + (a[..., 1] + a[..., 3] - b[..., 1] - b[..., 3]) ** 2) / 4
    v = 4 / math.pi ** 2 * (torch.atan(wb / hb) - torch.atan(wa / ha)) ** 2
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))
    return iou - (rho2 / c2 + v * alpha)


@torch.no_grad()
def assign(scores, boxes, anchors, gt_cls, gt_box, gt_mask, topk=10, alpha=0.5, beta=6.0):
    """scores (B, A, C) — вероятности, boxes (B, A, 4) — предсказанные рамки, anchors (A, 2);
    gt_cls (B, M), gt_box (B, M, 4), gt_mask (B, M) — настоящие рамки, дополненные до M пустыми.

    Возвращает целевые рамки (B, A, 4), мягкие цели классов (B, A, C) и маску положительных точек (B, A).
    """
    B, A, C = scores.shape
    M = gt_box.shape[1]
    if M == 0:
        return boxes.new_zeros(B, A, 4), scores.new_zeros(B, A, C), torch.zeros(B, A, dtype=torch.bool, device=scores.device)

    # 1. Кандидаты — точки, попавшие внутрь рамки
    lt = anchors[None, None] - gt_box[:, :, None, :2]  # (B, M, A, 2)
    rb = gt_box[:, :, None, 2:] - anchors[None, None]
    cand = (torch.cat([lt, rb], -1).amin(-1) > 1e-9) & gt_mask[:, :, None]  # (B, M, A)

    # 2. Согласованность: уверенность в классе этой рамки и IoU предсказанной рамки с ней
    s = scores.gather(2, gt_cls.clamp(min=0)[:, None, :].expand(B, A, M)).permute(0, 2, 1)  # (B, M, A)
    iou = box_iou(gt_box[:, :, None], boxes[:, None]).clamp(0) * cand
    align = s.pow(alpha) * iou.pow(beta) * cand

    # 3. На каждую рамку — top-k точек
    top = align.topk(topk, -1).indices
    pos = torch.zeros_like(cand).scatter_(-1, top, True) & cand

    # 4. Точка выбрана несколькими рамками -> остаётся за той, с которой у неё наибольший IoU.
    # Без `if multi.any()` и F.one_hot: форма и ход вычислений не зависят от данных (нужно для TPU)
    multi = pos.sum(1, keepdim=True) > 1
    best = iou.argmax(1, keepdim=True) == torch.arange(M, device=iou.device)[None, :, None]  # (B, M, A)
    pos = torch.where(multi, best, pos)

    fg = pos.any(1)  # (B, A)
    idx = pos.to(torch.uint8).argmax(1)  # номер рамки для каждой точки
    t_cls = gt_cls.gather(1, idx)
    t_box = gt_box.gather(1, idx[..., None].expand(-1, -1, 4))

    # 5. Мягкая цель класса: не 1, а согласованность, нормированная так, что у лучшей точки рамки она равна
    # лучшему IoU по этой рамке. Тогда уверенность сети учится отражать и качество рамки.
    align = align * pos
    norm = align * (iou * pos).amax(-1, keepdim=True) / (align.amax(-1, keepdim=True) + 1e-9)
    one_hot = (t_cls[..., None] == torch.arange(C, device=t_cls.device)).to(scores.dtype)
    t_score = one_hot * (norm.amax(1) * fg)[..., None]
    return t_box, t_score, fg


class DetLoss:
    def __init__(self, box_w=7.5, cls_w=0.5):
        self.box_w, self.cls_w = box_w, cls_w

    def __call__(self, cls_logits, boxes, anchors, targets):
        """targets: (B, M, 5) — класс, x1, y1, x2, y2 в пикселях входа; пустые строки с классом −1."""
        cls_logits, boxes = cls_logits.float(), boxes.float()
        gt_cls = targets[..., 0].long()
        t_box, t_score, fg = assign(cls_logits.detach().sigmoid(), boxes.detach(), anchors.float(),
                                    gt_cls, targets[..., 1:], gt_cls >= 0)
        norm = t_score.sum().clamp(min=1)

        # Классы: BCE по всем точкам и всем классам. Фон — точки с нулевой целью.
        l_cls = F.binary_cross_entropy_with_logits(cls_logits, t_score, reduction="sum") / norm
        # Рамки: только положительные точки, с весом их мягкой цели. Считается по всем точкам и умножается
        # на вес (у фона 0) — без выборки по маске, чья длина зависит от данных. Фону вместо цели подставлена
        # его же рамка: пустые строки целей (−1) дали бы в CIoU деление на ноль, а NaN · 0 = NaN
        t_box = torch.where(fg[..., None], t_box, boxes.detach())
        w = t_score.sum(-1)
        l_box = ((1 - ciou(boxes, t_box)) * w).sum() / norm
        return self.box_w * l_box + self.cls_w * l_cls, torch.stack([l_box, l_cls]).detach()
