"""Проверка «сеть может запомнить 16 кадров»: без аугментаций, с нуля, на CPU.
Если mAP на этих же кадрах не уходит к 1 — сломаны потери, назначение целей или декодирование рамок.
python -m tools.overfit <папка images/train> [шагов]"""
import sys, time
import torch
from torch.utils.data import DataLoader
from net.data import BDD, CLASSES, collate, list_images
from net.loss import DetLoss
from net.metrics import evaluate
from net.model import Detector

torch.manual_seed(0)
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
ds = BDD(list_images(sys.argv[1], 16), (640, 384))
loader = DataLoader(ds, 8, shuffle=True, collate_fn=collate)
model = Detector(len(CLASSES))
opt = torch.optim.AdamW(model.parameters(), 1e-3)
crit = DetLoss()
step, t0 = 0, time.time()
while step < steps:
    for imgs, targets, _ in loader:
        model.train()
        loss, parts = crit(*model(imgs.float() / 255), targets)
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % 50 == 0:
            r = evaluate(model, DataLoader(ds, 8, collate_fn=collate), torch.device('cpu'), len(CLASSES)).compute()
            print(f'шаг {step}: box {parts[0]:.3f} cls {parts[1]:.3f}  mAP50 {r["mAP50"]:.3f} mAP50-95 {r["mAP"]:.3f}  {time.time() - t0:.0f} с', flush=True)
