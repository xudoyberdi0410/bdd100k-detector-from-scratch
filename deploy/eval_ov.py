"""mAP и задержка модели OpenVINO (CPU или встройка Intel).

python -m deploy.eval_ov <model.xml> <W> <H> [--images quant_set/images/test] [--device CPU|GPU] [--speed]
"""
import argparse, sys, time, numpy as np, torch, openvino as ov
import multiprocessing as mp
from torch.utils.data import DataLoader
from net.data import BDD, collate, list_images
from net.metrics import evaluate, table
names = ['pedestrian', 'rider', 'car', 'truck', 'bus', 'motorcycle', 'bicycle']
class OV(torch.nn.Module):
    def __init__(self, xml, device='CPU'):
        super().__init__()
        self.c = ov.Core().compile_model(xml, device, {'PERFORMANCE_HINT': 'LATENCY'}); self.t = 0
    def forward(self, x):
        outs = []
        for img in x:
            t = time.perf_counter(); o = self.c(img[None].numpy())[0]; self.t += time.perf_counter() - t
            outs.append(torch.from_numpy(o[0]))
        return torch.stack(outs)
if __name__ == '__main__':
    mp.set_start_method('fork', force=True)
    ap = argparse.ArgumentParser(description='mAP и задержка модели OpenVINO')
    ap.add_argument('xml')
    ap.add_argument('W', type=int)
    ap.add_argument('H', type=int)
    ap.add_argument('--images', default='quant_set/images/test', help='кадры с разметкой YOLO (deploy/make_quant_set.py)')
    ap.add_argument('--device', default='CPU', help='устройство OpenVINO: CPU, GPU (встройка Intel)')
    ap.add_argument('--speed', action='store_true', help='только скорость, без загрузчика')
    a = ap.parse_args()
    W, H = a.W, a.H
    m = OV(a.xml, a.device)
    if a.speed:  # только скорость, без загрузчика
        x = np.random.rand(1, 3, H, W).astype(np.float32)
        for _ in range(5): m.c(x)
        t = time.perf_counter()
        for _ in range(30): m.c(x)
        print(a.xml, f'{(time.perf_counter() - t) / 30 * 1000:.1f} мс'); sys.exit()
    ds = BDD(list_images(a.images), (W, H))
    with torch.no_grad():
        r = evaluate(m, DataLoader(ds, 8, num_workers=2, collate_fn=collate), torch.device('cpu'), 7).compute()
    print('==', a.xml); print(table(r, names), flush=True)
