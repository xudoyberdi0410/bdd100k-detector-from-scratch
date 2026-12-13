"""mAP своей модели: PyTorch против ncnn (CPU/Vulkan, fp32/fp16) на 818 кадрах теста прогона 1.

python -m deploy.eval_ncnn <torch|cpu32|cpu16|vk32|vk16> <imgsz> [--weights best.pt] [--model папка_ncnn] [--images quant_set/images/test]
"""
import argparse, sys, time, numpy as np, torch, ncnn
from torch.utils.data import DataLoader
from net.data import BDD, collate, list_images
from net.evaluate import load
from net.metrics import evaluate, table

class NcnnModel(torch.nn.Module):
    def __init__(self, d, gpu, fp16):
        super().__init__()
        self.net = ncnn.Net(); self.net.opt.use_vulkan_compute = gpu
        self.net.opt.use_fp16_packed = self.net.opt.use_fp16_storage = self.net.opt.use_fp16_arithmetic = fp16
        self.net.load_param(f'{d}/model.ncnn.param'); self.net.load_model(f'{d}/model.ncnn.bin'); self.t = 0
    def forward(self, x):
        outs = []
        for img in x:
            arr = np.ascontiguousarray(img.numpy(), np.float32); m = ncnn.Mat(arr)
            t = time.perf_counter()
            with self.net.create_extractor() as ex:
                ex.input('in0', m); _, o = ex.extract('out0'); outs.append(torch.from_numpy(np.array(o).copy()))
            self.t += time.perf_counter() - t
        return torch.stack(outs)

import multiprocessing as mp
if __name__ == '__main__':
    mp.set_start_method('fork')
    ap = argparse.ArgumentParser(description='mAP и время сети: PyTorch или ncnn (CPU/Vulkan, fp32/fp16)')
    ap.add_argument('mode', help='torch; иначе ncnn: начинается с vk — Vulkan, кончается на 16 — fp16 (vk16, vk32, cpu32)')
    ap.add_argument('imgsz', help='ширина входа (1280 или 960)')
    ap.add_argument('--weights', default='runs/scratch/best.pt', help='чекпоинт net.train (для mode=torch)')
    ap.add_argument('--model', default='', help='папка ncnn (по умолчанию sim/models/run4_<imgsz>_ncnn_model)')
    ap.add_argument('--images', default='quant_set/images/test', help='кадры с разметкой YOLO (deploy/make_quant_set.py)')
    a = ap.parse_args()
    mode = a.mode
    ds = BDD(list_images(a.images), (int(a.imgsz), int(a.imgsz)*9//16//32*32+32*(int(a.imgsz)*9//16%32>0)))
    loader = DataLoader(ds, 8, num_workers=4, collate_fn=collate)
    if mode == 'torch':
        model, names, _ = load(a.weights, 'cpu')
    else:
        names = ['pedestrian', 'rider', 'car', 'truck', 'bus', 'motorcycle', 'bicycle']
        model = NcnnModel(a.model or f'sim/models/run4_{a.imgsz}_ncnn_model', mode.startswith('vk'), mode.endswith('16'))
    with torch.no_grad():
        r = evaluate(model, loader, torch.device('cpu'), 7).compute()
    print(f'== {mode}' + (f', сеть {model.t / len(ds) * 1000:.1f} мс/кадр' if mode != 'torch' else ''))
    print(table(r, names), flush=True)
