"""PyTorch -> OpenVINO FP32 (<out>/fp32) и обычная квантизация NNCF в INT8 (<out>/int8).

python -m deploy.ov_export <W> <H> <out> [--weights runs/scratch/best.pt] [--calib quant_set/images/calib]
"""
import argparse, sys, numpy as np, torch, openvino as ov, nncf
from net.data import BDD, list_images
from net.evaluate import load
ap = argparse.ArgumentParser(description='PyTorch -> OpenVINO FP32 и INT8 (NNCF)')
ap.add_argument('W', type=int)
ap.add_argument('H', type=int)
ap.add_argument('out')
ap.add_argument('--weights', default='runs/scratch/best.pt', help='чекпоинт net.train')
ap.add_argument('--calib', default='quant_set/images/calib', help='кадры для калибровки (deploy/make_quant_set.py)')
a = ap.parse_args()
W, H = a.W, a.H; out = a.out
model, names, _ = load(a.weights, 'cpu')
ovm = ov.convert_model(model, example_input=torch.zeros(1, 3, H, W), input=[1, 3, H, W])
ov.save_model(ovm, f'{out}/fp32/model.xml', compress_to_fp16=False)
ds = BDD(list_images(a.calib), (W, H))
calib = nncf.Dataset(range(len(ds)), lambda i: (ds[i][0][None].float() / 255).numpy())
q = nncf.quantize(ovm, calib, preset=nncf.QuantizationPreset.MIXED, subset_size=300,
                  model_type=nncf.ModelType.TRANSFORMER if False else None,
                  ignored_scope=nncf.IgnoredScope(types=['SoftPlus', 'Sigmoid'], validate=False))
ov.save_model(q, f'{out}/int8/model.xml')
print('ok')
