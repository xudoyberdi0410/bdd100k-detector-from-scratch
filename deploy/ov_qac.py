"""INT8 с контролем точности: nncf.quantize_with_accuracy_control оставляет в FP32 узлы, на которых mAP50
падает больше чем на 0.005 (на этой модели — сложение/вычитание при декодировании рамок). Читает <out>/fp32,
пишет <out>/int8ac. Около 40 минут на CPU.

python -m deploy.ov_qac <W> <H> <out> [--calib quant_set/images/calib]
"""
import argparse, sys, numpy as np, torch, openvino as ov, nncf
from net.data import BDD, list_images
from net.metrics import Stats, postprocess
ap = argparse.ArgumentParser(description='OpenVINO INT8 с контролем точности (NNCF)')
ap.add_argument('W', type=int)
ap.add_argument('H', type=int)
ap.add_argument('out', help='папка, где лежит fp32/model.xml от deploy.ov_export')
ap.add_argument('--calib', default='quant_set/images/calib', help='кадры для калибровки (deploy/make_quant_set.py)')
a = ap.parse_args()
W, H, out = a.W, a.H, a.out
m = ov.Core().read_model(f'{out}/fp32/model.xml')
ds = BDD(list_images(a.calib), (W, H))
def item(i):
    img, t, _ = ds[i]
    return (img[None].float() / 255).numpy(), t.numpy()
items = [item(i) for i in range(len(ds))]
calib = nncf.Dataset(items, lambda it: it[0])
def validate(compiled, data):
    st = Stats(7); outs = []
    for x, t in data:
        o = torch.from_numpy(compiled(x)[0])
        st.add(postprocess(o)[0].numpy(), t[t[:, 0] >= 0])
        outs.append(None)
    return float(st.compute()['mAP50'])
q = nncf.quantize_with_accuracy_control(m, calib, nncf.Dataset(items, lambda it: it), validate, max_drop=0.005,
        drop_type=nncf.DropType.ABSOLUTE, preset=nncf.QuantizationPreset.MIXED, subset_size=300,
        ignored_scope=nncf.IgnoredScope(types=['SoftPlus'], validate=False))
ov.save_model(q, f'{out}/int8ac/model.xml')
print('ok')
