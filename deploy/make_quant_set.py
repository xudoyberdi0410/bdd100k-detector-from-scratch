"""YOLO-набор из локальных кадров HF dgural/bdd100k для проверки квантизации.

test  — 1000 кадров теста прогона 1 (тот же shuffle, seed 42), которых нет в обучении прогона 2;
calib — 300 других кадров для калибровки INT8.
Запуск: python deploy/make_quant_set.py <samples.json> <папка с кадрами dgural/bdd100k> quant_set
"""
import json, os, random, sys
from pathlib import Path

CLASSES = ['pedestrian', 'rider', 'car', 'truck', 'bus', 'motorcycle', 'bicycle']
CLS_ID = {c: i for i, c in enumerate(CLASSES)}
samples_json, img_dir, out = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()

samples = json.load(open(samples_json))['samples']
random.Random(42).shuffle(samples)
have = {p.name for p in img_dir.iterdir()}
test = [s for s in samples[9000:] if Path(s['filepath']).name in have]
calib = [s for s in samples[:9000] if Path(s['filepath']).name in have][:300]

for split, ss in [('test', test), ('calib', calib)]:
    (out / 'images' / split).mkdir(parents=True, exist_ok=True)
    (out / 'labels' / split).mkdir(parents=True, exist_ok=True)
    for s in ss:
        name = Path(s['filepath']).name
        link = out / 'images' / split / name
        if not link.exists():
            os.symlink(img_dir / name, link)
        lines = []
        for d in s['detections']['detections']:
            if d['label'] in CLS_ID:
                x, y, w, h = d['bounding_box']
                lines.append(f"{CLS_ID[d['label']]} {x + w/2:.6f} {y + h/2:.6f} {w:.6f} {h:.6f}")
        (out / 'labels' / split / (Path(name).stem + '.txt')).write_text('\n'.join(lines))
    print(split, len(ss))

names = '\n'.join(f'  {i}: {c}' for i, c in enumerate(CLASSES))
for name, val in [('test', 'images/test'), ('calib', 'images/calib')]:
    (out / f'{name}.yaml').write_text(f'path: {out}\ntrain: images/calib\nval: {val}\nnames:\n{names}\n')
