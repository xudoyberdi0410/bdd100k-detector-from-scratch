"""Собирает Colab-ноутбук прогона 4 на TPU: свой детектор из net/ с нуля, обучение net.tpu_train.

python build_tpu_notebook.py -> bdd100k_scratch_tpu.ipynb

Данные и сплит — как в прогоне 2 (Kaggle-ноутбук bdd100k_scratch_kaggle.ipynb), только полный BDD100K
скачивается с Kaggle через kagglehub, а подготовленный датасет кладётся в приватный HF-репозиторий,
чтобы следующие сессии Colab (бесплатная обрывается) не готовили его заново.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
CELLS = []


def md(src):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip()})


def code(src):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip()})


md("""
# Обнаружение пешеходов и транспортных средств: свой детектор с нуля на TPU, прогон 4

Сеть, функция потерь, назначение целей, аугментации и цикл обучения написаны сами (пакет `net/`, PyTorch),
веса случайные — без предобучения на COCO. Данные и сплит — как в прогонах 2–3, разрешение родное: кадр 1280×720
целиком (вход 1280×736), как в прогоне 3 — на 960 теряются пешеходы в 25–35 м (30–40 px на кадре).
Эталон для сравнения — YOLO11s с весов COCO на том же разрешении (прогон 3), так что разница в результатах —
это разница архитектуры и инициализации.

Обучение на TPU v5e-1 через TorchTPU (`net/tpu_train.py`): шаг обучения и оптимизатор скомпилированы
в графы XLA, формы тензоров постоянные, bf16.

Перед запуском:
1. **Среда выполнения → Сменить среду выполнения → v5e-1 TPU**.
2. Слева **🔑 Секреты** → `HF_TOKEN` (токен Hugging Face с правом записи), включить «Доступ из блокнота».
   Туда после каждой эпохи уходят веса, туда же — подготовленный датасет.
3. **Среда выполнения → Выполнить все**. Вкладку держать открытой: бесплатный Colab закрывает простаивающую сессию.

Если сессия оборвалась — снова «Выполнить все»: датасет скачается с HF готовым, обучение продолжится
с последней эпохи (`last.pt` из HF), время считается суммарно по всем сессиям.
""")

code("""
SMOKE = False      # True — проверка на TPU: датасет готовится полный (и кэшируется), обучение 15 мин на 2000 кадрах
TRAIN_HOURS = 0.25 if SMOKE else 10.5
IMGSZ, BATCH = 1280, 8   # вход сети 1280×736, кадры не уменьшаются

ROOT = '/content'
DS = f'{ROOT}/bdd_yolo'   # подготовленный датасет (~8 ГБ)
OUT = f'{ROOT}/out'

import os
print('CPU', os.cpu_count())
!df -h /content | tail -1
!free -g | head -2
!pip list 2>/dev/null | grep -iE '^(torch|torch[_-]tpu|libtpu|kagglehub|huggingface[_-]hub) '
!pip install -q opencv-python-headless  # в образе Colab для TPU OpenCV нет
""")

md("""
## 1. Hugging Face: веса и кэш датасета

TPU в этой ячейке не трогаем: обучение идёт отдельным процессом, а TPU может держать только один процесс.
""")

code("""
from google.colab import userdata
from huggingface_hub import HfApi, hf_hub_download

HF_TOKEN = userdata.get('HF_TOKEN')
os.environ['HF_TOKEN'] = HF_TOKEN  # для процесса обучения
api = HfApi(token=HF_TOKEN)
user = api.whoami()['name']
HF_REPO = f'{user}/bdd100k-scratch-tpu' + ('-smoke' if SMOKE else '')
DATA_REPO = f'{user}/bdd100k-yolo'
DATA_FILE = 'bdd_yolo1280.tar'
api.create_repo(HF_REPO, private=True, exist_ok=True)
api.create_repo(DATA_REPO, repo_type='dataset', private=True, exist_ok=True)
print('веса:', f'https://huggingface.co/{HF_REPO}')
""")

md("""
## 2. Данные

Первая сессия: полный BDD100K с Kaggle (`solesensei/solesensei_bdd100k`, 8 ГБ, без регистрации),
разметка в формат YOLO, кадры как есть (1280×720), всё пакуется в tar и в фоне уходит в HF.
Следующие сессии просто скачивают этот tar.

Сплит как в прогоне 2: из 70 000 train-кадров 2000 — валидация (seed 42), тест — все 10 000 официальных
val-кадров с разметкой det_20 из HF `dgural/bdd100k`, плюс 1000 тестовых кадров прогона 1.
""")

code("""
import glob, json, random, gc, shutil, subprocess, threading, time
from collections import Counter
from pathlib import Path

CLASSES = ['pedestrian', 'rider', 'car', 'truck', 'bus', 'motorcycle', 'bicycle']
CLS_ID = {c: i for i, c in enumerate(CLASSES)}
t_start = time.time()

if not Path(f'{DS}/done').exists() and api.file_exists(DATA_REPO, DATA_FILE, repo_type='dataset'):
    tar = hf_hub_download(DATA_REPO, DATA_FILE, repo_type='dataset', local_dir=ROOT, token=HF_TOKEN)
    print(f'скачано с HF за {time.time() - t_start:.0f} с')
    !tar -xf {tar} -C {ROOT} && rm {tar}

if not Path(f'{DS}/done').exists():
    import kagglehub
    KAGGLE = kagglehub.dataset_download('solesensei/solesensei_bdd100k')
    print(f'Kaggle: {KAGGLE}, {time.time() - t_start:.0f} с')

    def find(pattern):
        for depth in range(5):
            hits = glob.glob(f'{KAGGLE}/' + '*/' * depth + pattern)
            if hits:
                return hits[0]
        raise FileNotFoundError(pattern)

    IMG_ROOT = Path(find('bdd100k/bdd100k/images/100k'))
    train_imgs = {p.name: p for p in (IMG_ROOT / 'train').rglob('*.jpg')}
    val_imgs = {p.name: p for p in (IMG_ROOT / 'val').glob('*.jpg')}
    print('train', len(train_imgs), '| val', len(val_imgs))
    assert len(train_imgs) == 70000 and len(val_imgs) == 10000

    # Разметка train — старый формат BDD (классы person, motor, bike)
    OLD_NAMES = {'person': 'pedestrian', 'motor': 'motorcycle', 'bike': 'bicycle'}
    W, H = 1280, 720
    frames = json.load(open(find('bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json')))
    labels = {}
    for f in frames:
        lines = []
        for l in f.get('labels') or []:
            c = OLD_NAMES.get(l['category'], l['category'])
            if c not in CLS_ID or 'box2d' not in l:
                continue
            b = l['box2d']
            x1, x2 = max(0, min(b['x1'], b['x2'])), min(W, max(b['x1'], b['x2']))
            y1, y2 = max(0, min(b['y1'], b['y2'])), min(H, max(b['y1'], b['y2']))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            lines.append(f"{CLS_ID[c]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        labels[f['name']] = lines
    del frames; gc.collect()

    names = sorted(n for n in labels if n in train_imgs)
    random.Random(42).shuffle(names)
    splits = {'train': names[:-2000], 'val': names[-2000:]}

    # Тест: разметка det_20 из HF; тот же shuffle, что в прогоне 1 — его тест это последние 1000
    samples = json.load(open(hf_hub_download('dgural/bdd100k', 'samples.json', repo_type='dataset')))['samples']
    random.Random(42).shuffle(samples)
    run1_test = sorted(Path(s['filepath']).name for s in samples[9000:])
    meta = {}
    for s in samples:
        name = Path(s['filepath']).name
        lines = []
        for d in s['detections']['detections']:
            if d['label'] in CLS_ID:
                x, y, w, h = d['bounding_box']  # FiftyOne: левый верхний угол + размер, в долях кадра
                lines.append(f"{CLS_ID[d['label']]} {x + w/2:.6f} {y + h/2:.6f} {w:.6f} {h:.6f}")
        labels[name] = lines
        meta[name] = (s.get('timeofday') or {}).get('label')
    splits['test'] = sorted(val_imgs)
    print({k: len(v) for k, v in splits.items()})

    def link(job):  # жёсткая ссылка: ничего не копируется, кадр не пережимается
        src, dst = job
        if os.path.exists(dst):
            os.remove(dst)
        try:
            os.link(src, dst)
        except OSError:  # другой диск: Colab подключает свою копию датасета в /kaggle/input
            shutil.copyfile(src, dst)

    jobs = []
    for split, items in splits.items():
        (Path(DS) / 'images' / split).mkdir(parents=True, exist_ok=True)
        (Path(DS) / 'labels' / split).mkdir(parents=True, exist_ok=True)
        src_dir = val_imgs if split == 'test' else train_imgs
        for n in items:
            (Path(DS) / 'labels' / split / n.replace('.jpg', '.txt')).write_text('\\n'.join(labels[n]))
            jobs.append((src_dir[n], f'{DS}/images/{split}/{n}'))
    for job in jobs:
        link(job)
    print(len(jobs), 'кадров', f'{time.time() - t_start:.0f} с')

    # Тестовые подвыборки: весь тест, день/ночь, 1000 кадров прогона 1
    test_dir = Path(DS) / 'images' / 'test'
    subsets = {'test': splits['test'],
               'test_day': [n for n in splits['test'] if meta[n] == 'daytime'],
               'test_night': [n for n in splits['test'] if meta[n] == 'night'],
               'run1': run1_test}
    for name, items in subsets.items():
        Path(f'{DS}/{name}.txt').write_text('\\n'.join(str(test_dir / n) for n in items))
    if os.access(KAGGLE, os.W_OK):  # скачан kagglehub; копия Colab в /kaggle/input только для чтения
        shutil.rmtree(KAGGLE, ignore_errors=True)  # кадры остались по жёстким ссылкам, остальное не нужно
    Path(f'{DS}/done').touch()

    def cache():  # в фоне: обучение не ждёт
        subprocess.run(['tar', '-cf', f'{ROOT}/{DATA_FILE}', '-C', ROOT, Path(DS).name], check=True)
        api.upload_file(path_or_fileobj=f'{ROOT}/{DATA_FILE}', path_in_repo=DATA_FILE, repo_id=DATA_REPO,
                        repo_type='dataset')
        os.remove(f'{ROOT}/{DATA_FILE}')
        print('\\n[датасет сохранён в HF]', flush=True)
    threading.Thread(target=cache, daemon=True).start()

print(f'данные готовы за {(time.time() - t_start) / 60:.1f} мин')
for name in ('train', 'val'):
    print(name, len(os.listdir(f'{DS}/images/{name}')))
for name in ('test', 'test_day', 'test_night', 'run1'):
    print(name, len(Path(f'{DS}/{name}.txt').read_text().split()))
!du -sh {DS}
""")

md("""
## 3. Код детектора

Пакет `net/` записывается рядом с ноутбуком:

- `model.py` — сеть: CSP-backbone (stem + 4 стадии, SPPF), PAN-шея, развязанная голова без якорей на трёх
  масштабах (шаг 8, 16, 32), 11 млн параметров;
- `loss.py` — Task-Aligned Assigner (какие точки отвечают за объект) + BCE по классам + CIoU по рамкам;
- `data.py` — чтение разметки YOLO, мозаика, случайный масштаб/сдвиг, HSV, отражение; вход 16:9 (1280×736);
- `train.py` — цикл обучения на GPU (отсюда берутся аргументы и группы параметров);
- `tpu_train.py` — цикл обучения на TPU: SGD с разогревом, lr по времени, EMA весов, bf16;
- `metrics.py`, `evaluate.py` — NMS, AP по COCO (сверено с Ultralytics), recall по размеру объекта.
""")
code("os.chdir(ROOT)\nos.makedirs('net', exist_ok=True)")
for name in ("__init__.py", "model.py", "loss.py", "data.py", "metrics.py", "train.py", "tpu_train.py", "evaluate.py"):
    code(f"%%writefile net/{name}\n" + (HERE / "net" / name).read_text())

md("""
## 4. Обучение с нуля

Первые шаги долгие: XLA компилирует графы (шаг обучения, оптимизатор, forward валидации), это несколько минут.
Дальше строка лога раз в 100 шагов: скорость и сколько времени процесс ждал загрузчик данных
(если много — узкое место CPU, а не TPU). После каждой эпохи — метрики на 2000 валидационных кадрах,
`last.pt` / `best.pt` / `results.csv` уходят в HF.
""")

code("""
TRAIN_DIR = f'{OUT}/train'
os.makedirs(TRAIN_DIR, exist_ok=True)
resume = ''
if api.file_exists(HF_REPO, 'train/last.pt'):
    for f in ('last.pt', 'best.pt', 'results.csv'):
        hf_hub_download(HF_REPO, f'train/{f}', local_dir=OUT, token=HF_TOKEN)
    resume = '--resume'
    print('продолжаем с last.pt из HF')
WORKERS = max(os.cpu_count() - 2, 2)
limit = '--train-limit 2000 --val-limit 200' if SMOKE else ''
!cd {ROOT} && python -m net.tpu_train --data {DS} --out {TRAIN_DIR} --imgsz {IMGSZ} --batch {BATCH} --hours {TRAIN_HOURS} --workers {WORKERS} --hf-repo {HF_REPO} {resume} {limit}
""")

md("## 5. Кривые обучения")

code("""
import pandas as pd
import matplotlib.pyplot as plt

res = pd.read_csv(f'{TRAIN_DIR}/results.csv')
fig, ax = plt.subplots(1, 3, figsize=(18, 4))
res.plot(x='epoch', y=['box_loss', 'cls_loss'], ax=ax[0], title='потери на обучении')
res.plot(x='epoch', y=['mAP50', 'mAP50-95'], ax=ax[1], title='валидация')
res.plot(x='epoch', y=['P', 'R'], ax=ax[2], title='валидация')
plt.tight_layout(); plt.savefig(f'{OUT}/results.png', dpi=110); plt.show()
res.tail()
""")

md("""
## 6. Оценка на тесте

Те же тестовые выборки, что в прогонах 2–3: все 10 000 официальных val-кадров, день/ночь, 1000 кадров прогона 1.
Forward на TPU, NMS и метрики на CPU (`net/metrics.py` на одних и тех же прогнозах совпадает с Ultralytics).
Отдельным процессом — по той же причине, что и обучение.
""")

code("""
%%writefile tpu_test.py
import os, sys
os.environ.setdefault('TORCH_TPU_DEFER_AND_FUSE', '1')  # как в net.tpu_train, до import torch
import pandas as pd
import torch
from torch.utils.data import DataLoader
from net.data import BDD, collate, frame_size, list_images, worker_init
from net.evaluate import load
from net.tpu_train import make_eval

def main():
    weights, ds, out, workers, subsets = sys.argv[1:6]
    model, names, imgsz = load(weights, 'cpu')
    run = make_eval(model, torch.device('tpu'))
    B = 32
    for subset in subsets.split(','):
        data = BDD(list_images(f'{ds}/{subset}.txt'), frame_size(imgsz))
        stats = run(DataLoader(data, B, num_workers=int(workers), collate_fn=collate, worker_init_fn=worker_init), B)
        r = stats.compute()
        rows = {'все классы': {'P': r['mP'], 'R': r['mR'], 'mAP50': r['mAP50'], 'mAP50-95': r['mAP']}}
        for c in r['classes']:
            rows[names[c]] = {'P': r['P'][c], 'R': r['R'][c], 'mAP50': r['AP50'][c], 'mAP50-95': r['AP'][c]}
        pd.DataFrame(rows).T.round(4).to_csv(f'{out}/{subset}_metrics.csv')
        if subset == 'test':  # recall пешеходов по высоте рамки (во входе сети) в рабочей точке
            sizes = stats.recall_by_size(r['conf'], cls=names.index('pedestrian'))
            pd.DataFrame(sizes, columns=['от, px', 'до, px', 'рамок', 'R']).round(4).to_csv(
                f'{out}/pedestrian_recall_by_size.csv', index=False)
        print(f'{subset:11s} {len(data):6d} кадров  mAP50 {r["mAP50"]:.3f}', flush=True)


if __name__ == '__main__':  # загрузчики данных в отдельных процессах импортируют этот файл заново
    main()
""")

code("""
!cd {ROOT} && python tpu_test.py {TRAIN_DIR}/best.pt {DS} {OUT} {WORKERS} {'run1' if SMOKE else 'test,test_day,test_night,run1'}
if SMOKE:
    raise SystemExit('проверка прошла: SMOKE = False и снова «Выполнить все»')
test_table = pd.read_csv(f'{OUT}/test_metrics.csv', index_col=0)
test_table
""")

code("""
# YOLO11s с весов COCO на тех же 10 000 кадрах: прогон 2 (960) и прогон 3 (1280, дообучение прогона 2)
# — из results/run2/test_metrics.csv и results/run3/hf_output/test_metrics.csv
RUN2 = pd.DataFrame({
    'mAP50': [0.633, 0.690, 0.510, 0.841, 0.676, 0.665, 0.509, 0.541],
    'R':     [0.564, 0.603, 0.457, 0.784, 0.632, 0.578, 0.409, 0.486]},
    index=['все классы'] + CLASSES)
RUN3 = pd.DataFrame({
    'mAP50': [0.659, 0.725, 0.551, 0.858, 0.687, 0.671, 0.533, 0.587],
    'R':     [0.589, 0.627, 0.492, 0.769, 0.645, 0.608, 0.459, 0.521]},
    index=['все классы'] + CLASSES)
vs = pd.DataFrame({'YOLO11s 960 mAP50': RUN2['mAP50'], 'YOLO11s 1280 mAP50': RUN3['mAP50'], 'свой mAP50': test_table['mAP50'],
                   'YOLO11s 1280 R': RUN3['R'], 'свой R': test_table['R']})
vs['разница с YOLO11s 1280'] = (vs['свой mAP50'] - vs['YOLO11s 1280 mAP50']).round(3)
vs.to_csv(f'{OUT}/yolo_vs_scratch.csv')
vs
""")

code("""
pd.read_csv(f'{OUT}/pedestrian_recall_by_size.csv')
""")

code("""
day = pd.read_csv(f'{OUT}/test_day_metrics.csv', index_col=0)
night = pd.read_csv(f'{OUT}/test_night_metrics.csv', index_col=0)
cmp = pd.DataFrame({'день mAP50': day['mAP50'], 'ночь mAP50': night['mAP50']})
cmp['разница'] = (cmp['ночь mAP50'] - cmp['день mAP50']).round(3)
cmp.to_csv(f'{OUT}/day_vs_night.csv')
cmp
""")

code("""
# Те же 1000 кадров, что в прогоне 1 (YOLO11n, 640, 8000 кадров): прогоны 1, 2, 3 и свой
r1 = pd.read_csv(f'{OUT}/run1_metrics.csv', index_col=0)
vs1 = pd.DataFrame({'прогон 1': [0.425, 0.460, 0.289, 0.712, 0.487, 0.415, 0.337, 0.274],
                    'прогон 2': [0.620, 0.687, 0.450, 0.836, 0.680, 0.620, 0.540, 0.530],
                    'прогон 3': [0.672, 0.720, 0.562, 0.854, 0.683, 0.652, 0.655, 0.576]},
                   index=['все классы'] + CLASSES)
vs1['свой'] = r1['mAP50']
vs1.to_csv(f'{OUT}/run1_run2_run3_scratch.csv')
print('mAP50 на 1000 кадрах прогона 1')
vs1
""")

code("""
# Таблицы и графики — в HF рядом с весами
api.upload_folder(folder_path=OUT, repo_id=HF_REPO, commit_message='результаты', ignore_patterns=['train/*.pt'])
print(f'https://huggingface.co/{HF_REPO}/tree/main')
""")

nb = {"cells": CELLS, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "TPU", "colab": {"provenance": [], "gpuType": "V5E1"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}}
out = HERE / "bdd100k_scratch_tpu.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print(out)
