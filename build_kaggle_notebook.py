"""Собирает Kaggle-ноутбук на полном BDD100K.

python build_kaggle_notebook.py    -> bdd100k_yolo_kaggle.ipynb, прогон 2 (YOLO11s с весов COCO, imgsz 960)
python build_kaggle_notebook.py 3  -> bdd100k_yolo_kaggle_run3.ipynb, прогон 3 (дообучение прогона 2 на 1280)
python build_kaggle_notebook.py 4  -> bdd100k_scratch_kaggle.ipynb, прогон 4 (свой детектор из net/, с нуля, imgsz 1280)
"""
import json
import sys
from pathlib import Path

RUN = int(sys.argv[1]) if len(sys.argv) > 1 else 2
assert RUN in (2, 3, 4)

CELLS = []


def md(src):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip()})


def code(src):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.strip()})


def write_notebook(name):
    nb = {"cells": CELLS, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}}}
    out = Path(__file__).with_name(name)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print(out)


md("""
# Обнаружение пешеходов и транспортных средств на городских улицах (BDD100K + YOLO11), прогон 2

Полный BDD100K: 70 000 кадров для обучения, 10 000 официальных val-кадров для теста. Модель YOLO11s, imgsz 960.
""" if RUN == 2 else """
# Обнаружение пешеходов и транспортных средств на городских улицах (BDD100K + YOLO11), прогон 3

Дообучение модели прогона 2 (YOLO11s, imgsz 960) на родном разрешении кадров 1280×720 (imgsz 1280).
Зачем: в бенчмарке AEB модель пропускает пешеходов у бордюра в 25–35 м — на кадре это 30–40 px,
а при сжатии до 960 остаётся 22–30 px. Данные и сплит те же, что в прогоне 2.
""" if RUN == 3 else """
# Обнаружение пешеходов и транспортных средств на городских улицах: свой детектор с нуля, прогон 4

Сеть, функция потерь, назначение целей, аугментации и цикл обучения написаны сами (пакет `net/`, PyTorch),
веса случайные — без предобучения на COCO. Данные, сплит и бюджет времени — как в прогонах 2–3, разрешение родное:
кадр 1280×720 целиком (вход 1280×736), как в прогоне 3 — на 960 теряются пешеходы в 25–35 м (30–40 px на кадре).
Эталон — YOLO11s с весов COCO на том же разрешении (прогон 3), так что разница в результатах — это разница
архитектуры и инициализации.
""")

md("""

Перед запуском в Kaggle:
1. **Add Input** → датасет `solesensei/solesensei_bdd100k`.
2. **Settings → Accelerator → GPU T4 x2**, **Internet → On** (нужен телефон, подтверждённый в аккаунте).
3. **Add-ons → Secrets** → секрет `HF_TOKEN` (токен Hugging Face с правом записи, huggingface.co/settings/tokens).
   Тогда после каждой эпохи веса уходят в приватный репозиторий HF, и оборванную сессию можно продолжить.
4. Сначала проверка: `SMOKE = True`, **Run All** в интерактивной сессии (~15 мин).
5. Потом `SMOKE = False`, **Save Version → Save & Run All (Commit)**. Сессия идёт в фоне до 12 ч,
   браузер можно закрыть. Результаты появятся во вкладке **Output** версии.

Обучение ограничено по времени (`TRAIN_HOURS`), а не по числу эпох: """ + ("""Ultralytics после первой эпохи
пересчитывает число эпох и расписание learning rate так, чтобы уложиться в бюджет""" if RUN < 4 else """learning rate идёт по доле
израсходованного времени, а эпоха не начинается, если не успеет закончиться""") + """, и сессия заканчивается до лимита в 12 ч.
""")

code(("""
SMOKE = False      # True — быстрая проверка ноутбука на 2000 кадрах
TRAIN_HOURS = 0.15 if SMOKE else 10.5
MODEL, IMGSZ, BATCH = 'yolo11s.pt', 960, 32
""" if RUN == 2 else """
SMOKE = False      # True — быстрая проверка ноутбука на 2000 кадрах
TRAIN_HOURS = 0.15 if SMOKE else 10.5
BASE_REPO = 'bdd100k-yolo-run2'  # репозиторий HF с весами прогона 2 (train/weights/best.pt)
IMGSZ, BATCH = 1280, 16          # батч меньше: на 1280 кадр занимает в 1,8 раза больше памяти
""" if RUN == 3 else """
SMOKE = False      # True — быстрая проверка ноутбука на 2000 кадрах
TRAIN_HOURS = 0.15 if SMOKE else 10.5
IMGSZ, BATCH = 1280, 16  # как в прогоне 3; вход сети 1280×736
""") + """DEVICE = [0, 1]    # две T4 (DDP); для одной видеокарты — 0
WORKERS = 2        # на каждую видеокарту; у Kaggle 4 ядра
RESUME = False     # True — продолжить с last.pt из репозитория HF, если прошлая сессия оборвалась

OUT = '/kaggle/working'   # всё отсюда сохраняется в Output версии
DS = '/tmp/bdd_yolo'      # датасет (~6 ГБ) — вне Output, иначе упрёмся в лимит 20 ГБ

!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q """ + ('ultralytics==8.4.187 ' if RUN < 4 else '') + """huggingface_hub
!df -h /tmp | tail -1
""")

md("""
## 1. Где лежат данные

Kaggle-зеркало: картинки `images/100k/{train,val}` (train разложен по подпапкам trainA/trainB/testA/testB),
разметка — старый формат BDD (`bdd100k_labels_images_*.json`, классы `person`, `motor`, `bike`).

Для теста берём разметку с HF (`dgural/bdd100k`, формат det_20) — на ней считались метрики прогона 1,
и из неё же восстанавливаем те 1000 тестовых кадров прогона 1 для честного сравнения.
""")

code("""
import glob, os
from pathlib import Path

def find_input(pattern):
    # Kaggle кладёт датасет то в /kaggle/input/<slug>, то в /kaggle/input/datasets/<автор>/<slug>
    for depth in range(1, 5):
        hits = glob.glob('/kaggle/input/' + '*/' * depth + pattern)
        if hits:
            return hits[0]
    raise FileNotFoundError(pattern)

LABELS_TRAIN = find_input('bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json')
IMG_ROOT = Path(find_input('bdd100k/bdd100k/images/100k'))
print(LABELS_TRAIN, IMG_ROOT, sep='\\n')

train_imgs = {p.name: p for p in (IMG_ROOT / 'train').rglob('*.jpg')}
val_imgs = {p.name: p for p in (IMG_ROOT / 'val').glob('*.jpg')}
print('train', len(train_imgs), '| val', len(val_imgs))
assert len(train_imgs) == 70000 and len(val_imgs) == 10000
""")

md("""
## 2. Разметка в формат YOLO

Те же 7 классов, что в прогоне 1. Из 70 000 кадров 2000 откладываем на валидацию (выбор лучшей эпохи),
тест — все 10 000 официальных val-кадров, модель их не видит.
""")

code("""
import json, random, gc
from collections import Counter

CLASSES = ['pedestrian', 'rider', 'car', 'truck', 'bus', 'motorcycle', 'bicycle']
CLS_ID = {c: i for i, c in enumerate(CLASSES)}
OLD_NAMES = {'person': 'pedestrian', 'motor': 'motorcycle', 'bike': 'bicycle'}  # старый формат BDD
W, H = 1280, 720  # все кадры BDD100K одного размера

frames = json.load(open(LABELS_TRAIN))  # 1.4 ГБ, грузится 1–2 мин
labels = {}  # имя кадра -> строки YOLO
box_count = Counter()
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
        box_count[c] += 1
    labels[f['name']] = lines
del frames; gc.collect()

names = sorted(n for n in labels if n in train_imgs)
print('кадров с разметкой', len(labels), '| из них есть картинка', len(names))
random.Random(42).shuffle(names)
n_train, n_val = (2000, 200) if SMOKE else (len(names) - 2000, 2000)
splits = {'train': names[:n_train], 'val': names[n_train:n_train + n_val]}
for c in CLASSES:
    print(f'{c:12s} {box_count[c]:7d}')
""")

code("""
from huggingface_hub import hf_hub_download

samples = json.load(open(hf_hub_download('dgural/bdd100k', 'samples.json', repo_type='dataset')))['samples']
# Ровно как в прогоне 1: тот же порядок, тот же seed, последние 1000 — его тест
random.Random(42).shuffle(samples)
run1_test = {Path(s['filepath']).name for s in samples[9000:]}

meta = {}  # имя кадра -> время суток
for s in samples:
    name = Path(s['filepath']).name
    assert name in val_imgs, name
    lines = []
    for d in s['detections']['detections']:
        if d['label'] in CLS_ID:
            x, y, w, h = d['bounding_box']  # FiftyOne: левый верхний угол + размер, в долях кадра
            lines.append(f"{CLS_ID[d['label']]} {x + w/2:.6f} {y + h/2:.6f} {w:.6f} {h:.6f}")
    labels[name] = lines
    meta[name] = (s.get('timeofday') or {}).get('label')

splits['test'] = sorted(run1_test) if SMOKE else sorted(val_imgs)
print({k: len(v) for k, v in splits.items()})
""")

md("""
## 3. Подготовка картинок

Уменьшаем кадры 1280×720 до 960×540 один раз заранее. Обучение всё равно идёт на 960, а у Kaggle
всего 4 ядра процессора: декодировать маленький JPEG почти вдвое быстрее, и видеокарты меньше простаивают.
""" if RUN == 2 else """
## 3. Подготовка картинок

Обучение идёт на родном разрешении, поэтому кадры не пережимаем, а копируем в локальный `/tmp`.
Ссылки на Input не годятся: в фоновой сессии (Commit) датасет подключён по сети, чтение ~0,4 МБ/с на файл,
и обучение стояло бы в ожидании картинок. Копирование во много потоков прячет эту задержку.
""")

code("""
import cv2, shutil
from concurrent.futures import ThreadPoolExecutor  # cv2 отпускает GIL, потоков хватает

def resize(job):
    src, dst = job
    if IMGSZ >= W:  # родное разрешение — пережимать нечего, только скопировать на локальный диск
        shutil.copyfile(src, dst)
        return
    img = cv2.imread(str(src))
    cv2.imwrite(dst, cv2.resize(img, (IMGSZ, IMGSZ * H // W), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 93])

jobs = []
for split, items in splits.items():
    (Path(DS) / 'images' / split).mkdir(parents=True, exist_ok=True)
    (Path(DS) / 'labels' / split).mkdir(parents=True, exist_ok=True)
    src_dir = val_imgs if split == 'test' else train_imgs
    for n in items:
        (Path(DS) / 'labels' / split / n.replace('.jpg', '.txt')).write_text('\\n'.join(labels[n]))
        jobs.append((src_dir[n], f'{DS}/images/{split}/{n}'))

# Копирование упирается в задержку сетевого диска, а не в процессор — потоков нужно много
with ThreadPoolExecutor(64 if IMGSZ >= W else os.cpu_count() * 2) as pool:
    for i, _ in enumerate(pool.map(resize, jobs)):
        if i % 10000 == 0:
            print(i, '/', len(jobs))
!du -sh {DS}
""")

code("""
# Тестовые подвыборки: весь тест, день/ночь, и 1000 кадров прогона 1
test_dir = Path(DS) / 'images' / 'test'
subsets = {'test': splits['test'],
           'test_day': [n for n in splits['test'] if meta[n] == 'daytime'],
           'test_night': [n for n in splits['test'] if meta[n] == 'night'],
           'run1': sorted(run1_test)}
subsets['run1_day'] = [n for n in subsets['run1'] if meta[n] == 'daytime']
subsets['run1_night'] = [n for n in subsets['run1'] if meta[n] == 'night']

def write_yaml(name, test):
    names = '\\n'.join(f'  {i}: {c}' for i, c in enumerate(CLASSES))
    Path(f'{DS}/{name}.yaml').write_text(f"path: {DS}\\ntrain: images/train\\nval: images/val\\ntest: {test}\\nnames:\\n{names}\\n")
    return f'{DS}/{name}.yaml'

YAML = {}
for name, items in subsets.items():
    Path(f'{DS}/{name}.txt').write_text('\\n'.join(str(test_dir / n) for n in items))
    YAML[name] = write_yaml(name, f'{DS}/{name}.txt')
    print(f'{name:11s} {len(items):6d} кадров')
""")

md("## 4. Пример разметки")

code("""
import matplotlib.pyplot as plt

COLORS = [(255, 60, 60), (255, 160, 0), (0, 200, 255), (0, 120, 255), (160, 0, 255), (0, 220, 120), (255, 0, 200)]
fig, axes = plt.subplots(2, 2, figsize=(16, 9))
for ax, n in zip(axes.flat, random.sample(splits['train'], 4)):
    img = cv2.cvtColor(cv2.imread(f'{DS}/images/train/{n}'), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    for line in labels[n]:
        c, xc, yc, bw, bh = map(float, line.split())
        x1, y1 = int((xc - bw/2) * w), int((yc - bh/2) * h)
        x2, y2 = int((xc + bw/2) * w), int((yc + bh/2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[int(c)], 2)
        cv2.putText(img, CLASSES[int(c)], (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[int(c)], 1)
    ax.imshow(img); ax.axis('off')
plt.tight_layout(); plt.show()
""")

if RUN == 4:
    # Прогон 4 дальше идёт своим путём: обучение и оценка — код из net/, а не Ultralytics
    md("""
## 5. Резервная копия на Hugging Face

`net/train.py` сам отправляет `last.pt`, `best.pt` и `results.csv` после каждой эпохи (в фоне).
Если сессия оборвалась — `RESUME = True` и снова Save & Run All.
""")

    code("""
from huggingface_hub import HfApi, hf_hub_download

try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret('HF_TOKEN')
except Exception:
    HF_TOKEN = os.environ.get('HF_TOKEN')

HF_REPO = None
if HF_TOKEN:
    os.environ['HF_TOKEN'] = HF_TOKEN  # для процессов обучения
    api = HfApi(token=HF_TOKEN)
    HF_REPO = f"{api.whoami()['name']}/bdd100k-scratch" + ('-smoke' if SMOKE else '')
    api.create_repo(HF_REPO, private=True, exist_ok=True)
    print('резервная копия:', f'https://huggingface.co/{HF_REPO}')
else:
    print('HF_TOKEN не задан — резервной копии не будет, результаты только в Output')
""")

    md("""
## 6. Код детектора

Пакет `net/` записывается рядом с ноутбуком (и попадает в Output):

- `model.py` — сеть: CSP-backbone (stem + 4 стадии, SPPF), PAN-шея, развязанная голова без якорей на трёх
  масштабах (шаг 8, 16, 32), 11 млн параметров;
- `loss.py` — Task-Aligned Assigner (какие точки отвечают за объект) + BCE по классам + CIoU по рамкам;
- `data.py` — чтение разметки YOLO, мозаика, случайный масштаб/сдвиг, HSV, отражение; вход 16:9 (1280×736);
- `train.py` — SGD с разогревом, lr по времени, EMA весов, AMP, DDP на две T4, SyncBatchNorm;
- `metrics.py`, `evaluate.py` — NMS, AP по COCO (сверено с Ultralytics), recall по размеру объекта.
""")
    code("import os\nos.makedirs('net', exist_ok=True)")
    for name in ("__init__.py", "model.py", "loss.py", "data.py", "metrics.py", "train.py", "evaluate.py"):
        # у %%writefile пустое тело — ошибка в Jupyter, а __init__.py пустой
        body = (Path(__file__).parent / "net" / name).read_text() or "# пакет net\n"
        code(f"%%writefile net/{name}\n" + body)

    md("""
## 7. Обучение с нуля

Две T4 (`torchrun`, DDP), батч 32 делится между ними. Логи — по строке на 100 итераций,
после каждой эпохи — метрики на 2000 валидационных кадрах.
""")

    code("""
TRAIN_DIR = f'{OUT}/train'
extra = f'--hf-repo {HF_REPO}' if HF_REPO else ''
if RESUME:
    assert HF_REPO, 'для RESUME нужен секрет HF_TOKEN'
    for f in ('last.pt', 'best.pt', 'results.csv'):
        hf_hub_download(HF_REPO, f'train/{f}', local_dir=OUT, token=HF_TOKEN)
    extra += ' --resume'
!torchrun --nproc_per_node {len(DEVICE)} -m net.train --data {DS} --out {TRAIN_DIR} --imgsz {IMGSZ} --batch {BATCH} --hours {TRAIN_HOURS} --workers {WORKERS} {extra}
""")

    md("## 8. Кривые обучения")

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
## 9. Оценка на тесте

Те же тестовые выборки, что в прогонах 2–3: все 10 000 официальных val-кадров, день/ночь, 1000 кадров прогона 1.
Метрики считает `net/metrics.py` — на одних и тех же прогнозах он совпадает с Ultralytics.
""")

    code("""
import torch
from torch.utils.data import DataLoader
from net.data import BDD, collate, frame_size, worker_init
from net.evaluate import load
from net.metrics import evaluate as run_eval, postprocess

model, names, _ = load(f'{TRAIN_DIR}/best.pt', 'cuda')

def evaluate(subset, imgsz=IMGSZ):
    ds = BDD([test_dir / n for n in subsets[subset]], frame_size(imgsz))
    loader = DataLoader(ds, 32, num_workers=4, collate_fn=collate, worker_init_fn=worker_init)
    stats = run_eval(model, loader, torch.device('cuda'), len(names), half=True)
    r = stats.compute()
    rows = {'все классы': {'P': r['mP'], 'R': r['mR'], 'mAP50': r['mAP50'], 'mAP50-95': r['mAP']}}
    for c in r['classes']:
        rows[names[c]] = {'P': r['P'][c], 'R': r['R'][c], 'mAP50': r['AP50'][c], 'mAP50-95': r['AP'][c]}
    return pd.DataFrame(rows).T.round(3), stats, r

test_table, test_stats, test_r = evaluate('test')
test_table.to_csv(f'{OUT}/test_metrics.csv')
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
vs2 = pd.DataFrame({'YOLO11s 960 mAP50': RUN2['mAP50'], 'YOLO11s 1280 mAP50': RUN3['mAP50'], 'свой mAP50': test_table['mAP50'],
                    'YOLO11s 1280 R': RUN3['R'], 'свой R': test_table['R']})
vs2['разница с YOLO11s 1280'] = (vs2['свой mAP50'] - vs2['YOLO11s 1280 mAP50']).round(3)
vs2.to_csv(f'{OUT}/yolo_vs_scratch.csv')
vs2
""")

    code("""
# Recall пешеходов по высоте рамки (во входе 1280×736) в рабочей точке — где теряются мелкие
sizes = pd.DataFrame(test_stats.recall_by_size(test_r['conf'], cls=CLASSES.index('pedestrian')),
                     columns=['от, px', 'до, px', 'рамок', 'R']).round(3)
sizes.to_csv(f'{OUT}/pedestrian_recall_by_size.csv', index=False)
print('порог уверенности', round(test_r['conf'], 3))
sizes
""")

    code("""
day, night = evaluate('test_day')[0], evaluate('test_night')[0]
cmp = pd.DataFrame({'день mAP50': day['mAP50'], 'ночь mAP50': night['mAP50']})
cmp['разница'] = (cmp['ночь mAP50'] - cmp['день mAP50']).round(3)
cmp.to_csv(f'{OUT}/day_vs_night.csv')
cmp
""")

    code("""
# Те же 1000 кадров, что в прогоне 1 (YOLO11n, 640, 8000 кадров): прогоны 1, 2, 3 и свой
r1 = evaluate('run1')[0]
vs = pd.DataFrame({'прогон 1': [0.425, 0.460, 0.289, 0.712, 0.487, 0.415, 0.337, 0.274],
                   'прогон 2': [0.620, 0.687, 0.450, 0.836, 0.680, 0.620, 0.540, 0.530],
                   'прогон 3': [0.672, 0.720, 0.562, 0.854, 0.683, 0.652, 0.655, 0.576]},
                  index=['все классы'] + CLASSES)
vs['свой'] = r1['mAP50']
vs.to_csv(f'{OUT}/run1_run2_run3_scratch.csv')
print('mAP50 на 1000 кадрах прогона 1')
vs
""")

    md("""
## 10. Скорость (реальное время)

Одна T4, batch 1, FP16, вход 1280×736: подготовка кадра, сеть и NMS отдельно. Прогон 3 (YOLO11s, 1280) на той же T4 — 10,0 мс/кадр.
""")

    code("""
import copy, time
import numpy as np

m16 = copy.deepcopy(model).half()
ds = BDD([test_dir / n for n in subsets['test'][:300]], frame_size(IMGSZ))
t = {'подготовка': [], 'сеть': [], 'NMS': []}
with torch.no_grad():
    for i in range(len(ds)):
        t0 = time.perf_counter()
        x = ds[i][0].cuda()[None].half() / 255
        torch.cuda.synchronize(); t1 = time.perf_counter()
        out = m16(x)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        postprocess(out.float(), conf=0.25)
        torch.cuda.synchronize(); t3 = time.perf_counter()
        if i >= 20:  # прогрев
            for k, v in zip(t, (t1 - t0, t2 - t1, t3 - t2)):
                t[k].append(v * 1000)
speed = pd.DataFrame({k: [np.mean(v)] for k, v in t.items()}).round(2)
speed['всего, мс'] = speed.sum(1).round(2)
speed['кадров/с'] = (1000 / speed['всего, мс']).round(1)
speed.to_csv(f'{OUT}/speed_t4.csv', index=False)
speed
""")

    md("## 11. Предсказания на тестовых кадрах")

    code("""
fig, axes = plt.subplots(2, 2, figsize=(16, 9))
for ax, n in zip(axes.flat, random.sample(subsets['test_night'], 2) + random.sample(subsets['test_day'], 2)):
    img, _, _ = BDD([test_dir / n], frame_size(IMGSZ))[0]
    with torch.no_grad():
        det = postprocess(model(img.cuda()[None].float() / 255).float(), conf=0.35)[0].cpu().numpy()
    vis = np.ascontiguousarray(img.numpy().transpose(1, 2, 0))
    for x1, y1, x2, y2, s, c in det:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[int(c)], 2)
        cv2.putText(vis, f'{CLASSES[int(c)]} {s:.2f}', (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[int(c)], 1)
    ax.imshow(vis); ax.set_title(meta[n]); ax.axis('off')
plt.tight_layout(); plt.savefig(f'{OUT}/predictions.png', dpi=120); plt.show()
""")

    code("""
# Все результаты (таблицы, графики, код) — ещё и в HF
if HF_REPO:
    HfApi(token=HF_TOKEN).upload_folder(folder_path=OUT, repo_id=HF_REPO, commit_message='результаты',
                                        ignore_patterns=['.virtual_documents/*', '*.ipynb', 'net/__pycache__/*'])
    print(f'https://huggingface.co/{HF_REPO}/tree/main')
""")

    write_notebook('bdd100k_scratch_kaggle.ipynb')
    sys.exit()

md("""
## 5. Резервная копия на Hugging Face

Kaggle отдаёт `/kaggle/working` только после конца сессии. Чтобы обрыв не стоил всего обучения,
после каждой эпохи `last.pt` и `results.csv` (и `best.pt`, если он улучшился) уходят в приватный репозиторий HF
(в фоне, обучение не ждёт). Если сессия оборвалась — `RESUME = True` и снова Save & Run All.
""")

code("""
from huggingface_hub import HfApi, hf_hub_download

try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret('HF_TOKEN')
except Exception:
    HF_TOKEN = os.environ.get('HF_TOKEN')

HF_REPO = None
if HF_TOKEN:
    api = HfApi(token=HF_TOKEN)
    HF_USER = api.whoami()['name']
    HF_REPO = f"{HF_USER}/bdd100k-yolo-run""" + str(RUN) + """" + ('-smoke' if SMOKE else '')
    api.create_repo(HF_REPO, private=True, exist_ok=True)
    print('резервная копия:', f'https://huggingface.co/{HF_REPO}')
else:
    print('HF_TOKEN не задан — резервной копии не будет, результаты только в Output')

def backup(trainer):
    # Ultralytics зовёт это после сохранения last.pt, только в главном процессе.
    # Копируем веса и отправляем в фоне; если прошлая отправка ещё идёт — эту эпоху пропускаем.
    import shutil, threading
    from pathlib import Path
    from huggingface_hub import HfApi
    if backup.state.get('thread') and backup.state['thread'].is_alive():
        return
    stage = Path('/tmp/hf_stage')
    shutil.rmtree(stage, ignore_errors=True)
    (stage / 'weights').mkdir(parents=True)
    files = ['weights/last.pt', 'results.csv', 'args.yaml']
    if trainer.fitness == trainer.best_fitness:  # best.pt обновился в эту эпоху
        files.append('weights/best.pt')
    for f in files:
        if (trainer.save_dir / f).exists():
            shutil.copy(trainer.save_dir / f, stage / f)
    def upload(epoch=trainer.epoch + 1):
        try:
            HfApi(token=HF_TOKEN).upload_folder(folder_path=stage, path_in_repo='train', repo_id=HF_REPO,
                                                commit_message=f'epoch {epoch}')
        except Exception as e:
            print('резервная копия не ушла:', e)
    backup.state['thread'] = threading.Thread(target=upload)
    backup.state['thread'].start()
backup.state = {}
""")

md("""
## 6. Обучение YOLO11s

YOLO11s (9.4 млн параметров) — следующая по размеру после nano. Стартуем с весов COCO.
Обучение идёт на двух T4 сразу (DDP), батч 32 делится между ними.
""" if RUN == 2 else """
## 6. Дообучение на 1280

Стартуем с best.pt прогона 2 (берём из его репозитория HF). Модель уже обучена, поэтому learning rate
в 5 раз меньше стандартного (0.002 вместо 0.01) и разогрев короче: сеть привыкает к более крупным объектам,
а не учится заново. Две T4 (DDP), батч 16.
""")

code("""
from ultralytics import YOLO

if RESUME:
    assert HF_REPO, 'для RESUME нужен секрет HF_TOKEN'
    # Продолжение с последней эпохи из HF; время снова TRAIN_HOURS, схема обучения та же
    for f in ('train/weights/last.pt', 'train/results.csv'):
        hf_hub_download(HF_REPO, f, local_dir=OUT, token=HF_TOKEN)
    model = YOLO(f'{OUT}/train/weights/last.pt')
    if HF_REPO:
        model.add_callback('on_model_save', backup)
    model.train(resume=True, device=DEVICE, workers=WORKERS, time=TRAIN_HOURS)
else:
""" + ("""    model = YOLO(MODEL)
    if HF_REPO:
        model.add_callback('on_model_save', backup)
    model.train(data=YAML['test'], time=TRAIN_HOURS, epochs=100, imgsz=IMGSZ, batch=BATCH,
                device=DEVICE, workers=WORKERS, cache=False, patience=0, close_mosaic=3,
                project=OUT, name='train', exist_ok=True, seed=42)
""" if RUN == 2 else """    assert HF_REPO, 'веса прогона 2 лежат в приватном репозитории HF — нужен секрет HF_TOKEN'
    base = hf_hub_download(f'{HF_USER}/{BASE_REPO}', 'train/weights/best.pt', local_dir='/tmp/base', token=HF_TOKEN)
    model = YOLO(base)
    model.add_callback('on_model_save', backup)
    model.train(data=YAML['test'], time=TRAIN_HOURS, epochs=100, imgsz=IMGSZ, batch=BATCH,
                optimizer='SGD', lr0=0.002, warmup_epochs=1,
                device=DEVICE, workers=WORKERS, cache=False, patience=0, close_mosaic=3,
                project=OUT, name='train', exist_ok=True, seed=42)
""") + """
if HF_REPO:  # итоговые веса и графики, не дожидаясь оценки
    HfApi(token=HF_TOKEN).upload_folder(folder_path=f'{OUT}/train', path_in_repo='train', repo_id=HF_REPO,
                                        commit_message='обучение закончено')
""")

md("## 7. Кривые обучения")

code("""
from IPython.display import Image, display
display(Image(f'{OUT}/train/results.png', width=1100))
""")

md("""
## 8. Оценка на тесте

Основные цифры — на всех 10 000 тестовых кадрах. Отдельно — на тех же 1000 кадрах, что в прогоне 1:
только так сравнение честное.
""")

code("""
import pandas as pd

best = YOLO(f'{OUT}/train/weights/best.pt')

def evaluate(subset, imgsz=IMGSZ, plots=False):
    m = best.val(data=YAML[subset], split='test', imgsz=imgsz, batch=32, device=0, plots=plots,
                 project=OUT, name=f'{subset}_{imgsz}', exist_ok=True, verbose=False)
    rows = {'все классы': {'P': m.box.mp, 'R': m.box.mr, 'mAP50': m.box.map50, 'mAP50-95': m.box.map}}
    for i, c in enumerate(CLASSES):
        if i in m.box.ap_class_index:
            j = list(m.box.ap_class_index).index(i)
            p, r, ap50, ap = m.box.class_result(j)
            rows[c] = {'P': p, 'R': r, 'mAP50': ap50, 'mAP50-95': ap}
    return pd.DataFrame(rows).T.round(3)

test_table = evaluate('test', plots=True)
test_table.to_csv(f'{OUT}/test_metrics.csv')
test_table
""")

if RUN == 3:
    code("""
# Прогон 2 (YOLO11s, 960) на тех же 10 000 тестовых кадрах — из results/run2/test_metrics.csv
RUN2 = pd.DataFrame({
    'mAP50': [0.633, 0.690, 0.510, 0.841, 0.676, 0.665, 0.509, 0.541],
    'R':     [0.564, 0.603, 0.457, 0.784, 0.632, 0.578, 0.409, 0.486]},
    index=['все классы'] + CLASSES)
vs2 = pd.DataFrame({'прогон 2 mAP50': RUN2['mAP50'], 'прогон 3 mAP50': test_table['mAP50'],
                    'прогон 2 R': RUN2['R'], 'прогон 3 R': test_table['R']})
vs2['прирост mAP50'] = (vs2['прогон 3 mAP50'] - vs2['прогон 2 mAP50']).round(3)
vs2['прирост R'] = (vs2['прогон 3 R'] - vs2['прогон 2 R']).round(3)
vs2.to_csv(f'{OUT}/run2_vs_run3.csv')
vs2
""")

code("""
day, night = evaluate('test_day'), evaluate('test_night')
cmp = pd.DataFrame({'день mAP50': day['mAP50'], 'ночь mAP50': night['mAP50']})
cmp['разница'] = (cmp['ночь mAP50'] - cmp['день mAP50']).round(3)
cmp.to_csv(f'{OUT}/day_vs_night.csv')
cmp
""")

code("""
# Прогон 1 (YOLO11n, 640, 8000 кадров) — из results/test_metrics.csv
RUN1 = pd.DataFrame({
    'mAP50': [0.425, 0.460, 0.289, 0.712, 0.487, 0.415, 0.337, 0.274],
    'R':     [0.390, 0.412, 0.302, 0.672, 0.446, 0.374, 0.295, 0.232]},
    index=['все классы'] + CLASSES)
run2 = evaluate('run1')
vs = pd.DataFrame({'прогон 1 mAP50': RUN1['mAP50'], 'прогон 2 mAP50': run2['mAP50'],
                   'прогон 1 R': RUN1['R'], 'прогон 2 R': run2['R']})
vs['прирост mAP50'] = (vs['прогон 2 mAP50'] - vs['прогон 1 mAP50']).round(3)
vs.to_csv(f'{OUT}/run1_vs_run2.csv')
print('Те же 1000 тестовых кадров, что в прогоне 1. Разметка тоже та же (HF det_20).')
print('День / ночь mAP50:', evaluate('run1_day').loc['все классы', 'mAP50'],
      '/', evaluate('run1_night').loc['все классы', 'mAP50'], '(прогон 1: 0.441 / 0.391)')
vs
""")

code("""
display(Image(f'{OUT}/test_{IMGSZ}/confusion_matrix_normalized.png', width=800))
""")

md("""
## 9. Скорость (реальное время)

Замер по одному кадру (batch 1), как в машине: кадр пришёл — кадр обработан. Одна T4, FP16.
Заодно смотрим, сколько точности теряем, если запускать модель на 640 ради скорости.
""" if RUN == 2 else """
## 9. Скорость (реальное время)

Замер по одному кадру (batch 1), как в машине: кадр пришёл — кадр обработан. Одна T4, FP16.
Сравниваем 1280 с 960 прогона 2: сколько стоит родное разрешение по времени и что оно даёт по точности.
""")

code("""
import numpy as np

bench = [str(test_dir / n) for n in subsets['test'][:320]]
rows = {}
for sz in (""" + ('640' if RUN == 2 else '960') + """, IMGSZ):
    for p in bench[:20]:  # прогрев
        best.predict(p, imgsz=sz, quantize=16, device=0, verbose=False)
    sp = [best.predict(p, imgsz=sz, quantize=16, device=0, verbose=False)[0].speed for p in bench[20:]]
    ms = {k: np.mean([s[k] for s in sp]) for k in sp[0]}
    t = evaluate('test', imgsz=sz)
    rows[sz] = {'мс/кадр': sum(ms.values()), 'инференс, мс': ms['inference'], 'кадров/с': 1000 / sum(ms.values()),
                'mAP50': t.loc['все классы', 'mAP50'], 'R пешеходов': t.loc['pedestrian', 'R']}
speed = pd.DataFrame(rows).T.round(3)
speed.index.name = 'imgsz'
speed.to_csv(f'{OUT}/speed_t4.csv')
speed
""")

code("""
onnx_path = best.export(format='onnx', imgsz=IMGSZ, simplify=True)
!cp {onnx_path} {OUT}/best.onnx
!ls -lh {OUT}/train/weights {OUT}/best.onnx
""")

md("## 10. Предсказания на тестовых кадрах")

code("""
fig, axes = plt.subplots(2, 2, figsize=(16, 9))
for ax, n in zip(axes.flat, random.sample(subsets['test_night'], 2) + random.sample(subsets['test_day'], 2)):
    r = best.predict(str(test_dir / n), imgsz=IMGSZ, conf=0.35, device=0, verbose=False)[0]
    ax.imshow(r.plot()[:, :, ::-1]); ax.set_title(meta[n]); ax.axis('off')
plt.tight_layout(); plt.savefig(f'{OUT}/predictions.png', dpi=120); plt.show()
""")

code("""
# Все результаты (таблицы, графики, ONNX) — ещё и в HF
if HF_REPO:
    HfApi(token=HF_TOKEN).upload_folder(folder_path=OUT, repo_id=HF_REPO, commit_message='результаты',
                                        ignore_patterns=['yolo11*.pt', '.virtual_documents/*', '*.ipynb'])
    print(f'https://huggingface.co/{HF_REPO}/tree/main')
""")

write_notebook('bdd100k_yolo_kaggle.ipynb' if RUN == 2 else 'bdd100k_yolo_kaggle_run3.ipynb')
