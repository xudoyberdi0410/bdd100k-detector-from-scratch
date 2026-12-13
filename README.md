# Pedestrian and vehicle detection on BDD100K, trained from scratch

A one-stage object detector written in PyTorch and trained from random initialization on BDD100K (7 classes: pedestrian, rider, car, truck, bus, motorcycle, bicycle). The repository also has the export path to ncnn (Vulkan GPU) and OpenVINO INT8 (Intel CPU and iGPU), and a CARLA closed-loop test modelled on Euro NCAP AEB pedestrian and cyclist scenarios.

![Predictions on BDD100K val frames](results/run4/hf_output/predictions.png)

## Architecture

- Backbone: stem plus four CSP stages, SPPF at stride 32 (width 0.5, depth 0.33).
- Neck: PAN, top-down then bottom-up, over P3-P5.
- Head: decoupled and anchor-free on strides 8/16/32. Each grid point predicts class logits and four distances to the box sides (softplus times stride). Box decoding runs in FP32 even under autocast.
- Loss: task-aligned assigner (top-10, alpha 0.5, beta 6), BCE for classes, CIoU for boxes.
- 11.1M parameters (YOLO11s with 7 classes: 9.4M).
- Inference output has the same layout as an Ultralytics YOLO export, `(4 + nc, anchors)`, so the ncnn/OpenVINO runners and the CARLA tools accept either model.

Code: `net/model.py`, `net/loss.py`, `net/data.py` (16:9 input instead of a square one, mosaic, random scale and shift, HSV, flip), `net/train.py`, `net/metrics.py` (NMS and COCO-style AP, written to follow Ultralytics so the numbers are comparable; `python -m net.metrics` runs both on the same predictions).

## Data and training

- Train: BDD100K train split, 69,863 labelled frames; 2,000 held out for validation (seed 42), 67,863 used for training.
- Test: the 10,000 frames of the official BDD100K val split, never used for training or model selection. Test labels come from the det_20 release (Hugging Face `dgural/bdd100k`).
- Input 1280x736 (full 1280x720 frame, padded to a multiple of 32).
- Kaggle, 2x Tesla T4, DDP with SyncBatchNorm, AMP, batch 16, gradient accumulation to 64 images per step.
- SGD (lr 0.01, Nesterov momentum 0.937), 3 warm-up epochs, learning rate decays linearly with the elapsed share of a fixed time budget, mosaic switched off for the last 10% of it, EMA of weights.
- Budget 10.5 h: 22 epochs in 10.2 h (`results/run4/hf_output/train/results.csv`, curves in `results.png`).

The baseline is Ultralytics YOLO11s, COCO-pretrained, fine-tuned on the same split and test set: 35 epochs at 960 px, then 20 epochs at 1280 px, about 21 h on the same 2x T4.

## Results

BDD100K official val, 10,000 frames, input 1280x736:

| | From scratch (this repo) | YOLO11s, COCO-pretrained |
|---|---|---|
| Parameters | 11.1M | 9.4M |
| Training on BDD100K | 22 epochs, 10.2 h | 55 epochs, ~21 h |
| mAP50 | 0.599 | 0.659 |
| mAP50-95 | 0.360 | 0.408 |
| Precision / recall | 0.695 / 0.538 | 0.733 / 0.589 |
| Pedestrian AP50 / recall | 0.683 / 0.593 | 0.725 / 0.627 |
| Network time, T4, FP16, batch 1 * | 11.8 ms | 10.0 ms |

\* Measured by different scripts (own loop vs Ultralytics `predict`).

Most of the gap is in the rare two-wheeler classes (rider, motorcycle, bicycle: 0.086 to 0.111 AP50 below YOLO11s). On cars the difference is 0.015 (0.843 vs 0.858). Day/night mAP50 is 0.614 / 0.553. Pedestrian recall depends strongly on box height: 0.08 below 16 px, 0.29 at 16-32 px, 0.60 at 32-64 px, 0.78 at 64-128 px, 0.84 above 128 px. On a T4 the whole loop (image loading, network, NMS) takes 20.0 ms per frame.

Files: `results/run4/hf_output/` (this model: `test_metrics.csv`, `yolo_vs_scratch.csv`, `day_vs_night.csv`, `pedestrian_recall_by_size.csv`, `speed_t4.csv`), `results/run3/hf_output/` (YOLO11s at 1280), `results/run2/` (YOLO11s at 960).

### Deployment

Measured on 818 frames of the official val split (9,949 boxes), input 1280x736, batch 1, network time only. INT8 calibration used 300 other val frames. Log: `results/deploy/measurements_2026-10-28.txt`.

| Device | Runtime, precision | Time per frame | mAP50 | Pedestrian AP50 |
|---|---|---|---|---|
| CPU, PyTorch reference | FP32 | | 0.607 | 0.683 |
| AMD RX 580 | ncnn Vulkan, FP16 | 29.5 ms | 0.607 | 0.681 |
| Intel i5-13400F | OpenVINO, FP32 | 123.0 ms | | |
| Intel i5-13400F | OpenVINO, INT8 (plain post-training quantization) | 39.6 ms | 0.593 | 0.640 |
| Intel i5-13400F | OpenVINO, INT8 with accuracy control | 36.7 ms | 0.605 | 0.685 |
| Intel UHD Graphics (i3-1115G4 laptop) | OpenVINO, INT8 with accuracy control | 42-43 ms | 0.608 | 0.682 |

Plain NNCF quantization lost 0.043 pedestrian AP50. With `nncf.quantize_with_accuracy_control` (`deploy/ov_qac.py`) only two operations went back to FP32, an add and a subtract in the box decoding, which works in pixel coordinates up to 1280. That recovered the accuracy, and the model did not get slower (36.7 vs 39.6 ms). On the laptop the full video loop (`deploy/detect.py`: decode, inference, NMS, drawing) ran at 23.0 FPS on a 1280x720 video.

## Repository layout

```
net/                     model, loss, data, training (GPU and TPU), metrics, evaluation, ncnn export
build_kaggle_notebook.py generator for the Kaggle notebooks below
bdd100k_scratch_kaggle.ipynb    data preparation + training + test of this model (2x T4)
bdd100k_yolo_kaggle.ipynb       YOLO11s baseline at 960
bdd100k_yolo_kaggle_run3.ipynb  YOLO11s baseline continued at 1280
build_tpu_notebook.py, bdd100k_scratch_tpu.ipynb   Colab TPU variant
deploy/                  OpenVINO export and INT8 quantization, ncnn/OpenVINO evaluation, video/webcam runner
sim/                     CARLA demo, CARLA frame evaluation, NCAP-style AEB benchmark
tools/overfit.py         sanity check: the network must memorize 16 frames
results/                 metrics behind the numbers above
```

Code comments, notebook text and console messages are in Russian.

## Install

```
python -m venv .venv && . .venv/bin/activate
pip install torch torchvision opencv-python numpy pyyaml   # training and evaluation
pip install pnnx ncnn                                       # ncnn export and evaluation
pip install openvino nncf                                   # OpenVINO and INT8
```

Tested locally with Python 3.14, torch 2.14, ncnn 1.0.20261020, pnnx 20260526, openvino 2026.4, nncf 3.4. Trained weights and datasets are not in the repository.

## Train

The run reported above is `bdd100k_scratch_kaggle.ipynb` (regenerate with `python build_kaggle_notebook.py 4`). On Kaggle: add the dataset `solesensei/solesensei_bdd100k` as input, select GPU T4 x2 and turn internet on, optionally add a `HF_TOKEN` secret so checkpoints are pushed to a private Hugging Face repo after every epoch. The notebook converts the labels to YOLO format in `/tmp/bdd_yolo`, trains with `torchrun`, then writes the test CSVs to the output.

With a dataset already in YOLO layout (`images/{train,val}/*.jpg`, `labels/{train,val}/*.txt`, one `class cx cy w h` line per box, normalized):

```
torchrun --nproc_per_node 2 -m net.train --data /path/to/bdd_yolo --out runs/scratch --imgsz 1280 --batch 16 --hours 10.5
python -m net.train --data /path/to/bdd_yolo --out runs/scratch      # single GPU or CPU
python -m tools.overfit /path/to/bdd_yolo/images/train 400            # sanity check on 16 frames
```

`--resume` continues from `runs/scratch/last.pt`. `best.pt` holds the EMA weights.

`net/tpu_train.py` is a port of the same training step to TorchTPU/XLA (static shapes, compiled graphs, bf16; `--device cpu --backend aot_eager --strict` checks it without a TPU). A smoke run on a Colab TPU v5e-1 gave NaN losses from the first epoch and the cause was not found, so all results above come from the GPU run.

## Evaluate

```
python -m net.evaluate runs/scratch/best.pt /path/to/bdd_yolo/images/test --csv test.csv
```

The image argument is a folder or a `.txt` list of paths. The script prints per-class P/R/AP and pedestrian recall by box height.

## Export

ncnn (folder with `model.ncnn.param`, `model.ncnn.bin`, `metadata.yaml`):

```
python -m net.export runs/scratch/best.pt sim/models/scratch_1280_ncnn --imgsz 1280
```

OpenVINO INT8. The test and calibration sets are built from `samples.json` and the frames of the Hugging Face dataset `dgural/bdd100k`:

```
python deploy/make_quant_set.py samples.json /path/to/frames quant_set
python -m deploy.ov_export 1280 736 ov --weights runs/scratch/best.pt   # ov/fp32 and ov/int8
python -m deploy.ov_qac 1280 736 ov                                      # ov/int8ac, about 40 min on CPU
python -m deploy.eval_ov ov/int8ac/model.xml 1280 736                    # mAP; --speed for latency, --device GPU for an Intel iGPU
python -m deploy.eval_ncnn vk16 1280 --model sim/models/scratch_1280_ncnn
python deploy/detect.py video.mp4 --model ov/int8ac/model.xml --device GPU
```

OpenVINO on an Intel iGPU needs the Intel compute runtime (OpenCL).

## Simulation (CARLA)

Requires a CARLA 0.9.16 server and a Python 3.12 environment in `sim/.venv` with `carla==0.9.16 pygame ncnn opencv-python numpy pyyaml`. Models are ncnn folders in `sim/models/`; pass the input size the model was exported with.

```
cd sim
CARLA_ROOT=/path/to/carla ./run.sh --model models/scratch_1280_ncnn --size 1280 736
.venv/bin/python eval_carla.py collect --out data/day --weather 0 --n 300
.venv/bin/python eval_carla.py eval data/day --models models/scratch_1280_ncnn --size 1280 736
.venv/bin/python ncap.py run --perception models/scratch_1280_ncnn --size 1280 736 --out ../results/ncap/scratch_1280 --sites 0 1 2
.venv/bin/python ncap.py report ../results/ncap/gt ../results/ncap/scratch_1280 --csv ../results/ncap/summary_scratch.csv
```

`run.sh` starts the server if port 2000 is closed and opens `demo.py`: an ego car on autopilot in town traffic, detections drawn on the hood camera, and a simple brake trigger when a pedestrian box is close in front. `eval_carla.py` saves RGB frames with instance segmentation and scores AP50 per group (pedestrian, vehicle, two-wheeler) against boxes derived from the segmentation.

`ncap.py` runs the whole chain in closed loop: camera, detector, distance from the road plane, tracking, braking. Scenarios follow the Euro NCAP VRU protocol v10.0.5 (CPFA-50, CPNA-25/75, CPNC-50, CPLA-25/50, CBNA-50, CBFA-50, CBLA-50), plus two scenarios where braking is a false positive. Scoring uses the protocol's speed-reduction formula. `--perception gt` uses boxes from instance segmentation as an upper bound, `--perception none` checks that each scenario ends in a collision without braking. `results/ncap/summary.csv` holds the scores for the YOLO11 baselines and the `gt` bound; the from-scratch model has not been run through this benchmark yet.
