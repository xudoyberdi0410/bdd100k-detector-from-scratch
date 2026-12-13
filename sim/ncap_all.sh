#!/usr/bin/env bash
# Полный прогон бенчмарка: 4 системы восприятия × день/ночь × 3 площадки × все скорости.
# Продолжает с места остановки (уже записанные заезды в runs.csv пропускаются).
set -e
cd "$(dirname "$0")"
OUT=../results/ncap
SITES="0 1 2"
.venv/bin/python ncap.py run --perception gt --out $OUT/gt --sites $SITES
.venv/bin/python ncap.py run --perception models/run2_best_ncnn_model --size 960 544 --out $OUT/run2_960 --sites $SITES
.venv/bin/python ncap.py run --perception models/coco11s_960_ncnn_model --size 960 544 --out $OUT/coco11s_960 --sites $SITES
.venv/bin/python ncap.py run --perception models/run1_best_ncnn_model --size 640 640 --out $OUT/run1_640 --sites $SITES
.venv/bin/python ncap.py report $OUT/gt $OUT/run2_960 $OUT/coco11s_960 $OUT/run1_640 --csv $OUT/summary.csv
