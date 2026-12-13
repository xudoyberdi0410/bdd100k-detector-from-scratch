#!/usr/bin/env bash
# NCAP для прогона 3 (дообучение на 1280), сводка с шестью системами.
set -e
cd "$(dirname "$0")"
OUT=../results/ncap
CARLA=${CARLA_ROOT:-$HOME/carla}  # папка CARLA 0.9.16
if ! ss -ltn | grep -q ":2000 "; then
    "$CARLA/CarlaUE4.sh" -vulkan -quality-level=Epic -RenderOffScreen -nosound > "$CARLA/server.log" 2>&1 &
    trap 'pkill -x CarlaUE4-Linux-' EXIT
    until ss -ltn | grep -q ":2000 "; do sleep 1; done
    sleep 15
fi
.venv/bin/python ncap.py run --perception models/run3_1280_ncnn_model --size 1280 736 --out $OUT/run3_1280 --sites 0 1 2
.venv/bin/python ncap.py report $OUT/gt $OUT/run3_1280 $OUT/run2_1280 $OUT/run2_960 $OUT/coco11s_960 $OUT/run1_640 --csv $OUT/summary.csv
