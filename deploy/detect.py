"""Свой детектор (прогон 4, INT8) на ноутбуке через OpenVINO: видео или веб-камера -> рамки.

python detect.py <видео | номер камеры> [--device GPU|CPU|MULTI:GPU,CPU] [--out out.mp4] [--no-show]

Пока сеть считает кадр N, основной поток читает и готовит кадр N+1 (AsyncInferQueue на 2 запроса):
на встройке Intel сеть занимает ~42 мс, и декодирование с рисованием прячутся за ней.
"""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

HERE = Path(__file__).parent
NAMES = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle"]
COLORS = [(60, 60, 255), (0, 140, 255), (255, 180, 0), (255, 90, 0), (200, 0, 200), (0, 220, 220), (80, 220, 80)]
W, H = 1280, 736  # вход сети: кадр 16:9, вписанный с полями (кратно 32)


def letterbox(bgr):
    h, w = bgr.shape[:2]
    r = min(W / w, H / h)
    nw, nh = round(w * r), round(h * r)
    dx, dy = (W - nw) // 2, (H - nh) // 2
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR) if r != 1 else bgr
    out = np.full((H, W, 3), 114, np.uint8)
    out[dy:dy + nh, dx:dx + nw] = img
    x = out[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255  # BGR HWC -> RGB NCHW
    return np.ascontiguousarray(x), (r, dx, dy)


def decode(out, geom, conf=0.3, iou=0.5):
    """(4 + nc, A): cx, cy, w, h во входе сети и вероятности классов -> [(класс, conf, x1, y1, x2, y2)] в кадре."""
    r, dx, dy = geom
    scores = out[4:]
    cls = scores.argmax(0)
    p = scores[cls, np.arange(scores.shape[1])]
    keep = p > conf
    b, cls, p = out[:4, keep].T, cls[keep], p[keep]
    if not len(p):
        return []
    x1 = (b[:, 0] - b[:, 2] / 2 - dx) / r
    y1 = (b[:, 1] - b[:, 3] / 2 - dy) / r
    bw, bh = b[:, 2] / r, b[:, 3] / r
    idx = cv2.dnn.NMSBoxesBatched(np.stack([x1, y1, bw, bh], 1).tolist(), p.tolist(), cls.tolist(), conf, iou)
    return [(int(cls[i]), float(p[i]), int(x1[i]), int(y1[i]), int(x1[i] + bw[i]), int(y1[i] + bh[i]))
            for i in np.array(idx).flatten()]


def draw(bgr, dets, fps, device):
    for c, p, x1, y1, x2, y2 in dets:
        cv2.rectangle(bgr, (x1, y1), (x2, y2), COLORS[c], 2)
        label = f"{NAMES[c]} {p:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(bgr, (x1, y1 - th - 6), (x1 + tw + 4, y1), COLORS[c], -1)
        cv2.putText(bgr, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    n_ped = sum(d[0] == 0 for d in dets)
    hud = f"{device}  {fps:4.1f} FPS  pedestrians {n_ped}  objects {len(dets)}"
    cv2.rectangle(bgr, (0, 0), (len(hud) * 11 + 16, 32), (0, 0, 0), -1)
    cv2.putText(bgr, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="видеофайл или номер веб-камеры")
    ap.add_argument("--model", default=str(HERE / "models/run4_1280_openvino_int8/model.xml"))
    ap.add_argument("--device", default="GPU", help="GPU (встройка), CPU или MULTI:GPU,CPU")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--out", default=None, help="записать результат в .mp4")
    ap.add_argument("--no-show", action="store_true", help="без окна (по ssh)")
    ap.add_argument("--fullscreen", action="store_true", help="окно на весь экран (для показа)")
    a = ap.parse_args()

    core = ov.Core()
    core.set_property({"CACHE_DIR": str(HERE / "ov_cache")})  # скомпилированные ядра встройки: со 2-го запуска старт ~1 с
    model = core.compile_model(a.model, a.device, {"PERFORMANCE_HINT": "LATENCY"})
    queue = ov.AsyncInferQueue(model, 2)

    if a.source.isdigit():  # веб-камера: по умолчанию отдаёт 640×480, просим 1280×720
        cap = cv2.VideoCapture(int(a.source), cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    else:
        cap = cv2.VideoCapture(a.source)
    if not cap.isOpened():
        raise SystemExit(f"не открылся источник: {a.source}")
    if a.fullscreen and not a.no_show:
        cv2.namedWindow("detector", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("detector", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    writer = None
    times = deque(maxlen=30)
    done = []  # (кадр, рамки) в порядке готовности

    def ready(req, frame_geom):
        frame, geom = frame_geom
        done.append((frame, decode(req.get_output_tensor(0).data[0], geom, a.conf)))

    queue.set_callback(ready)
    n = 0
    stop = False
    quit_all = []

    def show():
        nonlocal writer, n, stop
        while done:
            f, dets = done.pop(0)
            times.append(time.perf_counter())
            fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
            draw(f, dets, fps, a.device)
            n += 1
            if a.out:
                if writer is None:
                    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
                    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (f.shape[1], f.shape[0]))
                writer.write(f)
            if not a.no_show:
                cv2.imshow("detector", f)
                key = cv2.waitKey(1)
                if key & 0xFF in (ord("q"), ord("Q")) or key in (ord("й"), ord("Й")):  # Q, и в русской раскладке — выйти из показа
                    quit_all.append(True)
                stop |= key & 0xFF == 27 or bool(quit_all)

    t_start = time.perf_counter()
    try:
        while not stop:
            ok, frame = cap.read()
            if not ok:
                break
            x, geom = letterbox(frame)
            queue.start_async({0: x}, (frame, geom))  # ждёт, только если оба запроса заняты
            show()
    except KeyboardInterrupt:  # Ctrl+C — та же остановка, что Esc
        pass
    queue.wait_all()
    show()
    cap.release()
    if writer:
        writer.release()
    dt = time.perf_counter() - t_start
    print(f"{n} кадров за {dt:.1f} с: {n / dt:.1f} FPS на {a.device}")
    if quit_all:
        raise SystemExit(3)  # код 3 — выход по Q: скрипт, который крутит несколько роликов подряд, по нему останавливается


if __name__ == "__main__":
    main()
