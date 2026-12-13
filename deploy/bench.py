"""OpenVINO на ноутбуке: CPU, встройка, оба. Задержка (1 запрос) и пропускная способность (асинхронно).

python bench.py [model.xml]
"""
import sys, time, threading, numpy as np, openvino as ov
core = ov.Core(); core.set_property({'CACHE_DIR': 'ov_cache'})
INT8 = sys.argv[1] if len(sys.argv) > 1 else 'models/run4_1280_openvino_int8/model.xml'
x = np.random.rand(1, 3, 736, 1280).astype(np.float32)

def latency(dev, xml=INT8, sec=15):
    t = time.perf_counter(); c = core.compile_model(xml, dev, {'PERFORMANCE_HINT': 'LATENCY'}); tc = time.perf_counter() - t
    for _ in range(3): c(x)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < sec: c(x); n += 1
    ms = (time.perf_counter() - t0) / n * 1000
    print(f'{dev:14s} задержка {ms:5.0f} мс  ({1000/ms:4.1f} к/с), компиляция {tc:.0f} с', flush=True)

def throughput(dev, xml=INT8, sec=20):
    c = core.compile_model(xml, dev, {'PERFORMANCE_HINT': 'THROUGHPUT'})
    q = ov.AsyncInferQueue(c); n = [0]
    q.set_callback(lambda r, u: n.__setitem__(0, n[0] + 1))
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < sec: q.start_async({0: x})
    q.wait_all(); fps = n[0] / (time.perf_counter() - t0)
    print(f'{dev:14s} поток кадров {fps:4.1f} к/с ({len(q)} запросов параллельно)', flush=True)

if __name__ == '__main__':
    for d in ('GPU', 'CPU'): latency(d)
    for d in ('GPU', 'CPU', 'MULTI:GPU,CPU'): throughput(d)
