"""Экспорт в NCNN (через pnnx) для инференса на RX 580 по Vulkan: sim/detector.py, демо и NCAP.

python -m net.export <best.pt> <папка вывода> [--imgsz 960]

Папка получается того же вида, что у экспорта Ultralytics: model.ncnn.param/.bin (вход in0, выход out0
формы (4 + nc, A)) и metadata.yaml с именами классов.
"""
import argparse
import tempfile
from pathlib import Path

import pnnx
import torch

from net.data import frame_size
from net.evaluate import load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("out")
    p.add_argument("--imgsz", type=int, default=0)
    a = p.parse_args()

    model, names, imgsz = load(a.weights, "cpu")
    W, H = frame_size(a.imgsz or imgsz)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        pnnx.export(model, f"{tmp}/model.pt", (torch.zeros(1, 3, H, W),),
                    ncnnparam=str(out / "model.ncnn.param"), ncnnbin=str(out / "model.ncnn.bin"),
                    pnnxparam=f"{tmp}/p.param", pnnxbin=f"{tmp}/p.bin", pnnxpy=f"{tmp}/p.py",
                    pnnxonnx=f"{tmp}/p.onnx", ncnnpy=f"{tmp}/n.py")
    yaml = "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    (out / "metadata.yaml").write_text(f"description: свой детектор с нуля ({Path(a.weights).name})\nimgsz:\n- {H}\n- {W}\n{yaml}")
    print("готово:", out, f"вход {W}×{H}")


if __name__ == "__main__":
    main()
