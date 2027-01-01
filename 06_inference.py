"""Lesson 6: load the saved TVM model and classify an image. No PyTorch needed at run time.

Run e2e_opt_model_gpu.py once first. Usage: python 06_inference.py [image.jpg]
"""
import json
import os
import sys
import urllib.request

import numpy as np
from PIL import Image

import tvm
from tvm import relax

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
SAMPLE_URL = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"


def preprocess(path):
    """Same steps the model was trained with: resize, center crop, normalize, NCHW."""
    img = Image.open(path).convert("RGB")
    scale = 256 / min(img.size)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
    left, top = (img.width - 224) // 2, (img.height - 224) // 2
    a = np.asarray(img.crop((left, top, left + 224, top + 224)), np.float32) / 255
    a = (a - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return a.transpose(2, 0, 1)[None].astype(np.float32)


def load():
    """Load the compiled library and weights onto the GPU."""
    dev = tvm.cuda(0)
    vm = relax.VirtualMachine(tvm.runtime.load_module(os.path.join(BUILD, "resnet18.dll")), dev)
    with np.load(os.path.join(BUILD, "params.npz")) as f:
        params = [tvm.runtime.tensor(f[f"arr_{i}"], dev) for i in range(len(f.files))]
    return vm, params, dev


def main():
    if not os.path.exists(os.path.join(BUILD, "resnet18.dll")):
        sys.exit("No saved model. Run: python e2e_opt_model_gpu.py")
    if len(sys.argv) > 1:
        image = sys.argv[1]
    else:
        image = os.path.join(BUILD, "sample.jpg")
        if not os.path.exists(image):
            urllib.request.urlretrieve(SAMPLE_URL, image)
    with open(os.path.join(BUILD, "labels.json"), encoding="utf-8") as f:
        labels = json.load(f)

    vm, params, dev = load()
    logits = vm["main"](tvm.runtime.tensor(preprocess(image), dev), *params)[0].numpy()[0]
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()

    print(f"image: {image}")
    for i in probs.argsort()[::-1][:5]:
        print(f"  {probs[i]:6.1%}  {labels[i]}")


if __name__ == "__main__":
    main()
