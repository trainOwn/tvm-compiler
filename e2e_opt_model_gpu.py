"""ResNet-18, end to end on an NVIDIA GPU: PyTorch -> TVM -> optimize -> compile -> save -> compare.

Follows https://tvm.apache.org/docs/how_to/tutorials/e2e_opt_model.html, adapted to TVM 0.27 on Windows.
"""
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TORCH_HOME", os.path.join(HERE, "models"))
BUILD = os.path.join(HERE, "build")                 # everything needed for inference goes here

import numpy as np
import torch
from torch.export import export
from torchvision.models.resnet import ResNet18_Weights, resnet18

import tvm
import tvm_ffi
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program
from tvm.s_tir import dlight as dl


def gpu_target():
    major, minor = torch.cuda.get_device_capability()
    return tvm.target.Target({"kind": "cuda", "arch": f"sm_{major}{minor}"})


def convert(torch_model, example):
    """Step 2: PyTorch graph -> TVM Relax IR, with the weights kept outside the code."""
    with torch.no_grad():
        mod = from_exported_program(export(torch_model, (example,)), keep_params_as_input=True)
    return relax.frontend.detach_params(mod)


def optimize(mod, target):
    """Step 3: graph passes, then GPU schedules."""
    T = relax.transform
    for p in [
        T.DecomposeOpsForInference(),   # BatchNorm -> plain arithmetic
        T.CanonicalizeBindings(),       # tidy up redundant variables
        T.FoldConstant(),               # compute constant expressions now
        T.LegalizeOps(),                # each operator -> a TensorIR loop nest
        T.AnnotateTIROpPattern(),       # label what kind of loop each one is
        T.FuseOps(),                    # group operators that can share a kernel
        T.FuseTIR(),                    # merge each group into one kernel
    ]:
        mod = p(mod)
    with target:                        # map loops onto GPU threads
        mod = dl.ApplyDefaultSchedule(dl.gpu.Matmul(), dl.gpu.GeneralReduction(), dl.gpu.Fallback())(mod)
    return mod


def median_ms(run, runs=50):
    for _ in range(10):                 # warm up: first GPU calls are slow
        run()
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        run()
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def main():
    assert torch.cuda.is_available(), "this script needs an NVIDIA GPU"
    os.makedirs(os.path.join(BUILD, "obj"), exist_ok=True)
    torch.manual_seed(0)
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 1. Load the pretrained model
    torch_model = resnet18(weights=ResNet18_Weights.DEFAULT).eval()
    x = torch.randn(1, 3, 224, 224)

    # 2 + 3. Convert and optimize
    mod, params = convert(torch_model, x)
    target = gpu_target()
    mod = optimize(mod, target)

    # 4. Compile
    t = time.perf_counter()
    executable = tvm.compile(mod, target=target)
    print(f"compiled in {time.perf_counter() - t:.1f} s")

    # 5. Save: kernels + VM program in a library, weights next to it
    # On Windows this links with clang, which needs to be told where TVM's FFI library is.
    ffi_lib = os.path.join(os.path.dirname(tvm_ffi.__file__), "lib", "tvm_ffi.lib")
    executable.export_library(os.path.join(BUILD, "resnet18.dll"), workspace_dir=os.path.join(BUILD, "obj"),
                              options=[ffi_lib] if os.name == "nt" else [])
    np.savez(os.path.join(BUILD, "params.npz"), *[p.numpy() for p in params["main"]])
    with open(os.path.join(BUILD, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(ResNet18_Weights.DEFAULT.meta["categories"], f)
    print(f"saved to {BUILD}")

    # 6. Run, and compare with PyTorch on the same GPU and input
    dev = tvm.cuda(0)
    vm = relax.VirtualMachine(executable, dev)
    tvm_x = tvm.runtime.tensor(x.numpy(), dev)
    tvm_params = [tvm.runtime.tensor(p.numpy(), dev) for p in params["main"]]
    tvm_run = lambda: vm["main"](tvm_x, *tvm_params)[0].numpy()     # .numpy() waits for the GPU

    with torch.inference_mode():
        reference = torch_model(x).numpy()                          # CPU result: the ground truth
    torch_model.cuda()
    cuda_x = x.cuda()

    @torch.inference_mode()
    def torch_run():
        return torch_model(cuda_x).cpu().numpy()                    # .cpu() waits for the GPU

    expected, got = torch_run(), tvm_run()
    torch_ms, tvm_ms = median_ms(torch_run), median_ms(tvm_run)

    print(f"\n{'':10s}{'latency (median of 50)':>24s}{'top-1 class':>14s}")
    print(f"{'PyTorch':10s}{torch_ms:21.2f} ms{expected.argmax():14d}")
    print(f"{'TVM':10s}{tvm_ms:21.2f} ms{got.argmax():14d}")
    # Both GPU results are checked against the CPU result.
    torch_diff, tvm_diff = (float(np.abs(o - reference).max()) for o in (expected, got))
    print(f"difference from PyTorch CPU:  PyTorch GPU {torch_diff:.1e},  TVM GPU {tvm_diff:.1e}")
    assert tvm_diff < 1e-3 and got.argmax() == reference.argmax(), "TVM output is wrong"

if __name__ == "__main__":
    main()
