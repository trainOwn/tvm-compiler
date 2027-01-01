"""Lesson 4: optimize one ResNet-18 convolution by hand with TensorIR schedule primitives."""
import os
import time
import numpy as np
import psutil
import tvm
from tvm import te
from tvm.s_tir.schedule import Schedule

H = W = 56          # the shape of ResNet-18 layer1: 56x56x64 -> 56x56x64, 3x3 kernel
CI = CO = 64
VEC = int(os.environ.get("VEC", 32))   # vector width in floats; try VEC=8, 16, 64

def make_conv():
    """The math only: no loop order decisions. Input is already padded."""
    x = te.placeholder((H + 2, W + 2, CI), name="x")          # NHWC (batch of 1 dropped)
    k = te.placeholder((3, 3, CI, CO), name="k")              # HWIO: output channels contiguous
    kh, kw = te.reduce_axis((0, 3), name="kh"), te.reduce_axis((0, 3), name="kw")
    ci = te.reduce_axis((0, CI), name="ci")
    y = te.compute((H, W, CO),
                   lambda h, w, co: te.sum(x[h + kh, w + kw, ci] * k[kh, kw, ci, co], axis=[kh, kw, ci]),
                   name="y")
    return te.create_prim_func([x, k, y]).with_attr("global_symbol", "conv")

def schedule(level):
    """level 0 = naive; each higher level adds one more primitive on top of the previous ones."""
    sch = Schedule(tvm.IRModule({"main": make_conv()}))
    y = sch.get_sblock("y")
    h, w, co, kh, kw, ci = sch.get_loops(y)
    if level >= 1:                      # REORDER: make co the innermost loop
        sch.reorder(h, w, kh, kw, ci, co)
    if level >= 2:                      # SPLIT + VECTORIZE: VEC floats at a time (one AVX2 register = 8)
        co_outer, co_inner = sch.split(co, factors=[None, VEC])
        sch.vectorize(co_inner)
    if level >= 3:                      # PARALLEL: rows of the image on different cores
        sch.parallel(h)
    return sch.mod

NAMES = ["0 naive", "1 + reorder", "2 + split/vectorize", "3 + parallel"]

def reference(x, k):
    """Same convolution in numpy, to prove every schedule still computes the right thing."""
    win = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(0, 1))   # h, w, ci, kh, kw
    return np.einsum("hwcij,ijco->hwo", win, k, optimize=True)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.standard_normal((H + 2, W + 2, CI)).astype("float32")
    k = rng.standard_normal((3, 3, CI, CO)).astype("float32") / 24
    expected = reference(x, k)
    target = tvm.target.Target({"kind": "llvm", "mcpu": tvm.target.codegen.llvm_get_system_cpu()})
    tx, tk = tvm.runtime.tensor(x), tvm.runtime.tensor(k)
    ty = tvm.runtime.tensor(np.zeros((H, W, CO), "float32"))

    kernels = []
    for level in range(4):
        mod = schedule(level)
        open(f"ir_04_level{level}.txt", "w").write(mod.script(show_meta=False))
        kernels.append(tvm.compile(mod, target=target))

    proc = psutil.Process()
    all_cores = proc.cpu_affinity()
    times = [[] for _ in kernels]
    for _ in range(5):                                  # take turns, so slowdowns hit all equally
        for level, f in enumerate(kernels):
            # single-threaded versions stay on logical CPU 0 (a performance core)
            proc.cpu_affinity(all_cores if level == 3 else [0])
            f(tx, tk, ty)                               # warm up
            t = time.perf_counter()
            f(tx, tk, ty)
            times[level].append((time.perf_counter() - t) * 1000)
            assert np.allclose(ty.numpy(), expected, atol=1e-3), f"level {level} is wrong"

    base = min(times[0])
    for name, ts in zip(NAMES, times):
        print(f"{name:22s} best {min(ts):8.2f} ms   worst {max(ts):8.2f} ms   speedup {base / min(ts):5.1f}x")
