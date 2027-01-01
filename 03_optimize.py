"""Lesson 3: optimize the IR pass by pass, compile, and check against PyTorch."""
import importlib, time
import numpy as np
import torch, tvm
from tvm import relax, ir

L1 = importlib.import_module("01_import")
L2 = importlib.import_module("02_layout")
T = relax.transform

PASSES = [
    ("decompose BatchNorm",  T.DecomposeOpsForInference()),
    ("canonicalize",         T.CanonicalizeBindings()),
    ("NCHW -> NHWC",         T.ConvertLayout(L2.DESIRED)),
    ("fold constants",       T.FoldConstant()),
    ("remove common subexpr",T.EliminateCommonSubexpr()),
    ("dead code removal",    T.DeadCodeElimination()),
    ("lower ops to TensorIR", T.LegalizeOps()),
    ("tag op patterns",      T.AnnotateTIROpPattern()),
    ("fuse ops",             T.FuseOps()),
    ("lower fused to TIR",   T.FuseTIR()),
]

def run(mod, x, cpu):
    target = tvm.target.Target({"kind": "llvm", "mcpu": cpu} if cpu else {"kind": "llvm"})
    exe = tvm.compile(mod, target=target)
    vm = relax.VirtualMachine(exe, tvm.cpu())
    inp = tvm.runtime.tensor(x.numpy())
    vm["main"](inp)                                   # warm up
    times = []
    for _ in range(7):                                # best-of-7: least disturbed by other programs
        t = time.perf_counter()
        out = vm["main"](inp)
        times.append((time.perf_counter() - t) * 1000)
    return out[0].numpy(), min(times)

if __name__ == "__main__":
    model, mod, x = L1.load()
    opt = mod
    with tvm.transform.PassContext(opt_level=3):
        for name, p in PASSES:
            opt = p(opt)
            ops = L1.count_ops(opt)
            print(f"{name:24s} main() op calls = {sum(ops.values()):3d}   {dict(ops.most_common(4))}")
        open("ir_03_optimized.txt", "w").write(opt.script(show_meta=False))
        with torch.no_grad():
            expected = model(x).numpy()
        with torch.no_grad():
            model(x)
            t = time.perf_counter(); model(x)
            print(f"PyTorch baseline: {(time.perf_counter() - t) * 1000:.1f} ms")
        host = tvm.target.codegen.llvm_get_system_cpu()
        # host = tvm.target.Target("cuda")
        print("-->", host)
        for name, m in [("imported (NCHW)", mod), ("optimized (NHWC)", opt)]:
            for cpu in (None, host):
                out, ms = run(m, x, cpu)
                err = np.abs(out - expected).max()
                print(f"{name:18s} cpu={cpu or 'generic':10s} {ms:8.1f} ms   max diff vs PyTorch = {err:.2e}")
                assert err < 1e-3, "TVM output does not match PyTorch"
