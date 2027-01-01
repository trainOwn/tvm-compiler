"""Lesson 7: tune every kernel of ResNet-18 on the CPU, then compare the whole model with PyTorch.

Lesson 4 scheduled one convolution by hand. Here one generic schedule is applied to every
loop nest, and each of the model's kernels picks its own vector width and threading.
"""
import importlib
import itertools
import time
import numpy as np
import torch
import tvm
from tvm import relax, tirx
from tvm.s_tir.schedule import Schedule
from tvm.s_tir.schedule.schedule import ScheduleError

L1 = importlib.import_module("01_import")
T = relax.transform

WIDTHS = [8, 16, 32, 64]
DATA_PARALLEL = 0          # IterVar.iter_type of an ordinary loop; anything else is a reduction here
CHOICES = [None] + list(itertools.product(WIDTHS, [False, True]))   # None = leave the loops alone


def lower(mod):
    """Graph passes from lesson 3. HWIO puts output channels last in the weights (lesson 4)."""
    for p in [T.DecomposeOpsForInference(), T.CanonicalizeBindings(),
              T.ConvertLayout({"relax.nn.conv2d": ["NHWC", "HWIO"]}), T.FoldConstant(),
              T.LegalizeOps(), T.AnnotateTIROpPattern(), T.FuseOps(), T.FuseTIR()]:
        mod = p(mod)
    return mod


def schedule(func, choice):
    """Apply one choice (vector width, parallel) to every loop nest of one kernel."""
    width, parallel = choice
    sch = Schedule(func)
    for block in sch.get_child_blocks(sch.get_sblock("root")):
        loops = list(sch.get_loops(block))
        kinds = [v.iter_type for v in sch.get(block).iter_vars]
        if len(loops) != len(kinds):
            continue                                    # unusual loop shape: leave it alone
        spatial = [l for l, k in zip(loops, kinds) if k == DATA_PARALLEL]
        reduce_ = [l for l, k in zip(loops, kinds) if k != DATA_PARALLEL]
        if not spatial:
            continue
        *outer, channel = spatial
        inner = [channel]
        extent = int(sch.get(channel).extent)
        vector = extent % width == 0
        if vector:
            channel_outer, channel_inner = sch.split(channel, factors=[None, width])
            inner = [channel_outer, channel_inner]
        if reduce_:                                     # output channel innermost
            sch.reorder(*outer, *reduce_, *inner)
        if vector:
            sch.vectorize(inner[-1])
        if parallel:
            rows = [l for l in outer if int(sch.get(l).extent) > 1]
            if rows:
                sch.parallel(rows[0])
    return sch.mod["main"]


def replace_kernel(mod, name, func):
    """Copy of the module with one kernel swapped."""
    functions = {g: (func if g.name_hint == name else f) for g, f in mod.functions_items()}
    return tvm.IRModule(functions, attrs=mod.attrs, global_infos=mod.global_infos)


def time_kernel(func, target, rng):
    """Best-of-3 time of one kernel on random data."""
    f = tvm.compile(tvm.IRModule({"main": func.with_attr("global_symbol", "kernel")}), target=target)
    args = []
    for p in func.params:
        shape = [int(s) for s in p.ty.shape]
        args.append(tvm.runtime.tensor(rng.uniform(0.5, 1.5, shape).astype("float32")))
    f(*args)
    times = []
    for _ in range(3):
        t = time.perf_counter()
        f(*args)
        times.append((time.perf_counter() - t) * 1000)
    return min(times)


def tune(mod, target):
    rng = np.random.default_rng(0)
    names = [g.name_hint for g, f in mod.functions_items() if isinstance(f, tirx.PrimFunc)]
    print(f"tuning {len(names)} kernels, {len(CHOICES)} choices each")
    total_before = total_after = 0.0
    for name in names:
        results = []
        for choice in CHOICES:
            try:
                func = mod[name] if choice is None else schedule(mod[name], choice)
                results.append((time_kernel(func, target, rng), choice, func))
            except (ScheduleError, tvm.error.InternalError) as e:   # a refused schedule is skipped
                print(f"  skipped {choice} for {name[:40]}: {str(e).strip().splitlines()[-1][:80]}")
        before = results[0][0]
        best_ms, best, func = min(results, key=lambda r: r[0])
        mod = replace_kernel(mod, name, func)
        total_before += before
        total_after += best_ms
        label = "unchanged" if best is None else f"width={best[0]:2d} parallel={best[1]}"
        print(f"  {name[:44]:44s} {before:8.2f} -> {best_ms:6.2f} ms  {label}")
    print(f"sum of kernels: {total_before:.0f} ms -> {total_after:.0f} ms")
    return mod


def runner(mod, target, x):
    vm = relax.VirtualMachine(tvm.compile(mod, target=target), tvm.cpu())
    tx = tvm.runtime.tensor(x)
    return lambda: vm["main"](tx)[0].numpy()


if __name__ == "__main__":
    model, mod, x = L1.load()
    target = tvm.target.Target({"kind": "llvm", "mcpu": tvm.target.codegen.llvm_get_system_cpu()})
    untuned = lower(mod)
    start = time.perf_counter()
    tuned = tune(untuned, target)
    print(f"tuning took {time.perf_counter() - start:.0f} s")

    @torch.inference_mode()
    def pytorch():
        return model(x).numpy()

    runs = {"PyTorch": (pytorch, []),
            "TVM untuned": (runner(untuned, target, x.numpy()), []),
            "TVM tuned": (runner(tuned, target, x.numpy()), [])}
    expected = pytorch()
    for _ in range(5):                                  # take turns, so slowdowns hit all equally
        for name, (run, times) in runs.items():
            time.sleep(0.3)                             # let the previous library's threads go idle
            run()                                       # warm up
            for _ in range(3):
                t = time.perf_counter()
                out = run()
                times.append((time.perf_counter() - t) * 1000)
            assert np.abs(out - expected).max() < 1e-3, f"{name}: wrong output"

    print(f"\n{'':14s}{'median':>10s}{'best':>10s}")
    for name, (_, times) in runs.items():
        print(f"{name:14s}{np.median(times):7.1f} ms{min(times):7.1f} ms")
