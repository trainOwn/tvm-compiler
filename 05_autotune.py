"""Lesson 5: autotuning by hand. Try many schedules, time each, keep the fastest.

This is the idea inside MetaSchedule. MetaSchedule itself crashes on TVM 0.27.0.post1
on this Windows machine, so the search here is a plain random search.
"""
import importlib
import itertools
import os
import random
import time
import numpy as np
import tvm
from tvm.s_tir.schedule import Schedule

L4 = importlib.import_module("04_schedule")
TRIALS = int(os.environ.get("TRIALS", 60))

# The search space: every combination of these choices.
ORDERS = list(itertools.permutations(["kh", "kw", "ci", "co"]))   # loop order inside h, w
WIDTHS = [0, 8, 16, 32, 64]                                       # 0 = no explicit vectorize
PARALLEL = [False, True]
SPACE = list(itertools.product(ORDERS, WIDTHS, PARALLEL))

def apply(choice):
    order, width, parallel = choice
    sch = Schedule(tvm.IRModule({"main": L4.make_conv()}))
    h, w, co, kh, kw, ci = sch.get_loops(sch.get_sblock("y"))
    loops = {"co": co, "kh": kh, "kw": kw, "ci": ci}
    inner = []
    if width:
        loops["co"], co_inner = sch.split(co, factors=[None, width])
        inner = [co_inner]
    sch.reorder(h, w, *[loops[n] for n in order], *inner)
    if width:
        sch.vectorize(co_inner)
    if parallel:
        sch.parallel(h)
    return sch.mod

def describe(choice):
    order, width, parallel = choice
    return f"order={','.join(order):12s} width={width:2d} parallel={parallel!s:5s}"

def measure(f, args, expected, repeats):
    f(*args)                                                      # warm up
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        f(*args)
        times.append((time.perf_counter() - t) * 1000)
    assert np.allclose(args[2].numpy(), expected, atol=1e-3), "wrong result"
    return min(times)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.standard_normal((L4.H + 2, L4.W + 2, L4.CI)).astype("float32")
    k = rng.standard_normal((3, 3, L4.CI, L4.CO)).astype("float32") / 24
    expected = L4.reference(x, k)
    args = (tvm.runtime.tensor(x), tvm.runtime.tensor(k),
            tvm.runtime.tensor(np.zeros((L4.H, L4.W, L4.CO), "float32")))
    target = tvm.target.Target({"kind": "llvm", "mcpu": tvm.target.codegen.llvm_get_system_cpu()})

    print(f"search space: {len(SPACE)} schedules, trying {min(TRIALS, len(SPACE))}")
    results = []
    start = time.perf_counter()
    for i, choice in enumerate(random.Random(0).sample(SPACE, min(TRIALS, len(SPACE)))):
        f = tvm.compile(apply(choice), target=target)
        ms = measure(f, args, expected, repeats=3)
        if not results or ms < min(results)[0]:
            print(f"trial {i:3d}  new best {ms:7.2f} ms  {describe(choice)}")
        results.append((ms, i, choice, f))
    print(f"search took {time.perf_counter() - start:.0f} s")

    # A 3-repeat timing can be lucky, so re-measure the top five carefully.
    final = sorted((measure(f, args, expected, repeats=25), describe(c)) for _, _, c, f in sorted(results)[:5])
    print("\ntop 5, re-measured:")
    for ms, d in final:
        print(f"  {ms:7.2f} ms  {d}")
    print(f"slowest tried: {max(results)[0]:.2f} ms  {describe(max(results)[2])}")
