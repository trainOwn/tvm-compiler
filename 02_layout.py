"""Lesson 2: NCHW -> NHWC layout conversion."""
import importlib
from tvm import relax, ir

L1 = importlib.import_module("01_import")

DESIRED = {"relax.nn.conv2d": ["NHWC", "OHWI"]}    # [data layout, weight layout]

def to_nhwc(mod):
    return ir.transform.Sequential([
        relax.transform.ConvertLayout(DESIRED),
    ])(mod)

def main_lines(mod, n=14):
    text = mod.script(show_meta=False)
    return text, "\n".join(l.strip()[:200] for l in text.splitlines() if "R." in l and " = " in l)

if __name__ == "__main__":
    _, mod, _ = L1.load()
    new = to_nhwc(mod)
    text, body = main_lines(new)
    open("ir_02_nhwc.txt", "w").write(text)
    print("\n".join(body.splitlines()[:14]))
    print("\nOp counts before:", dict(L1.count_ops(mod)))
    print("Op counts after: ", dict(L1.count_ops(new)))
