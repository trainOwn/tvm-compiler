"""Lesson 1: PyTorch model -> TVM's high-level IR (Relax)."""
import os
os.environ["TORCH_HOME"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

import torch, torchvision
import tvm
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program

def load():
    """Return (torch model, TVM IRModule, example input)."""
    model = torchvision.models.resnet18(weights="DEFAULT").eval()
    x = torch.randn(1, 3, 224, 224)          # NCHW: batch, channel, height, width
    exported = torch.export.export(model, (x,))
    mod = from_exported_program(exported, keep_params_as_input=False)  # weights become IR constants
    return model, mod, x

def count_ops(mod):
    """Count operator calls in main()."""
    from collections import Counter
    c = Counter()
    def visit(e):
        if isinstance(e, relax.Call) and isinstance(e.op, tvm.ir.Op):
            c[e.op.name] += 1
    relax.analysis.post_order_visit(mod["main"].body, visit)
    return c

if __name__ == "__main__":
    _, mod, _ = load()
    text = mod.script(show_meta=False)
    open("ir_01_imported.txt", "w").write(text)
    print("\n".join(l[:170] for l in text.splitlines()[:30]))
    print("\nOp counts:")
    for name, n in count_ops(mod).most_common():
        print(f"  {n:3d}  {name}")
