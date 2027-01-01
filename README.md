<h1 align="center">Deep Learning Compilers, Hands On</h1>
<h3 align="center">Taking ResNet-18 from PyTorch to optimized CPU and GPU code with Apache TVM</h3>

<p align="center">
<b>Apache TVM 0.27</b> · <b>PyTorch</b> · <b>CUDA</b> · <b>Relax IR</b> · <b>TensorIR</b> · <b>Python</b>
</p>

<p>A neural network in PyTorch is a <i>description</i> of some math. How fast it runs depends on how that math is turned into machine instructions. This project opens up that step: import a model, inspect the compiler's representation of it, rewrite it, schedule the loops, generate GPU kernels, save them, and run them.</p>

<h2>Highlights</h2>

<table>
<tr><th>What</th><th>Measured result</th></tr>
<tr><td>One ResNet-18 convolution on CPU: naive loops → autotuned schedule</td><td><b>95 ms → 0.82 ms (about 115x)</b></td></tr>
<tr><td>Same convolution, only reordering loops</td><td><b>95 ms → 3.1 ms (31x)</b></td></tr>
<tr><td>Full ResNet-18 on CPU: untuned TVM → tuned TVM (PyTorch: about 45 ms)</td><td><b>3.8 s → about 90 ms (over 40x)</b></td></tr>
<tr><td>Full ResNet-18 on GPU: TVM vs PyTorch</td><td><b>On par, about 4–5 ms each</b></td></tr>
<tr><td>GPU output vs the PyTorch CPU reference (largest difference)</td><td>TVM 4.3e-06, PyTorch GPU 3.1e-03</td></tr>
<tr><td>Deployment</td><td>A 0.6 MB kernel library plus weights; inference does not require PyTorch</td></tr>
</table>

<p><sub>Hardware: Intel Alder Lake laptop CPU and NVIDIA GeForce RTX 3050 Laptop GPU (4 GB), Windows 11. Laptop timings move from run to run.</sub></p>

<h2>What I did</h2>

<ul>
<li>Imported a pretrained PyTorch model into TVM's graph-level IR.</li>
<li>Converted the memory layout from NCHW to NHWC and measured what it costs in extra operations.</li>
<li>Applied compiler passes: BatchNorm decomposition, constant folding and operator fusion.</li>
<li>Wrote loop schedules by hand (reorder, split, vectorize, parallel) and verified every version against NumPy.</li>
<li>Built a random-search autotuner when TVM's built-in one crashed on this platform.</li>
<li>Tuned all 20 kernels of the full network on CPU, each with its own vector width and threading.</li>
<li>Compiled the full network for an NVIDIA GPU, saved it, reloaded it and classified images.</li>
<li>Debugged version and platform problems between the official tutorial and the installed release.</li>
</ul>

<h2>The pipeline</h2>

```mermaid
flowchart TD
    A[PyTorch ResNet-18] -->|torch.export| B[Relax IR: graph of operators]
    B -->|layout, folding, fusion| C[Optimized graph]
    C -->|LegalizeOps| D[TensorIR: explicit loops]
    D -->|schedules| E[Tuned loops]
    E -->|codegen| F[CPU code via LLVM or CUDA kernels]
    F -->|export_library| G[Saved library plus weights]
    G --> H[Inference]
```

<h2>Step by step</h2>

<h3>1. Import the model &nbsp;<code>01_import.py</code></h3>
<p><code>torch.export</code> captures the graph and TVM converts it to <b>Relax IR</b>, where every tensor has a known shape and type. ResNet-18 arrives as 20 convolutions, 20 batch norms, 17 ReLUs and a few other operators.</p>

<h3>2. Change the data layout &nbsp;<code>02_layout.py</code></h3>
<p><b>NCHW</b> stores one channel's pixels next to each other. <b>NHWC</b> stores one pixel's channels next to each other, which can suit CPU vector instructions. The <code>ConvertLayout</code> pass transposes the input and weights and rewrites each operator. It added 24 transposes, and the weight transposes can be folded away at compile time.</p>

<h3>3. Optimize the graph &nbsp;<code>03_optimize.py</code></h3>
<table>
<tr><th>Pass</th><th>What it does</th><th>Operator calls</th></tr>
<tr><td>Decompose BatchNorm</td><td>Rewrites it as subtract, divide, multiply, add</td><td>252</td></tr>
<tr><td>Layout conversion</td><td>Adds transposes</td><td>355</td></tr>
<tr><td>Constant folding</td><td>Computes weight-only expressions once</td><td>132</td></tr>
<tr><td>Operator fusion</td><td>Merges neighbouring operators into one kernel</td><td>25</td></tr>
</table>
<p>Lesson learned: <code>tvm.compile</code> does not fuse by default, and fusion does nothing unless the operators are first lowered to TensorIR.</p>

<h3>4. Schedule the loops by hand &nbsp;<code>04_schedule.py</code></h3>
<p>TVM separates <b>what</b> to compute from <b>how</b> to loop over it. For one 56×56×64 convolution:</p>
<table>
<tr><th>Schedule</th><th>Time</th></tr>
<tr><td>Naive loop order</td><td>95 ms</td></tr>
<tr><td>Output channels moved innermost (<code>reorder</code>)</td><td>3.1 ms</td></tr>
<tr><td>Plus <code>split</code> and <code>vectorize</code>, 32 wide</td><td>2.85 ms</td></tr>
</table>
<p>Reordering did nearly all the work, because it made memory access contiguous and let LLVM vectorize. Forcing a vector width of 8 was actually slower (5.2 ms), so every change needs measuring.</p>

<h3>5. Autotune &nbsp;<code>05_autotune.py</code></h3>
<p>240 possible schedules (loop order × vector width × parallel). Sample 60, compile and time each, check correctness, then re-measure the best five. Result: <b>0.82 ms</b> in a few seconds of search.</p>

<h3>The GPU tutorial &nbsp;<code>e2e_opt_model_gpu.py</code></h3>
<p>Based on TVM's <a href="https://tvm.apache.org/docs/how_to/tutorials/e2e_opt_model.html">End-to-End Optimize Model</a> tutorial: load, convert, optimize, compile, save, then compare with PyTorch on the same GPU and input.</p>

<details>
<summary><b>Where the tutorial and TVM 0.27 on Windows disagreed (click to open)</b></summary>
<table>
<tr><th>Problem</th><th>What I did</th></tr>
<tr><td>Tutorial imports <code>tvm_tirx</code>, which 0.27 does not ship</td><td>Used the <code>tvm</code> namespace</td></tr>
<tr><td>MetaSchedule tuning crashes the process</td><td>Left it out of the GPU script</td></tr>
<tr><td><code>DefaultGPUSchedule</code> fails with "Duplicated block name"</td><td>Used the <code>dlight</code> rule-based scheduler</td></tr>
<tr><td>CUDA compile needs an extra package</td><td>Installed <code>cuda-bindings</code></td></tr>
<tr><td>Saving the model fails to link</td><td>Passed <code>tvm_ffi.lib</code> to the linker</td></tr>
</table>
</details>

<h3>6. Inference from the saved model &nbsp;<code>06_inference.py</code></h3>
<p>Loads the compiled library and weights onto the GPU, preprocesses an image and prints the top five classes. It does not need PyTorch: I checked by blocking the import. (TVM loads PyTorch if it happens to be installed.)</p>

```text
88.5%  Samoyed
 4.6%  Arctic fox
 4.4%  white wolf
 0.6%  Pomeranian
 0.5%  Great Pyrenees
```

<h3>7. Tune the whole network on CPU &nbsp;<code>07_tune_resnet.py</code></h3>
<p>One generic schedule is applied to every loop nest: move the reductions inward, vectorize the output channel and parallelize the rows. Each of the 20 kernels then tries 9 choices (unchanged, or 4 vector widths with and without threads) and keeps its fastest. Tuning takes about 90 seconds.</p>
<table>
<tr><th>Full ResNet-18, one image</th><th>Median latency (two runs)</th></tr>
<tr><td>PyTorch</td><td>44–47 ms</td></tr>
<tr><td>TVM, not scheduled</td><td>3.8–3.9 s</td></tr>
<tr><td>TVM, tuned</td><td><b>87–94 ms</b></td></tr>
</table>
<p>PyTorch is still about twice as fast. The tuned kernels add up to about 55 ms when timed one by one, so a good part of the remaining time is spent when they run together. I have not yet found where.</p>
<p>Lesson learned: my first version improved almost nothing, because it mistook reduction loops for ordinary ones and tried to vectorize them. Reading the generated loops showed the bug.</p>

<h2>Run it</h2>

<p>Tested with Python 3.12, <code>apache-tvm 0.27.0.post1</code>, CUDA 12.6, and on Windows, LLVM <code>clang</code> with a MinGW-w64 linker for saving the model.</p>

```bash
pip install apache-tvm==0.27.0.post1 "cuda-bindings>=12.6,<13" numpy pillow psutil
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

python 01_import.py          # lessons 1 to 5 and 7 run on the CPU
python 02_layout.py
python 03_optimize.py
python 04_schedule.py
python 05_autotune.py
python 07_tune_resnet.py    # tunes the full network, a few minutes

python e2e_opt_model_gpu.py  # GPU: build, save, benchmark
python 06_inference.py       # GPU: load and classify (or pass your own image)
```

<h2>Limits and next steps</h2>
<ul>
<li>The tuned network on <b>CPU</b> is still about 2x slower than PyTorch. Tiling and packed weight layouts are the next things to try.</li>
<li>On GPU, the schedules are rule-based, not autotuned.</li>
<li>Benchmarks are for one model, one input size and one laptop.</li>
</ul>
