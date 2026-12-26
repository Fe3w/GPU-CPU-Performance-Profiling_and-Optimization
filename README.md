# CPU vs GPU kernel optimization, measured and explained

[![ci](https://github.com/Fe3w/GPU-CPU-Performance-Profiling_and-Optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/Fe3w/GPU-CPU-Performance-Profiling_and-Optimization/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13.4-76B900?logo=nvidia&logoColor=white)
![OpenMP](https://img.shields.io/badge/OpenMP-AVX2%20%2F%20FMA-5A5A5A)

Four kernels (vector add, dot product, matrix multiply, transformer attention), each written from a plain baseline up to AVX2/FMA on the CPU and Tensor Cores on the GPU. Every version is checked against a reference result, and a profiler shows what limits it. Measured on one laptop: Intel i7-13650HX and NVIDIA RTX 4060 (55 W).

| Result | Data in this repo |
|---|---|
| GPU attention **50.1× faster** than my naive GPU kernel (2,048 tokens, 8 heads); **49.5×** with the GPU clock locked at 1500 MHz | [final_results.csv](docs/results/final_results.csv), [locked-clock sweep](Comparison%20final/runs/w04_development/20261106-115441_gpu_locked_clock_1500MHz/gpu_nsweep/) |
| The fused attention kernel moves **24× fewer DRAM bytes** (28.8× in the raw counters; 24× after adding output writes the profiler misses), but at the 55 W limit fusion by itself made it only **1.15×** faster; register tiling gave the other 2.74× | [DRAM bytes](Comparison%20final/runs/profiling/20261106-103802_E3_dram_bytes/), [fusion-only run](Comparison%20final/runs/w04_development/20261106-103416_gpu_fusion_only/) |
| Fused FP32 attention against an unfused cuBLAS pipeline: **1.11× faster** at the 55 W limit, **1.29× slower** at a locked 1500 MHz | same two files as the first row |
| GPU vector add at **88%** and dot product at **84%** of the 256 GB/s nominal memory bandwidth | [RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md) |
| Best GPU version against best CPU version: **3.1×** (dot product) to **54.5×** (matrix multiply) | [RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md) |

**Try it without a GPU** (Linux, `g++`, a CPU with AVX2/FMA):

```bash
git clone https://github.com/Fe3w/GPU-CPU-Performance-Profiling_and-Optimization.git
cd GPU-CPU-Performance-Profiling_and-Optimization
make cpu && bash tests/test_cpu.sh
```

With an NVIDIA GPU (CUDA 12+, `sm_89`): `make legacy w04 && bash tests/test_w04_correctness.sh`. The [guide](docs/GUIDE.md) covers full runs and the live demo.

https://github.com/user-attachments/assets/5769e247-a5a5-4025-8220-d673e66bb0be

<sub>**CPU vs GPU race**, every version on one clock; bar length is speed, to scale. The best GPU version against the simple CPU version is 45× for vector add, 50× for dot product, 6,200× for matrix multiply and 1,850× for attention. The simple CPU version is **one thread, compiled with `-O0`** (attention: `-O2`), so these ratios show the whole ladder, not CPU against GPU. For that, use best against best: 4.3×, 3.1×, 54.5× and 20.1×.</sub>

---

## The four workloads

Each workload is written in stages, from the simplest correct code to code that uses special hardware, on **both** a CPU and a GPU. The GPU versions of W01 and W02 stop at S2, because Tensor Cores only do matrix products.

| Workload | What it computes | **Where you meet it** | What limits it |
|---|---|---|---|
| **W01 · Vector Add** | `C = A + B` on 33.5 M numbers | element-wise maths: image blending, the residual add in neural networks | **memory bandwidth** |
| **W02 · Dot Product** | `s = Σ aᵢbᵢ` on 33.5 M numbers | similarity scores in **search and recommendation** systems | **how partial sums are combined** |
| **W03 · Matrix Multiply** | `C = A × B`, 1024 × 1024 | **most of the compute in every neural network**, scientific simulation | **arithmetic and data reuse** |
| **W04 · Attention** | `softmax(QKᵀ/√d)·V`, 2,048 tokens, 8 heads | the core operation of **large language models (Transformers)** | **on-chip load/store in the matrix products**; memory traffic for the softmax |

**The stages:**

| Stage | Idea | CPU | GPU |
|---|---|---|---|
| **S1 · Baseline** | simplest correct code | one thread, plain loops; built with `-O0` (W01–W03) or `-O2` (W04) | one thread per output |
| **S2 · Software** | better algorithm, parallelism | `-O3`, OpenMP threads, cache blocking, fusion | coalescing, shared-memory tiles, block reductions, **kernel fusion** |
| **S3 · Hardware** | special units | **AVX2 / FMA** vector instructions | **TF32 / FP16 Tensor Cores** |

## Watch the 72-second story

https://github.com/user-attachments/assets/09a2eef4-9177-4cbb-a606-08fad9ee938b

<sub>Every workload, animated from the measured data. If the player doesn't load: <a href="https://github.com/user-attachments/assets/09a2eef4-9177-4cbb-a606-08fad9ee938b">open the video</a>.</sub>

---

## Results at default power

Run `20261106-151143` (Nov 2026): one session at the laptop's default 55 W GPU limit, clocks not locked. All of its data is in [`Comparison final/runs/final/`](Comparison%20final/runs/final/20261106-151143/).

<p align="center">
  <img src="docs/figures/readme/comparison.png" alt="Every optimization stage, CPU vs GPU, for W01 to W04" width="100%">
</p>

| Workload | Device | Simple → best | **Speedup** | **Why** |
|---|---|---|:---:|---|
| **W01** Vector Add | GPU | 1.80 → 1.80 ms | **1.0×** | Already streams **224 GB/s** (88% of nominal): memory-bound |
| | CPU | 79.9 → 7.77 ms | **10.3×** vs `-O0` | `-O0` → `-O3` and 6 threads together; 6 threads saturate memory |
| **W02** Dot Product | GPU | 43.4 → 1.26 ms | **34.5×** | One shared counter serialized every thread; a **block reduction** fixes it |
| | CPU | 63.4 → 3.96 ms | **16.0×** vs `-O0` | `-O3` + threads 13.2×, then 8-wide FMA 1.21× |
| **W03** Matrix Multiply | GPU | 2.46 → 0.472 ms | **5.2×** | Shared-memory tiles 1.36×, then **Tensor Cores 3.8×** |
| | CPU | 2,932 → 25.7 ms | **114×** vs `-O0` | `-O3` + **cache blocking** + threads 32.9×, then 8-wide FMA 3.5× |
| **W04** Attention | GPU | 32.1 → 0.640 ms | **50.1×** | Better kernels 3.38× · **fusion + register tiling** 3.15× · **FP16 Tensor Cores** 4.70× |
| | CPU | 1,188 → 12.9 ms | **92.1×** vs `-O2` | Fusion + blocking + threads 31.5×, then AVX2 with a vectorized `exp` 2.93× |

> **About the CPU baselines.** The W01–W03 CPU baselines are one thread at `-O0`, so part of each CPU speedup is just turning the compiler on. This run has no optimized baseline to separate the two. [`scripts/run_cpu_baselines.sh`](scripts/run_cpu_baselines.sh) measures the same code at `-O0`, `-O2` and `-O3 -march=native` ([how to run it](docs/GUIDE.md#cpu-baselines-at--o2-and--o3--marchnative)).

**Best GPU vs best CPU:** **4.3×** (W01) · **3.1×** (W02) · **54.5×** (W03) · **20.1×** (W04).

- **Memory-bound work** (W01, W02): the GPU wins by about its bandwidth advantage, **3–4×**.
- **Compute-bound work** (W03, W04): the GPU wins by **20–55×**, once the code reuses data on chip and uses Tensor Cores.
- **Memory use:** at 8,192 tokens the unfused attention needs **2,112 MiB** of GPU memory and the fused FP32 kernel **64 MiB**, because fusion never stores the full score matrix.

<sub>2 warm-ups, 20 timed iterations, 5 repetitions; GPU stages are the median of 3 rounds. Full tables and method: [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md).</sub>

### Equal-clock check

At the power limit each kernel runs at its own clock. A second attention sweep, `20261106-115441`, locked the GPU's SM clock at 1500 MHz. Times at 2,048 tokens:

| Kernel | Default power, sweep `20261106-114338` | SM clock locked at 1500 MHz |
|---|---:|---:|
| S1 naive | 32.5 ms | 51.9 ms |
| S2a tiled, unfused | 9.50 ms | 12.9 ms |
| S2b fused FP32 | 3.02 ms | 4.79 ms |
| S3 fused FP16 Tensor Cores | 0.646 ms | 1.05 ms |
| cuBLAS reference, unfused FP32 | 3.42 ms | 3.73 ms |

Naive to best stays at about 50×, but the single steps shift: S1 to S2a grows from 3.4× to 4.0×, and S2a to S2b shrinks from 3.1× to 2.7×. The comparison with cuBLAS reverses: the reference is limited by memory, so the lower clock hardly slows it.

---

## Why it's fast: the Roofline

<p align="center">
  <img src="docs/figures/readme/roofline.png" alt="Roofline of the RTX 4060 Laptop GPU with every GPU kernel, and the share of its roof each one reaches" width="100%">
</p>

A Roofline shows the **two limits** every kernel faces. The **diagonal** is memory bandwidth and the **flat lines** are peak compute. A kernel can't go above the lower of the two at its **operational intensity**, the FLOPs it does per byte it moves. The compute ceilings here are nominal: vendor rates at the median measured clock.

- **Vector add sits near the bandwidth line**, so there is little left to gain from better code.
- **Fusion moves attention right**, from 15 to 363 FLOP/byte. It saved little time by itself, because the unfused matrix products were never on the memory roof. **Register tiling and Tensor Cores move it up.**
- **Room left:** the fused FP16 kernel reaches **41%** of its nominal peak, and the matrix multiply **28%**.

<details>
<summary><b>W04 deep dive: where the 50× comes from, and how it scales with sequence length</b></summary>
<br>

<p align="center"><img src="docs/figures/w04/e2_factored_speedup.png" width="90%" alt="W04 speedup factored into kernel quality, fusion and Tensor Cores"></p>

**50.1× = 3.38× (better kernels) × 3.15× (fusion + register tiling) × 4.70× (FP16 Tensor Cores).**

<p align="center"><img src="docs/figures/w04/e1_runtime_vs_n.png" width="90%" alt="W04 runtime vs sequence length"></p>
<p align="center"><img src="docs/figures/w04/e6_memory_vs_n.png" width="90%" alt="W04 peak GPU memory vs sequence length"></p>

- The fused FP32 kernel (3.01 ms) beats a **cuBLAS-based** unfused reference (3.35 ms) by **1.11×** at the 55 W limit only; see the equal-clock check above.
- Unfused memory grows with the **square** of the sequence length; fused memory grows **linearly** (144 MiB vs 16 MiB at 2,048 tokens).
- The FP16 Tensor Core kernel's largest error against double precision is **0.03%**.

Full development log: [`docs/results/W04_phase_results.md`](docs/results/W04_phase_results.md).

</details>

---

## From the paper (data not in this repo)

**2 research papers**

- [*Conditions for Profitable Kernel Fusion on Power-Constrained GPUs: An Equal-Clock Profiling Study*](https://drive.google.com/file/d/1XhWOYI6mYyLRbKIm25UFTFQibAgZOgr0/view?usp=sharing) (this project): **submitted to Computing and Informatics, December 2026**
- [*Architectural and Compiler Evolution of CPUs and GPUs for Deep Learning: A Review with GEMM and Fused-Attention Case Studies*](https://drive.google.com/file/d/1Iqg1ht8dw_D7Ud5cnDXnYjy3pSv4l__W/view?usp=sharing): **final draft, under internal review at the institute (SIT Pune)**

<sub>The linked files may be out of date: changes requested by the journal or faculty are added later.</sub>

> [!NOTE]
> The numbers and figures in this section come from a later campaign, described in the project paper, with CPU and GPU clocks locked. Its raw data, the extra kernels, the OpenBLAS and PyTorch benchmarks and the plotting scripts are **not in this repository yet**, so you can't check these numbers here. The CPU numbers differ from those above because the clocks and thread counts differ. The attention speedup barely does: 50.1× at default power, and 49.5× and 49.4× in two separate sessions at 1500 MHz.

- **Attention, 49.4×** over the naive GPU kernel: tiling 4.02× · fusion and register tiling 2.70× · FP16 Tensor Cores 4.56×.
- **Where fusion pays:** with FP16 Tensor Cores the fused kernel is **1.23–1.41×** faster than an unfused cuBLAS pipeline once the score matrix no longer fits in the 32 MiB L2 (N ≥ 2048). Below that, cuBLAS is up to 10.7% faster.
- **Fusion by itself, FP32:** 16.8× less DRAM traffic, but no faster at equal clock (0.94×). Under the 55 W limit it is 1.15× faster, because it then ran at a higher clock than the unfused kernels.
- **Against vendor libraries:** the fused FP16 kernel reaches 44% of the FP16 peak and PyTorch's FlashAttention backend 81%. On the CPU, OpenBLAS is 9.0× faster than my AVX2 matrix multiply.
- **CPU matrix multiply, 137× over `-O0`**, which is about **113× over the same loop at `-O2`** (45.9 against 0.407 GFLOP/s in the figure).

<details>
<summary><b>Paper figures</b></summary>
<br>

<p align="center">
  <img src="docs/figures/paper/paper-rooflines.png" alt="Rooflines with measured ceilings: (a) CPU, (b) GPU vector add, dot product and GEMM, (c) GPU attention at N = 2048" width="100%">
</p>
<p align="center"><sub><b>Rooflines with ceilings measured at the locked clocks.</b> (a) CPU, algorithmic bytes. (b) GPU W01–W03. (c) GPU attention at N = 2048 with measured, write-corrected DRAM bytes. Filled markers: our stages; open markers: vendor libraries.</sub></p>

<table>
  <tr>
    <td width="50%" valign="top" align="center"><img src="docs/figures/paper/paper-traffic-vs-time.png" width="100%" alt="FP32 attention: DRAM traffic and time per call for S2a, fusion only and S2b"><br><sub><b>Traffic is not time.</b> FP32 attention at N = 2048, SM locked at 1500 MHz. Fusion alone cuts traffic 16.8× and is no faster; register tiling and the tile shape give 2.88×.</sub></td>
    <td width="50%" valign="top" align="center"><img src="docs/figures/paper/paper-power-cap.png" width="100%" alt="SM clock of each attention kernel under the 55 W cap and fusion-only speed-up at locked clocks and under the cap"><br><sub><b>The power cap reverses the result.</b> (a) Median SM clock of each kernel at 55 W. (b) Fusion only over S2a: 0.92–0.95× at four locked clocks, 1.151× under the cap.</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center"><img src="docs/figures/paper/paper-cpu-gemm.png" width="100%" alt="CPU GEMM throughput at each stage against the FP32 peak of six P-cores"><br><sub><b>CPU GEMM at each stage</b> (M = 1024, six P-cores at 2.6 GHz). <code>-O0</code> → <code>-O2</code> 1.22×, blocking + threads 31.4×, auto-vectorization 3.35×, AVX2 intrinsics 1.07×; OpenBLAS is a further 9.0× faster.</sub></td>
    <td width="50%" valign="top" align="center"><img src="docs/figures/paper/paper-cycles-vs-clock.png" width="100%" alt="SM cycles per call against achieved SM clock"><br><sub><b>Why it flips.</b> Fusion only and S2b take constant cycles; S2a's grow with clock because of its clock-independent softmax. The fit a + bf reproduces the measured ratio within 0.6%.</sub></td>
  </tr>
</table>

<p align="center">
  <img src="docs/figures/paper/paper-optimization-stacks.png" alt="Share of the relevant ceiling at each optimization step for the dot product, FP32 GEMM and FP16 attention" width="100%">
</p>
<p align="center"><sub><b>Optimization stacks at equal clock.</b> Share of the relevant ceiling at each step: (a) dot product, 92% of DRAM bandwidth, level with cuBLAS; (b) FP32 GEMM, 36.5% of peak after register tiling; (c) FP16 attention, where asynchronous copies made it slower. Dashed: vendor reference.</sub></p>

</details>

---

## How the results were produced

<a href="docs/figures/readme/measurement_pipeline.svg"><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="docs/figures/readme/measurement_pipeline-tall-dark.svg"><source media="(max-width: 700px)" srcset="docs/figures/readme/measurement_pipeline-tall.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/measurement_pipeline-dark.svg"><img src="docs/figures/readme/measurement_pipeline.svg" width="100%" alt="Each kernel is built in stages, compared with a double-precision reference, timed in three rounds, stored with its run, profiled in separate runs, and explained with a Roofline. The limit found there decides the next change."></picture></a>

- **Correctness first:** a version counts only if it matches the double-precision reference within tolerance.
- **Benchmarks measure, profilers explain:** profiler timings are never used as speedups.
- **Same session only:** every compared number comes from one run on one machine.

## Skills demonstrated

| Area | What was done |
|---|---|
| **GPU programming** | CUDA kernels from scratch: coalescing, shared-memory tiling, warp shuffles, block reductions, **FlashAttention-style fusion**, **WMMA Tensor Cores** (TF32 and FP16) |
| **CPU optimization** | OpenMP threading, cache blocking, **AVX2/FMA intrinsics**, a vectorized `exp`, compiler-flag studies |
| **Performance analysis** | **Nsight Compute** (DRAM bytes, stalls, occupancy), **Nsight Systems**, **Intel VTune**, `perf`, SASS inspection, **Roofline modelling** |
| **Engineering rigour** | double-precision verification, paired repeated measurements, autotuning, scripted runs, CPU tests in CI, a live demo kit |

---

## Limits

- One laptop, one driver, one compiler. Other hardware gives other ratios.
- The kernels are for learning and measurement. They don't replace cuBLAS, OpenBLAS or PyTorch.
- CI builds and tests the CPU code only, because GitHub's runners have no GPU. The GPU tests run on my laptop.

<sub>Further reading: [results summary](docs/RESULTS_SUMMARY.md) · [complete brief](Comparison%20final/Complete%20Brief.md) · [W04 design plan](docs/W04_Attention_Plan.md) · References: Williams et al., *Roofline*, CACM 2009 · Dao et al., *FlashAttention*, NeurIPS 2022 · Boehm, *How to Optimize a CUDA Matmul Kernel*.</sub>
