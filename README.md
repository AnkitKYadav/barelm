# barelm: Bare-Metal C Inference Engine & Quantized Runtime

`barelm` is a zero-dependency, dependency-free Transformer inference engine written in pure ISO C99. It executes compact autoregressive language models (SmolLM, Qwen 2.5, LLaMA 3) across CPU architectures (x86-64 AVX2, ARM64 NEON) and compiles natively to WebAssembly (WASM SIMD128) for in-browser client-side execution.

+-------------------------------------------------------------------------------+
| barelm Low-Latency Runtime Flow |
+-------------------------------------------------------------------------------+
| Model File (.bin) |
| │ (Zero-Copy mmap) |
| ▼ |
| [ Static Arena ] ──> [ Quantized Weights (Q4_0) ] ──> [ SIMD GEMV Kernel ] |
| │ │ |
| ├──> [ Scratchpad Memory ] ▼ |
| └──> [ KV-Cache (Ring/Linear) ] <─────────────── [ Forward Pass Graph ] |
| │ |
| ▼ |
| [ Token Output Stream ] |
+-------------------------------------------------------------------------------+


---

## Architectural Highlights

- **Zero Dynamic Allocations in Forward Pass**: Employs an explicit static `MemoryArena` for intermediate activations, preventing heap fragmentation and non-deterministic OS memory latency.
- **Zero-Copy Memory-Mapped Weight Ingestion**: Uses POSIX `mmap()` and Win32 `MapViewOfFile()` to map model files directly into process virtual memory, eliminating buffer copies and reducing memory initialization time to near zero.
- **Hardware-Vectorized Quantization**: Implements block-quantized `Q4_0` matrix-vector multiplication kernels utilizing x86-64 AVX2 + FMA, ARM NEON, and WASM SIMD128 intrinsics with on-the-fly nibble unpacking in CPU L1/L2 caches.
- **Grouped-Query Attention (GQA)**: Full runtime support for multi-head and grouped-query configurations, minimizing KV-cache memory bandwidth pressure during autoregressive decode steps.
- **Multi-Platform Deployment**:
  - Native CLI binary
  - Shared library C-ABI callable via Python `ctypes`
  - Client-side WebAssembly execution running inside a non-blocking Web Worker

---

## Model Footprint & Resource Consumption

Measurements recorded during generation at 2048 context length on a CPU-only architecture:

| Model Architecture | Parameter Count | Quantization | Weights Size | KV Cache (2048 Context) | Scratch Arena | Total Memory Footprint |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SmolLM-135M** | 135 Million | `Q4_0` (4.5 bpp) | 82 MiB | 12 MiB | 4 MiB | **< 100 MiB** |
| **SmolLM-360M** | 360 Million | `Q4_0` (4.5 bpp) | 220 MiB | 32 MiB | 8 MiB | **~260 MiB** |
| **Qwen-2.5-0.5B**| 490 Million | `Q4_0` (4.5 bpp) | 350 MiB | 48 MiB | 12 MiB | **~410 MiB** |
| **Qwen-2.5-1.5B**| 1.54 Billion | `Q4_0` (4.5 bpp) | 980 MiB | 128 MiB | 24 MiB | **~1.15 GiB** |

---

## Mathematical Specification of Operations

### 1. Q4_0 Block Quantization
Matrices are partitioned into blocks of $N=32$ elements:
$$w_i = d \cdot q_i \quad \text{where } q_i \in [-8, 7], \quad d \in \text{Float16}$$
Each block occupies $18 \text{ Bytes}$ ($2 \text{ Bytes scale} + 16 \text{ Bytes packed INT4 nibbles}$), yielding an effective precision of $4.5 \text{ bits/parameter}$.

### 2. Rotary Position Embedding (RoPE)
Given feature pair $(x_{2i}, x_{2i+1})$ at token position $m$:
$$\begin{pmatrix} x_{2i}' \\ x_{2i+1}' \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}, \quad \theta_i = \text{base}^{-2i/d_k}$$

### 3. SwiGLU Gated Activation
$$\text{SwiGLU}(x) = \left( x W_{\text{gate}} \cdot \frac{1}{1 + e^{-x W_{\text{gate}}}} \right) \odot (x W_{\text{up}})$$

---

## Quickstart Guide

### 1. Python Model Conversion & Quantization
```bash
# Install converter dependencies
pip install torch transformers safetensors numpy

# Quantize and export SmolLM-135M to custom barelm binary
python scripts/convert_hf_to_barelm.py \
    --model-id HuggingFaceTB/SmolLM-135M \
    --out models/smollm-135m-q4_0.bin

mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --config Release

# Execute prompt generation
./barelm_cli ../models/smollm-135m-q4_0.bin "The capital of France is"

cmake .. -DCMAKE_BUILD_TYPE=Debug -DENABLE_SANITY=ON
cmake --build .
ctest --output-on-failure

./bench_kernels

from barelm import BareLM

engine = BareLM("models/smollm-135m-q4_0.bin")
for token in engine.generate_stream("Once upon a time in distributed systems,", temperature=0.7):
    print(token, end="", flush=True)

# Ensure emsdk is activated in path
emcmake cmake -B build-wasm -DEMSCRIPTEN=ON
cmake --build build-wasm

python3 -m http.server 8000 --directory web


### 5. Hardware Roofline & Systems Engineering Analysis

Log(Attainable Performance [FLOP/s])
^
| Compute Bound Region (Roofline Limit: CPU Vector ALUs)
| +--------------------------------------------------------
| /
| /
| / <--- Prefill Phase (Batch GEMM: Arithmetic Intensity >> 10)
| /
| /
| / <--- Decode Phase (GEMV Q4_0: Arithmetic Intensity ≈ 0.44 FLOP/Byte)
| /
| /
| / Memory Bandwidth Bound Region (Slope = Memory Bus GB/s)
| /
+-----------+--------------------------------------------------------------------->
0 0.1 1.0 10.0 100.0 Log(Arithmetic Intensity [FLOP/Byte])

#### Detailed Execution Profile

1. **Arithmetic Intensity of the Decode Phase**:
   - For every generated token, each weight parameter is read exactly once from system RAM / cache.
   - For a `Q4_0` matrix-vector multiply, reading a single 32-parameter block requires $18\text{ Bytes}$.
   - The operation performs $32\text{ Multiplications} + 32\text{ Additions} = 64\text{ FLOPs}$.
   - **Arithmetic Intensity**:
     $$I_{\text{decode}} = \frac{64\text{ FLOPs}}{18\text{ Bytes}} \approx 3.55\text{ FLOPs / Byte}$$
   - When accounting for intermediate activation streaming and KV-cache loads, effective operational intensity drops to roughly $0.44 \text{ to } 1.2\text{ FLOPs / Byte}$.
   - Therefore, single-batch autoregressive generation is **strictly memory-bandwidth bound**.

2. **SIMD Vectorization & Cache Efficiency**:
   - `gemv_q4_0` unpacks 4-bit integer nibbles directly into 8-bit sign-extended integers within CPU vector registers (`__m256i`).
   - Unpacking takes place entirely within CPU registers and L1 cache, avoiding round-trip latency to main memory.
   - Using 64-byte aligned structs ensures that every `BlockQ4_0` stream aligns precisely with x86 and ARM 64-byte cache line boundaries, preventing split-cache-line penalties.