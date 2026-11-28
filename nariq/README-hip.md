# HIP / ROCm (experimental)

NariQ coded linear layers (`GGML_OP_TRELLIS`) run on RDNA AMD GPUs with the weights kept compressed, for decode
and prefill, including banded output heads. On RDNA4, coded embedding lookups can read the pinned host table directly. Build from source.

The HIP path shares the orchestration of `ggml/src/ggml-cuda/trellis.cu`. Decode (batch 1) uses a scalar GEMV
(one thread per output row, integer dot products on the INT8 grid); prefill and batched runs on RDNA4 use a
gfx12 WMMA (matrix-core) kernel (`128x128` 2D wave-tiled for `batch >= 32, N >= 128`) that decodes each 16x16
weight tile into LDS and accumulates in fp32, paired with wave-shuffle fused blockwise Hadamard and MLP chain
kernels. The scalar path covers odd shapes and small batches. Expect decode below the CUDA numbers; prefill is ~10x the scalar tier.

## Build

Needs CMake 3.18+, a ROCm installation that provides `hipcc` (tested with ROCm 10.1), and a C++17 compiler:

```sh
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGGML_CUDA=OFF -DAMDGPU_TARGETS=gfx1201 -DLLAMA_BUILD_TESTS=ON
cmake --build build-hip --target llama-cli llama-server test-trellis -j "$(nproc)"
```

Set `-DAMDGPU_TARGETS` to your GPU (`rocminfo | grep gfx`); building only for the installed card keeps the compile
under a few minutes. Other devices and unsupported layouts fall back to the CPU.

```sh
./build-hip/bin/llama-cli -m /path/to/Qwen3.8-27B-NariQ-3.0bpw.gguf -ngl 99 -c 65536
```

Add `--mmproj /path/to/projector.gguf` for vision. Without `-c`, `llama-cli` fits the context to free device
memory and keeps 1 GiB in reserve; pass `-c N` to cap it. The default `32 GiB`-class card fits about 83K tokens of
full offload at 3.0bpw (KV is 64 KiB/token); **64K is the tested working point** and leaves room for the vision
projector.

## RDNA4 runtime options

DFlash2 uses HIP's shape-based few-row MMQ dispatch. Older launch scripts may still set `LLAMA_DFLASH_MMQ`. This build no longer reads it.

The 48-column attention tile covers the six query heads per KV head for head size 256. Q4_0 prefill reads K and V directly for the validated shapes. Q8_0 and F16 retain the general flash-attention paths.

| Variable | Effect |
| --- | --- |
| `GGML_TRELLIS_HIP_EMBED=0` | Decode coded embeddings on the CPU. |
| `GGML_TRELLIS_HIP_MM=0` | Disable the RDNA4 matrix-core Trellis prefill path. |
| `GGML_TRELLIS_HIP_I8=0` | Use the floating-point Trellis decode path. |
| `GGML_TRELLIS_HIP_C6=0` | Use the preceding few-token Trellis verification kernel. |
| `GGML_CUDA_FATTN_Q4_0_PREFILL_OFF=1` | Use generic flash attention for Q4_0 prefill. |
| `GPU_RESOURCE_CACHE_SIZE=0` | Disable the HIP driver resource cache on Windows for the measured VRAM profile. |
| `LLAMA_SERVER_PREFIX_CHECKPOINT=0` | Let newer checkpoints evict the one at the end of the system/tools prompt. |

## Windows, RX 9070 (16 GB), NariQ 3.0bpw with the DFlash2 draft

This branch (`nariq-hip`) is used day to day on Windows 11 with an RX 9070 (gfx1201). It is built with ROCm 10.2
(TheRock wheels, Clang 24) and the HIP runtime of the Adrenalin 26.11.2 driver. Compared with the Linux numbers
above, it adds:
- INT8 matrix-core verification of 2-8 draft tokens, with split-K;
- a 48-column flash-attention tile for the 7-token verify batch;
- flash attention that reads the Q4_0 KV cache directly in prefill;
- the coded embedding table read by the GPU from pinned host memory;
- server checkpoint fixes for hybrid models.

The task reports, in Italian, are in `nariq/hip-reports`.

Server settings used, with a 112K context and the draft at 6 tokens:

```bat
set LLAMA_ARG_SPEC_DRAFT_SAMPLING=probabilistic
set GPU_RESOURCE_CACHE_SIZE=0
llama-server --model Qwen3.8-27B-NariQ-3.0bpw.gguf --device ROCm0 -ngl 99 --ctx-size 114688 --parallel 1 ^
  --flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 -b 512 -ub 512 -tb 1 --jinja --fit off ^
  --spec-type draft-dflash --spec-draft-model Qwen3.8-27B-DFlash2-Q4_K_M.gguf --spec-draft-device ROCm0 ^
  --spec-draft-ngl 99 --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-n-max 6 --spec-draft-temp 0.8 -bs
```

Measured on 28/11/2026: a 384-token generation (seeds 42 and 173), then the same after a 32145-token prompt.

| Case | Result |
| --- | ---: |
| Chat, generation | 71.1 / 71.6 tokens/s (cycle 49.1 / 48.0 ms) |
| After 32K, generation | 72.9 tokens/s (cycle 51.0 ms) |
| 32K prompt | 31.0 s |
| VRAM | 13.37 GiB dedicated, plus 0.54 GiB shared (the pinned embedding table) |

On Windows, a machine that has been up for days can start placing part of the server in shared memory even when
VRAM is free. A reboot fixes it; compare the "Shared GPU memory" counter of `llama-server` with the line above.

## Checks

```sh
ctest --test-dir build-hip --output-on-failure -R trellis
./build-hip/bin/test-trellis ROCm0
```

`test-trellis ROCm0` compares HIP results with independently decoded CPU products (tolerance `2e-4 * (1 +
|reference|)`) across all bit widths, transforms, permutations, input shapes and mixed CPU/ROCm graphs.

## ROCm 10.1 crashes on AVX-512 hosts

On a Zen 4/5 host with ROCm 10.1, any HIP program dies with `SIGSEGV` (`si_addr == 0`) on its first upload or
stream creation. The cause is in ROCm, not in llama.cpp: `amd::roc::VirtualGPU` is allocated with plain `new`
(`rocclr/device/rocm/rocdevice.cpp:1900`), but this build emits 64-byte-aligned AVX-512 stores into it, and glibc
`malloc` only guarantees 16-byte alignment. Whether the object happens to land aligned is heap-layout dependent,
which is why the crash looks timing sensitive and appears or disappears between builds.

Preload a shim that aligns `operator new` to 64 bytes:

```sh
cat > /tmp/align-new.cpp <<'EOF'
#include <cstdlib>
#include <new>
static void * aligned(size_t n) {
    void * p = std::aligned_alloc(64, (n + 63) & ~size_t(63));
    if (!p && n) throw std::bad_alloc();
    return p;
}
void * operator new(size_t n)              { return aligned(n); }
void * operator new[](size_t n)            { return aligned(n); }
void   operator delete(void * p) noexcept  { std::free(p); }
void   operator delete[](void * p) noexcept{ std::free(p); }
void   operator delete(void * p, size_t) noexcept   { std::free(p); }
void   operator delete[](void * p, size_t) noexcept { std::free(p); }
EOF
g++ -O2 -shared -fPIC -o /tmp/libalignnew.so /tmp/align-new.cpp
LD_PRELOAD=/tmp/libalignnew.so ./build-hip/bin/test-trellis ROCm0
```

This is needed even for runs that look CPU-only: context fitting initialises the HIP backend to probe device
memory, so `-ngl 0` crashes the same way (use `-fit off` to skip it). Vulkan, and CUDA on NVIDIA, are unaffected.

**Recovering after a crash.** A killed or crashed HIP process can leave GPU memory accounted but unreferenced
(`mem_info_gtt_used` in `/sys/class/drm/card1/device/` stays high while no process owns it). If a display server
shares the GPU, that leak can starve the compositor and take the desktop down. Check the counter after a crash and
reboot if it does not fall back.

## Tested configuration and limits

One machine has run this: a Radeon RX 9070 XT (16 GB, gfx1201, RDNA4), ROCm 10.1, in-tree `amdgpu` on Linux 7.3,
Ryzen 7 9700X.

3.0bpw, text-only, `llama-bench` (3 repetitions), WMMA prefill on (default):

| Test | Result |
| --- | ---: |
| `pp512` | 828.3 tokens/s |
| `tg32` | 29.6 tokens/s |
| `pp512 @ d4096` / `tg32 @ d4096` | 803.4 / 29.3 tokens/s |
| `pp512` with `GGML_TRELLIS_HIP_MM=0` (scalar) | 164.2 tokens/s |
| Full GPU offload ceiling | ~83K tokens (14.3 GiB peak at 64K) |
| Full-vocab FP32 logit parity vs scalar (`ubatch=32`, 47 rows) | `mean_kl = 1.24e-07`, `top1 = 100%`, greedy identical |

Decode sits in the 15-30 tokens/s target range and is still scalar; prefill uses the matrix cores (~10x the
scalar tier, ~3.1x the initial 64x32 WMMA port) while keeping full fp32-level accuracy via hi/lo f16 activation
splitting. Fine for agent sessions and interactive use. Above the full-offload ceiling the context fit drops GPU
layers silently rather than failing; read the `offloaded N/65` log line when benchmarking.

Note for porters: the gfx12 WMMA accumulator feedback rounds with a small bias when chained across many k-blocks,
so the prefill kernel groups a few k-tiles and flushes each group into an fp32 register accumulator. Also,
`mma.cuh`'s fragment index helpers assume one wave per workgroup; the multi-wave kernel uses lane-explicit loads.
`GGML_TRELLIS_HIP_MM_KG` / `_NSUB` tune the k-tile grouping and token amortization.

Not qualified: vision, concurrent requests, other AMD GPUs, RDNA3 and older, Windows. Unknown: behaviour with
ROCm releases other than 10.1.
