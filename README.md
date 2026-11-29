# NariQ HIP for RDNA4 on Windows

> **Unofficial fork, not affiliated with Nari Labs.** This is a derivative of
> **[nari-llama.cpp](https://github.com/nari-labs/nari-llama.cpp)**, the Nari Labs fork of llama.cpp that runs their
> NariQ trellis-coded GGUFs. All the NariQ format support comes from there. This fork adds work for AMD RDNA4 GPUs
> on **Windows** with HIP/ROCm, plus DFlash2 speculative decoding. The original Nari Labs README is kept at the end of
> this page.

## Target model

**[nari-labs/Qwen3.8-27B-NariQ-GGUF](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF)**, the NariQ
Qwen3.8-27B GGUFs. All tests and numbers on this page use **`Qwen3.8-27B-NariQ-3.0bpw.gguf` (3.0 bits per weight)**,
together with the vision projector and the DFlash2 draft (see [Models](#models-gguf)). The 2.5 and 2.0bpw files use the
same code but were not measured.

Stock llama.cpp (ggml-org master) cannot load NariQ files. So the reference for the comparison below is
nari-llama.cpp itself, not ggml-org master.

## Where it starts from

1. **nari-llama.cpp branch `nariq/b12431`:** the NariQ release `b12431-nariv0`, on upstream llama.cpp b12431.
2. **The RDNA4 HIP port** of [nari-llama.cpp PR #8](https://github.com/nari-labs/nari-llama.cpp/pull/8)
   (`057395dec`, 25/11/2026). It runs the Trellis products on gfx12 WMMA on Linux, without the speculative draft.
3. **Merged with ggml-org llama.cpp master of 28/11/2026** (`ec3dac264`). This brings the recent llama.cpp server,
   DFlash/DSpark speculative decoding and the HIP improvements.
4. **The RDNA4/Windows work listed in [What was changed](#what-was-changed)**, on branch `nariq-hip` of this
   repository (`e003768ba`, build 12914).

## Test system

| Part | Detail |
|---|---|
| GPU | AMD Radeon RX 9070, 16 GB (gfx1201, RDNA4) |
| Driver | AMD Adrenalin 26.11.2 (32.0.32029.2010), HIP runtime from the driver |
| ROCm libraries | ROCm 10.2 (TheRock wheels), Clang 24 |
| CPU | AMD Ryzen 7 5800X (8 cores) |
| RAM | 32 GB DDR4-3600 |
| Motherboard | ASUS ROG STRIX B550-F GAMING |
| OS | Windows 11 Pro (build 26200) |

## Release

The Releases have a ready-to-run Windows build: nothing to compile. Since the second release it is built for every
RDNA4 card and the RDNA3 desktop cards (see [Requirements](#requirements)). It contains:
- `llama-server` and the ROCm 10.2 math libraries, with their kernels for those GPUs;
- the launcher `run-nariq-hip-server.cmd`, which picks the AMD GPU with the most memory.

The first release (`e003768ba`) only supports the RX 9070 / 9070 XT.

To build it yourself instead, see [Building from source](#building-from-source-windows).

The build is used day to day by one local user with long contexts (112K tokens) and tool calls, as the backend of an
OpenClaw-based assistant.

## Performance on the RX 9070 (16 GB)

Model: `Qwen3.8-27B-NariQ-3.0bpw.gguf`, KV cache q4_0, flash attention on. With the draft, DFlash2 proposes 6 tokens
per step. All columns were measured on the [test system](#test-system) above:
- **nari-llama.cpp HIP:** the HIP build of the nari-llama.cpp RDNA4 port,
  [PR #8](https://github.com/nari-labs/nari-llama.cpp/pull/8) (`057395dec`), measured on 27/11/2026.
- **Vulkan fork:** my earlier Vulkan build of nari-llama.cpp for the same card (`8d94a9c7f`, branch
  [nariq-vulkan-rdna4](https://github.com/Filters83/rx7900-xtx/tree/nariq-vulkan-rdna4)).
- **This build:** `e003768ba`, measured on 28/11/2026.

**Prompt reading and single-token generation** (`llama-bench`, tokens/s):

| Test | nari-llama.cpp HIP | Vulkan fork | **This build** |
|---|---:|---:|---:|
| Prompt 512 tokens, empty context | 1230 | 1213 | **1243** |
| Prompt 4096 tokens, empty context | – | – | **1223** |
| Prompt 512 tokens after 32K | 811 | 822 | **947** |
| Prompt 4096 tokens after 32K | – | – | **928** |
| Draft verify batch (7 tokens) | 70 | 169 | **162** |
| Generation without draft, empty context | 31.8 | 30.1 | **32.0** |
| Generation without draft, after 32K | 27.8 | 28.7 | **28.1** |

**Server with the DFlash2 draft** (`llama-server`, 112K context, 384 generated tokens):

| Test | nari-llama.cpp HIP | Vulkan fork | **This build** |
|---|---:|---:|---:|
| Chat, seed 42 | no DFlash2 draft in that build | 71.5 t/s | **70.8 t/s** |
| Chat, seed 173 | – | 66.9 t/s | **72.0 t/s** |
| After a 32,145-token prompt | – | 66.3 t/s | **73.2 t/s** |
| Time for one draft-and-verify step (chat / after 32K) | – | – | **48-49 / 51 ms** |
| Reading the 32,145-token prompt | – | – | **30.9 s (1041 t/s)** |
| Answers in a chat with tools (6 seeds) | – | – | **65.8 t/s** |
| Tool-call replies (6 seeds) | – | – | **118 t/s**, correct call every time |
| VRAM (dedicated + shared) | – | ~14.0 + 0.15 GB | **13.37 + 0.54 GB** |

About 41-45% of the draft tokens are accepted. The 0.54 GB of shared memory is by design: the coded embedding table
stays in pinned RAM.

## What was changed

All changes target gfx1201 (RDNA4, wave32) on HIP. Other GPUs and backends keep the upstream paths.

1. **INT8 verification of the draft.** The 2-8 tokens that DFlash2 proposes are checked by a Trellis product on INT8
   matrix cores (`v_wmma_i32_16x16x16_iu8`), with split-K sized to fill the GPU. The FP32 path of nari-llama.cpp
   was 2.4× slower than Vulkan here; it is now on par.
2. **Flash attention for the verify batch.** A tile of 48 columns covers 8 tokens × the 6 query heads of each KV
   head (GQA 6, head 256). The previous tile had 64 columns, of which only 42 were used. Q is kept in shared memory.
   Each verify step at 32K went from 246 to 173 µs.
3. **Flash attention reading the Q4_0 KV cache directly in prefill.** This avoids the F16 copy of the whole cache:
   448 MiB of VRAM at 112K. It covers GQA 6 with head 256, and short batches with other even GQA ratios and with
   heads 64/128.
4. **Coded embeddings read by the GPU from pinned host memory.** The 304 MiB token table is not copied to VRAM. Each
   graph stays in one piece instead of a CPU part and a GPU part.
5. **Server cache for hybrid models (Qwen3.8 has recurrent layers):**
   - the checkpoint at the end of the system/tools prompt is kept, so editing an early message no longer re-reads the
     whole conversation;
   - draft tokens accepted after a stop string are dropped from the cache (adapted from
     [ggml-org/llama.cpp#32771](https://github.com/ggml-org/llama.cpp/pull/32771)).
6. **Upstream:**
   - few-row MMQ with WMMA for RDNA4 ([#32224](https://github.com/ggml-org/llama.cpp/pull/32224));
   - recurrent state read without copies ([#30139](https://github.com/ggml-org/llama.cpp/pull/30139));
   - the full master merge. On gfx120x, the merge keeps the previous FP32 warp-reduction order, so the logits match
     the validated build bit for bit.
7. **Windows runtime:**
   - `GPU_RESOURCE_CACHE_SIZE=0` stops the HIP runtime from keeping freed buffers, about 0.7 GB of VRAM;
   - `-tb 1` stops the batch threads from spinning on the CPU.

Tried and left out, with the reasons in `nariq/hip-reports`:
- INT8 activations for the prompt product, rejected because the logits were outside the quality limits;
- the DSpark draft, 15-29% slower than DFlash2 and +0.7 GB of VRAM;
- wider flash-attention tiles, which were slower for some shapes.

Every change passed `test-backend-ops` on ROCm0: TRELLIS 392/392, FLASH_ATTN_EXT 5141/5141, MUL_MAT 2815/2815,
GET_ROWS 239/239, TRELLIS_GET_ROWS 42/42.

## Requirements

- Windows 10/11 x64. Tested on Windows 11 Pro.
- An AMD Radeon card from this table:

  | Family | GPU target | Cards | Status |
  |---|---|---|---|
  | RDNA4 | gfx1201 | RX 9070 XT, RX 9070, RX 9070 GRE | **tested** (RX 9070) |
  | RDNA4 | gfx1200 | RX 9060 XT, RX 9060 | built, not tested |
  | RDNA3 | gfx1100 | RX 7900 XTX, RX 7900 XT, RX 7900 GRE | built, not tested |
  | RDNA3 | gfx1101 | RX 7800 XT, RX 7700 XT | built, not tested |
  | RDNA3 | gfx1102 | RX 7600 XT, RX 7600 | built, not tested |

  The optimisations listed above are written for RDNA4 and are switched on only there. On RDNA3 the same build uses the
  generic paths, so expect lower speed than on RDNA4.

  The model needs a 16 GB card for long contexts. On 8-12 GB cards, lower `CTX` and drop the draft.

  Integrated GPUs (Radeon 780M, Strix Point/Halo) and RDNA2 or older are not in the build.
- An AMD Adrenalin driver that ships the HIP runtime (`amdhip64_7.dll` in System32). Tested with 26.11.2. No ROCm
  install is needed: the release folder contains hipBLAS, rocBLAS, hipBLASLt and rocSOLVER from ROCm 10.2.
- About 14 GB of free VRAM for the 112K context, and 16 GB+ of system RAM. Close GPU-heavy apps (browsers with
  hardware acceleration, video players, other AI tools) before starting.

## Models (GGUF)

| File | Size | Source |
|---|---:|---|
| `Qwen3.8-27B-NariQ-3.0bpw.gguf` | 9.4 GB | [nari-labs/Qwen3.8-27B-NariQ-GGUF](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF) |
| `Qwen3.8-27B-NariQ-mmproj-BF16.gguf` (vision, optional) | 0.9 GB | [nari-labs/Qwen3.8-27B-NariQ-GGUF](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF) |
| `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (draft, optional) | 1.1 GB | Q4_K_M GGUF of [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |

Only the 3.0bpw model was tested. The 2.5 and 2.0bpw files should load but have not been measured.

## Setup

1. Download the zip from the Releases and extract it, for example to `C:\nariq`.
2. Create a `models` folder inside it and put the GGUF files there with the names above.
3. Run `run-nariq-hip-server.cmd`. After about 10 seconds the chat page and the OpenAI-compatible API are at
   http://127.0.0.1:8080.

The launcher accepts these variables, set before running it:

| Variable | Default |
|---|---|
| `MODEL` | `models\Qwen3.8-27B-NariQ-3.0bpw.gguf` |
| `DRAFT` | `models\Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (skipped if missing) |
| `MMPROJ` | `models\Qwen3.8-27B-NariQ-mmproj-BF16.gguf` (skipped if missing) |
| `CTX` | `114688` (112K tokens) |
| `DEVICE` | the ROCm GPU with the most memory, for example `ROCm0`. Set `DEVICE=ROCm1` to choose one: `llama-server --list-devices` lists them, and it matters on PCs whose CPU has an integrated Radeon GPU |

Extra arguments are passed to `llama-server`, for example `run-nariq-hip-server.cmd --port 8081`.

What the launcher runs:

```bat
set LLAMA_ARG_SPEC_DRAFT_SAMPLING=probabilistic
set GPU_RESOURCE_CACHE_SIZE=0
llama-server --model models\Qwen3.8-27B-NariQ-3.0bpw.gguf --mmproj models\Qwen3.8-27B-NariQ-mmproj-BF16.gguf ^
  --no-mmproj-offload --device %DEVICE% --n-gpu-layers 99 --ctx-size 114688 --parallel 1 ^
  --flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --batch-size 512 --ubatch-size 512 -tb 1 ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --repeat-penalty 1 --jinja --reasoning-effort medium ^
  --cache-ram 4096 --ctx-checkpoints 12 --fit off ^
  --spec-type draft-dflash --spec-draft-model models\Qwen3.8-27B-DFlash2-Q4_K_M.gguf --spec-draft-device %DEVICE% ^
  --spec-draft-ngl 99 --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-n-max 6 --spec-draft-temp 0.8 -bs ^
  --host 127.0.0.1 --port 8080
```

Notes:
- `LLAMA_ARG_SPEC_DRAFT_SAMPLING=probabilistic` turns on rejection sampling. The output follows the model's own
  distribution, and the draft runs at temperature 0.8.
- The vision projector runs on the CPU (`--no-mmproj-offload`) to save VRAM.
- A longer draft (7-8 tokens) gave only 1-2% more and uses more VRAM.
- Fallback switches for each change are listed in [nariq/README-hip.md](nariq/README-hip.md), for example
  `GGML_TRELLIS_HIP_EMBED=0` and `LLAMA_SERVER_PREFIX_CHECKPOINT=0`.

## Known issues

- On Windows, after a few days of uptime the driver can start putting part of the server in shared memory even with
  VRAM free. Every build then slows down by 5-45%. In Task Manager, the "Shared GPU memory" of `llama-server` goes
  well above 0.54 GB. A reboot fixes it.
- Only one slot (`--parallel 1`) and one GPU (RX 9070) have been tested.
- If you see `ROCm error` followed by `ggml-cuda.cu:NNN`, the line above it holds the actual error. The path in that
  line is only the source file name embedded at build time. Usual causes:
  - an unsupported GPU (check the table in [Requirements](#requirements));
  - the integrated GPU picked instead of the card (set `DEVICE`);
  - an old driver.

## Building from source (Windows)

This is for building the same server as the release zip yourself.

**Requirements:**
- Visual Studio 2026 (Community is fine) with the "Desktop development with C++" workload, which includes CMake and
  Ninja;
- Git and Python 3.12;
- the AMD Adrenalin driver, for the HIP runtime used when the server runs.

**1. ROCm SDK.** Install the ROCm 10.2 Python wheels from [TheRock](https://github.com/ROCm/TheRock) into a venv. They
provide:
- Clang 24 and the HIP headers;
- the math libraries;
- one `rocm-sdk-device-<gfx>` package per GPU target, with the rocBLAS and hipBLASLt kernels for that GPU.

The packages used here, all version 10.2.0, came from AMD's index `https://stable.repo.amd.com/rocm/whl-next/`. The
steps below assume the venv is in `C:\rocm-venv`:

```bat
py -3.12 -m venv C:\rocm-venv
C:\rocm-venv\Scripts\python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ ^
  rocm==10.2.0 rocm-sdk-core==10.2.0 rocm-sdk-devel==10.2.0 rocm-sdk-libraries==10.2.0 ^
  rocm-sdk-device-gfx1201==10.2.0
```

For more GPUs, add their packages: `rocm-sdk-device-gfx1200`, `-gfx1100`, `-gfx1101`, `-gfx1102`. Each is 200-400 MB.

**2. Source:**

```bat
git clone -b nariq-hip https://github.com/Filters83/nariq-hip-rdna4.git
cd nariq-hip-rdna4
```

**3. Build** from an "x64 Native Tools Command Prompt for VS":

```bat
set "ROCM_ROOT=C:\rocm-venv\Lib\site-packages\_rocm_sdk_devel"
set "HIP_PATH=%ROCM_ROOT%"
set "PATH=%ROCM_ROOT%\lib\llvm\bin;%ROCM_ROOT%\bin;%PATH%"
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON "-DGPU_TARGETS=gfx1201" ^
  -DCMAKE_C_COMPILER="%ROCM_ROOT%/lib/llvm/bin/clang.exe" -DCMAKE_CXX_COMPILER="%ROCM_ROOT%/lib/llvm/bin/clang++.exe"
cmake --build build-hip --target llama-server
```

`GPU_TARGETS` sets the GPUs the build runs on. Build only for your own card, because each target adds to the build time
and to the size of `ggml-hip.dll`. The release uses `"-DGPU_TARGETS=gfx1100;gfx1101;gfx1102;gfx1200;gfx1201"`, which
makes `ggml-hip.dll` 354 MB instead of 84 MB for one target.

Add `test-backend-ops` to the targets for the kernel tests:
`build-hip\bin\test-backend-ops test -b ROCm0 -o TRELLIS`.

**4. Package.** Put these in one folder, next to `nariq\run-nariq-hip-server.cmd`:
- from `build-hip\bin`: `llama-server.exe`, `llama-server-impl.dll`, `llama-common.dll`, `llama.dll`, `mtmd.dll`,
  `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll`, `ggml-hip.dll`;
- from `C:\rocm-venv\Lib\site-packages\_rocm_sdk_libraries\bin`: `hipblas.dll`, `rocblas.dll`, `libhipblaslt.dll`,
  `libtensilelite-host.dll`, `origami.dll`, `rocsolver.dll`, and the folders `rocblas\library` and
  `hipblaslt\library` (with the same sub-paths).

The HIP runtime itself (`amdhip64_7.dll`) is not copied: it comes from the driver.

---

# nari-llama.cpp (original README)

The Nari Labs fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that runs the NariQ trellis-coded
[Qwen3.8-27B GGUFs](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF) at 3.0, 2.5 and 2.0 bits per weight.
Stock llama.cpp, Ollama and LM Studio cannot load these files yet. Based on upstream b12431 (`a946eb5`).

(Nov 20, 2026) First release, [`b12431-nariv0`](https://github.com/nari-labs/nari-llama.cpp/releases/tag/b12431-nariv0):
NariQ v1 GGUFs of Qwen3.8-27B at 3.0, 2.5 and 2.0 bits per weight.

## Performance

| Qwen3.8-27B | Size | DeepSWE solved | DeepSWE score | Terminal-Bench 2.1 | AIME 25+26 | RealWorldQA | MGSM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 53.8 GB | 44 | 83.0 | 62.6 | 97.7 | 82.4 | 94.0 |
| NariQ 3.0bpw | 10.1 GB | 47 | 84.9 | 63.8 | 98.3 | 82.4 | 93.1 |
| NariQ 2.5bpw | 8.4 GB | 46 | 84.5 | 60.2 | 96.5 | 81.3 | 91.8 |
| NariQ 2.0bpw | 6.8 GB | 33 | 75.7 | 52.4 | 86.0 | 80.9 | 90.6 |

DeepSWE v1.1: tasks fully solved of 113, and the mean share of each task's new tests that pass (%), one attempt per
task. Terminal-Bench 2.1: mean test reward over 82 tasks × 3 attempts (%). Both use Claude Code driving the model.
AIME, RealWorldQA and MGSM: % correct. Details are in the [technical report](https://arxiv.org/abs/2611.26157) and on the
[model card](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF).

Decode on one RTX PRO 6000, one session, at 4K / 64K tokens of context: 88.9 / 70.7 (3.0bpw), 99.2 / 77.5 (2.5bpw) and
111.7 / 85.0 (2.0bpw) tokens/s.

## Quick start (Linux x86-64, NVIDIA GPU)

```sh
curl -fsSLO https://github.com/nari-labs/nari-llama.cpp/releases/download/b12431-nariv0/run.sh
bash run.sh 3.0   # or 2.5, 2.0
```

`run.sh` downloads the binaries and model once, checks every sha256, fits the context to free GPU memory and serves a
chat page and an OpenAI-compatible API at http://127.0.0.1:8080. Options: `--port N`, `--no-vision`, `--docker`,
`--download-only`; arguments after `--` go to `llama-server` (`bash run.sh --help`). Files go to
`~/.cache/nari-llama.cpp`, about 13 GB with the 3.0bpw file. With the `hf` CLI installed (`pip install -U
huggingface_hub`), the model files download through it, in parallel and often much faster than one curl stream, and
are still checked against their sha256; `TRELLIS_NO_HF=1` turns this off.

It needs an NVIDIA driver of 570 or newer, glibc 2.34 or newer, libstdc++ with `GLIBCXX_3.4.30` and libgomp (Ubuntu
22.04 or newer, Debian 12 or newer). On RHEL 9, Rocky 9 or Amazon Linux 2023, use `bash run.sh 3.0 --docker`.

A 24 GB GPU fits about 135K / 160K / 184K tokens of context with the 3.0 / 2.5 / 2.0bpw file and the vision projector;
the full 262K context needs about 30 / 28 / 27 GB.

### Windows (experimental)

Download `run.ps1` from the [release](https://github.com/nari-labs/nari-llama.cpp/releases/tag/b12431-nariv0) and
run it in PowerShell (NVIDIA driver 572 or newer):

```powershell
powershell -ExecutionPolicy Bypass -File run.ps1 -Budget 3.0   # or 2.5, 2.0
```

It downloads the native Windows build and the model, checks every sha256 and serves the chat page and API at
http://127.0.0.1:8080. Manual setup: [README-windows.md](nariq/README-windows.md).

On Windows, close to 1.5 GB of GPU memory can go to the desktop, which shortens the fitted context. For example, an
RTX 5060 Ti 16 GB fits about 47K tokens of context with the 2.5bpw file and the vision projector.

The Windows binaries are not code-signed yet, so Windows 11 blocks them when Smart App Control is on. To run them, turn
it off in Windows Security > App & browser control > Smart App Control settings (on many Windows 11 versions it cannot
be turned back on without resetting Windows), or use the WSL2 workaround below.

<details>
<summary>Workaround: keep Smart App Control on and run the Linux build in WSL2</summary>

Set up a distribution once with `wsl --install` (Ubuntu 22.04 or newer), open it, and run the Linux quick start:

```sh
curl -fsSLO https://github.com/nari-labs/nari-llama.cpp/releases/download/b12431-nariv0/run.sh
bash run.sh 3.0   # or 2.5, 2.0
```

Files go to `~/.cache/nari-llama.cpp` inside WSL, and the server is reachable from Windows at http://127.0.0.1:8080.
In one test it decoded about 10% slower than the native build. From the next release, `run.ps1 -Wsl` does this from
PowerShell.

</details>

### Manual setup

```sh
mkdir nari-llama.cpp
tar -xzf nari-llama.cpp-b12431-nariv0-bin-linux-cuda-12.8-x64.tar.gz --strip-components=1 -C nari-llama.cpp
tar -xzf cudart-nari-llama.cpp-b12431-nariv0-linux-cuda-12.8-x64.tar.gz --strip-components=1 -C nari-llama.cpp
hf download nari-labs/Qwen3.8-27B-NariQ-GGUF \
    Qwen3.8-27B-NariQ-3.0bpw.gguf Qwen3.8-27B-NariQ-mmproj-BF16.gguf --local-dir .   # pip install -U huggingface_hub
./nari-llama.cpp/llama-server -m Qwen3.8-27B-NariQ-3.0bpw.gguf --mmproj Qwen3.8-27B-NariQ-mmproj-BF16.gguf \
    --fit-target 2560 --port 8080 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

The archives are on the [release page](https://github.com/nari-labs/nari-llama.cpp/releases/tag/b12431-nariv0).
Without `-c`, the context is fitted to free GPU memory (`--fit-target 2560` keeps room for the vision projector); add
`-c N` to cap it. Keep `--port 8080`: this version otherwise listens on 9931. The sampling flags are the thinking-mode
settings the scores used.

### Docker

With the NVIDIA Container Toolkit, from the folder that holds the GGUFs:

```sh
docker run --rm --gpus all -p 127.0.0.1:8080:8080 -v "$PWD:/models:ro" ghcr.io/nari-labs/nari-llama.cpp:b12431-nariv0 \
    -m /models/Qwen3.8-27B-NariQ-3.0bpw.gguf --mmproj /models/Qwen3.8-27B-NariQ-mmproj-BF16.gguf \
    --fit-target 2560 --min-p 0 --host 0.0.0.0 --port 8080
```

## Hardware

| Hardware | Status |
| --- | --- |
| NVIDIA, compute capability 8.0+, Linux | Tested on RTX PRO 6000, H100, L4 and A10G. Native code for 8.6, 8.9, 9.0 and 12.0; other cards compile PTX on first start (about 50 s). |
| NVIDIA, Windows | Experimental. Run on a GeForce RTX 5060 Ti (Windows 11), not qualified yet. Blocked by Smart App Control when it is on (not code-signed yet). |
| NVIDIA GeForce | One card run so far, not qualified: RTX 5060 Ti 16 GB, 2.5bpw with the vision projector, about 38 tokens/s decode on Windows (512 tokens, short prompt). |
| NVIDIA, Linux ARM64 (GH200, DGX Spark) | No release binaries; build from source, untested. |
| Apple Silicon | Experimental, build from source, about 3.8 (3.0bpw) to 4.9 (2.0bpw) tokens/s on an M3 Pro ([Metal notes](nariq/README-metal.md)). |
| AMD RDNA4, Linux (ROCm) | Experimental, build from source, one card run so far: RX 9070 XT 16 GB, 3.0bpw, about 225 tokens/s prompt (WMMA) and 16 tokens/s decode, full offload up to about 83K context ([HIP notes](nariq/README-hip.md)). On AVX-512 hosts ROCm 10.1 needs the object-alignment workaround described there. |
| CPU | Every coded operation runs on the CPU, slowly for a 27B model. |
| AMD GPUs, Linux (ROCm) | Experimental source build for the RX 7900 XTX and RX 9070 XT. GPU validation is pending. [Use the `nariq/experimental-amd` branch](https://github.com/nari-labs/nari-llama.cpp/tree/nariq/experimental-amd). |
| Other AMD RDNA3 and older, Intel GPUs | NariQ coded operations run on the CPU. |

Kernel tuning has focused on the RTX PRO 6000; on other GPUs NariQ files are slower than comparable stock GGUFs for
now. Coded embedding lookups run on the CPU. LoRA adapters on NariQ weights are rejected.

## Build from source

Needs CMake 3.18 or newer, a C++17 compiler and, for CUDA, the CUDA toolkit (the releases use 12.8).

On Apple Silicon, run `bash nariq/run-mac.sh 2.0` from the checkout to verify the weights, build the Metal server and start local chat. See the [Mac quick start](nariq/README-metal.md) for prerequisites and options.

```sh
git clone --branch b12431-nariv0 https://github.com/nari-labs/nari-llama.cpp && cd nari-llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON    # or -DGGML_CUDA=OFF for CPU only
cmake --build build -j 4
./build/bin/llama-server -m model.gguf --mmproj projector.gguf --port 8080
```

## Contributing

We welcome open-source contributions that speed up NariQ inference on more hardware: faster kernels for GeForce,
Ampere, Ada and Hopper cards, Apple Silicon, AMD and Intel GPUs, and the CPU path. Report bugs or results on your
hardware in [Issues](https://github.com/nari-labs/nari-llama.cpp/issues), and open pull requests against
`nariq/b12431`; a change should keep the [CUDA qualification](nariq/cuda-qualification.md) parity checks passing and
report decode and prefill tokens/s before and after.

## More

- [Tensor format](nariq/FORMAT.md)
- [Packaging, conversion and checks](nariq/README.md)
- [CUDA qualification record](nariq/cuda-qualification.md)
- [Metal](nariq/README-metal.md)

General llama.cpp documentation is in [docs](docs/) and [upstream](https://github.com/ggml-org/llama.cpp), which does
not endorse this fork.

## Contact us

For technical consulting, compute sponsorships, or partnership inquiries, please contact founders@narilabs.com.

## License

llama.cpp and the NariQ additions are under the [MIT license](LICENSE). The vendored libtrellis keeps its
[Apache-2.0 license](ggml/src/ggml-cuda/libtrellis/LICENSE). The coded layout follows
[exllamav3](https://github.com/turboderp-org/exllamav3) (MIT); see [NOTICE](nariq/NOTICE).
