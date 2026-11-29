@echo off
rem NariQ 3.0 bpw on HIP (ROCm 10.2, AMD RDNA4 gfx1201) with the DFlash2 draft, with the settings tested on an RX 9070
rem 16 GB (112K context, q4_0 KV cache) and used by the OpenClaw profile. This script sits next to llama-server.exe.
rem Requirements: Windows with an AMD driver that ships the HIP runtime (tested with Adrenalin 26.11.2: amdhip64_7.dll in
rem System32); the ROCm math libraries are in this folder. Put the GGUF files in a "models" folder next to this script,
rem or set MODEL, DRAFT, MMPROJ (vision projector) or CTX before running it. The draft and the projector are optional.
rem Extra arguments go to llama-server (for example --port 8081). Chat page and OpenAI-compatible API: http://127.0.0.1:8080
setlocal
cd /d "%~dp0"
if not defined MODEL set "MODEL=models\Qwen3.8-27B-NariQ-3.0bpw.gguf"
if not defined DRAFT set "DRAFT=models\Qwen3.8-27B-DFlash2-Q4_K_M.gguf"
if not defined MMPROJ set "MMPROJ=models\Qwen3.8-27B-NariQ-mmproj-BF16.gguf"
if not defined CTX set "CTX=114688"
rem GPU: DEVICE=ROCm1 (for example) picks one; otherwise the ROCm device with the most memory, so an integrated GPU
rem listed as ROCm0 is skipped. "llama-server --list-devices" shows them.
if not defined DEVICE for /f "usebackq delims=" %%D in (`powershell -NoProfile -Command "$l = & '%~dp0llama-server.exe' --list-devices 2>$null | Select-String 'ROCm\d+:.*\((\d+) MiB'; if ($l) { ($l | Sort-Object { [int]$_.Matches[0].Groups[1].Value } -Descending | Select-Object -First 1).Line.Trim().Split(':')[0] }"`) do set "DEVICE=%%D"
if not defined DEVICE (
    echo No ROCm GPU found. Check that the AMD Adrenalin driver is installed and the card is supported.
    exit /b 1
)
echo Using GPU %DEVICE%
if not exist "%MODEL%" (
    echo Model not found: %MODEL%
    echo Download it from https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF or set MODEL to its path.
    exit /b 1
)
rem rejection sampling for the draft (same output distribution as the model)
set "LLAMA_ARG_SPEC_DRAFT_SAMPLING=probabilistic"
rem the HIP runtime on Windows keeps freed buffers cached: without the cache the compute buffer reallocated at the first
rem request is not held twice (about 0.7 GB of VRAM)
set "GPU_RESOURCE_CACHE_SIZE=0"
set "VISION="
if exist "%MMPROJ%" set VISION=--mmproj "%MMPROJ%" --no-mmproj-offload
set "SPEC="
if exist "%DRAFT%" set SPEC=--spec-type draft-dflash --spec-draft-model "%DRAFT%" --spec-draft-device %DEVICE% --spec-draft-ngl 99 --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-n-max 6 --spec-draft-temp 0.8 -bs
rem -tb 1: one CPU thread for batches (the CPU part of the graph is tiny; more threads only spin)
"%~dp0llama-server.exe" --model "%MODEL%" %VISION% --device %DEVICE% --n-gpu-layers 99 --ctx-size %CTX% --parallel 1 ^
    --flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --batch-size 512 --ubatch-size 512 -tb 1 ^
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --repeat-penalty 1 --jinja --reasoning-effort medium ^
    --cache-ram 4096 --ctx-checkpoints 12 --fit off %SPEC% --host 127.0.0.1 --port 8080 %*
