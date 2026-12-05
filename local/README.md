# Local setup

## Linux

The browser demo and the HTTP API run as standard FastAPI/Uvicorn processes with Python 3.14. For OpenAI Decisions, set `OPENAI_API_KEY` in the launching shell.

~~~sh
uv sync --locked --extra api
uv run liw web
~~~

Open `http://127.0.0.1:8088` for the demo. To run the pipeline API, use `uv run liw serve --backend openai` and open `http://127.0.0.1:8000/docs` for its request schema.

### Flash on Linux with AMD ROCm

The [Linux ROCm profile](flash-v13-linux-rocm-profile.json) targets Linux x86-64 with Python 3.14 and AMD `gfx1201` GPUs such as the Radeon RX 9070 XT. It uses the same Flash checkpoint and PyTorch 2.15.0 with ROCm 10.2.0 as the Windows setup. Linux uses AMD's Linux wheels and matching ROCm Triton build. The Windows setup uses Windows wheels and `triton-windows`. On Linux, make sure the `amdgpu` driver is active and your account has access to the GPU. [AMD PyTorch installation](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?fam=radeon&gfx=gfx1201&gpu=rx-9070-xt&i=pip&os=linux) · [AMD GPU access](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/prerequisites.html#configuring-permissions-for-gpu-access).

From the project root, install the [Linux runtime requirements](flash-linux-rocm-requirements.txt) in a dedicated environment.

~~~sh
uv venv --python 3.14 .tools/flash-linux
uv pip install --python .tools/flash-linux/bin/python -r local/flash-linux-rocm-requirements.txt '.[api]'
~~~

Check which GPU indices PyTorch sees. ROCm uses PyTorch's `cuda:N` device syntax.

~~~sh
.tools/flash-linux/bin/python -c 'import torch; print("ROCm:", torch.version.hip); print([(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())])'
~~~

Once the target GPU appears, download the pinned checkpoint and start the browser demo. Pass `--device cuda:N` if the intended GPU has a different index.

~~~sh
uv run python -m scripts.setup_flash
.tools/flash-linux/bin/python -m scripts.flash_web_ui --profile local/flash-v13-linux-rocm-profile.json
~~~

To run the HTTP API by itself, use the same environment and checkpoint.

~~~sh
.tools/flash-linux/bin/liw serve --backend flash --device cuda:0 \
    --checkpoint .tools/model-reference/pplx-flash-v1.3
~~~

Submit a short request to the standalone API to exercise GPU inference.

~~~sh
curl -fsS http://127.0.0.1:8000/v1/prune -H 'Content-Type: application/json' -d '{"text":"Hello! The VPN connection drops after five minutes."}'
~~~

The Linux packages installed and imported in a Debian container on Docker Desktop with Python 3.14. The container detected the RX 9070 XT through WSL2, but a basic PyTorch BF16 GPU operation failed with `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`. Flash inference on native Linux still needs a hardware test. The published Flash inference measurements use Windows with ROCm. [Related AMD WSL2 issue](https://github.com/ROCm/rocm-systems/issues/13291).

## Flash with NVIDIA CUDA

The [CUDA requirements](flash-cuda-requirements.txt) target Linux and Windows x86-64 with Python 3.14, PyTorch 2.14.0 and CUDA 13.0. Use a CUDA 13-compatible NVIDIA driver and an Ampere or newer GPU with native BF16 support. Flash v1.3 needs about 8.5 GiB of VRAM for its weights plus memory for inference. [NVIDIA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) · [NVIDIA BF16 support](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html) · [Flash v1.3 requirements](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3#usage).

Both platforms use the same Flash checkpoint and FastAPI app. Linux installs upstream Triton and needs a C compiler such as GCC for Triton JIT. Windows installs the corresponding Triton Windows build and needs the x64 Visual C++ Redistributable. [Triton compiler lookup](https://github.com/triton-lang/triton/blob/v3.8.0/python/triton/runtime/build.py) · [Triton Windows prerequisites](https://github.com/triton-lang/triton-windows#6-vcredist).

From the project root, create the environment and check which GPU indices PyTorch sees before downloading the checkpoint.

### CUDA on Linux

~~~sh
uv venv --python 3.14 .tools/flash-linux-cuda
uv pip install --python .tools/flash-linux-cuda/bin/python -r local/flash-cuda-requirements.txt '.[api]'
.tools/flash-linux-cuda/bin/python -c "import torch, triton; print(torch.version.cuda, triton.__version__); print([(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())])"
~~~

~~~sh
.tools/flash-linux-cuda/bin/python -m scripts.setup_flash
.tools/flash-linux-cuda/bin/python -m scripts.flash_web_ui --profile local/flash-v13-linux-cuda-profile.json
~~~

Use the following command for the standalone HTTP API.

~~~sh
.tools/flash-linux-cuda/bin/liw serve --backend flash --device cuda:0 --checkpoint .tools/model-reference/pplx-flash-v1.3
~~~

### CUDA on Windows

~~~powershell
uv venv --python 3.14 .tools/flash-windows-cuda
uv pip install --python .tools/flash-windows-cuda/Scripts/python.exe -r local/flash-cuda-requirements.txt '.[api]'
.\.tools\flash-windows-cuda\Scripts\python.exe -c "import torch, triton; print(torch.version.cuda, triton.__version__); print([(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())])"
~~~

~~~powershell
.\.tools\flash-windows-cuda\Scripts\python.exe -m scripts.setup_flash
.\.tools\flash-windows-cuda\Scripts\python.exe -m scripts.flash_web_ui --profile local/flash-v13-windows-cuda-profile.json
~~~

Use the following command for the standalone HTTP API.

~~~powershell
.\.tools\flash-windows-cuda\Scripts\liw.exe serve --backend flash --device cuda:0 --checkpoint .tools/model-reference/pplx-flash-v1.3
~~~

Open the browser demo at `http://127.0.0.1:8088` and submit text, or send a short `POST /v1/prune` from the standalone API docs at `http://127.0.0.1:8000/docs`. Use `--device cuda:N` with either launcher if the intended GPU has a different index.

The CUDA packages installed and imported in a Debian container with Python 3.14. The LessIsWise BF16 convolution compiled for NVIDIA compute capabilities 8.6, 8.9, and 12.0. A live NVIDIA prune is pending. The profile uses Triton 3.8 to match the checkpoint's PyTorch version. Flash Linear Attention recommends Triton 3.9 or newer on Hopper and Blackwell. [Flash Linear Attention installation notes](https://github.com/fla-org/flash-linear-attention/blob/main/INSTALL.md#from-pypi).

## Web UI

Double-click [Open LessIsWise.cmd](../Open%20LessIsWise.cmd) to start the configured checkout. It serves **Perplexity Flash v1.3 · BF16 isolated** at **http://127.0.0.1:8088**. The [local profile](flash-v13-profile.json) specifies the ROCm Python environment, GPU and checkpoint. On the tested Radeon RX 9070 XT the device is `cuda:1`. The launcher uses the fused convolution and the measured FLA configuration for `gfx1201`. See [Flash setup and measurements](../docs/PPLX_FLASH_EVALUATION.md).

For a fresh Windows x86-64 checkout with an AMD `gfx1201` GPU, install the [pinned ROCm runtime](flash-windows-rocm-requirements.txt) in its own Python 3.14 environment. Use a short checkout path such as `C:\src\LessIsWise` so the nested GPU library files fit Windows path limits. The checkpoint weights take about 9.1 GB of disk space. [AMD PyTorch installation](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html) · [Flash measurements](../docs/PPLX_FLASH_EVALUATION.md#flash-v13-with-isolated-questions).

~~~powershell
uv venv --python 3.14 .tools/pplx-v13-compiled
uv pip install --python .tools/pplx-v13-compiled/Scripts/python.exe -r local/flash-windows-rocm-requirements.txt '.[api]'
.\.tools\pplx-v13-compiled\Scripts\python.exe -m scripts.setup_flash
.\.tools\pplx-v13-compiled\Scripts\python.exe -c "import torch; print([(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())])"
~~~

The shortcut uses `cuda:1` from the saved profile. If PyTorch shows your discrete GPU at another index, pass that index with `--device` when launching in the foreground. A fresh Windows environment on the RX 9070 XT passed a live `/v1/prune` with the decisions audit enabled.

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/web-ui.ps1 -OpenBrowser
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/web-ui.ps1 -Action Status
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/web-ui.ps1 -Action Stop
~~~

FastAPI serves the demo and `POST /v1/prune` on port 8088. The local UI and the versioned endpoint share the Flash worker. To switch the UI to OpenAI Decisions, set `OPENAI_API_KEY` in the launching shell and select **OpenAI Decisions · gpt-6-luna**. To run OpenAI without loading Flash, use the [standalone browser command](../README.md#openai-decisions).

Use **Passages** to clean sentences and clauses. **Passages → words · experimental** adds word and pair decisions on the remaining text. The Flash provider ranks larger candidate sets before exact edit scoring. **Group paragraphs and lists first** is optional in both modes. **Remove routine boilerplate** is on by default, while **Remove contact details** is off. See [current controls and thresholds](../docs/CURRENT_STATE.md#web-ui) and [word scoring](../docs/WORD_PRUNING.md).

The result opens in **Changes**, which highlights actual removals. Clear **Show removals** to read or copy the cleaned text. **Inspect model decisions** exposes passage scores and, in word mode, the ranking and edit audit. The editor accepts up to 100,000 characters. Model context, candidate limits and execution budgets can constrain individual runs.

The launcher starts a hidden process and verifies its identity before stopping it. Logs are under `.tools/web-ui/`. Stopping the UI releases its GPU allocations. For the measured latency increase under shared video-memory use, see [runtime troubleshooting](../docs/RUNTIME_PERFORMANCE.md#flash-v13-on-the-radeon-rx-9070-xt).

To run the same UI in a foreground terminal:

~~~powershell
.\.tools\pplx-v13-compiled\Scripts\python.exe -m scripts.flash_web_ui --profile local/flash-v13-profile.json --device cuda:1
~~~

## Flash HTTP service

Use the standalone service commands in the [NVIDIA CUDA](#flash-with-nvidia-cuda) or [Linux AMD ROCm](#flash-on-linux-with-amd-rocm) setup. For AMD on Windows, use the [checkpoint and GPU environment](#web-ui) for the service as well. On the tested Radeon, use `cuda:1`.

~~~powershell
uv pip install --python .tools/pplx-v13-compiled/Scripts/python.exe '.[api]'
$env:FLA_CONFIG_DIR = (Resolve-Path local/flash-fla-gfx1201).Path
$env:FLA_CACHE_MODE = 'default'
.\.tools\pplx-v13-compiled\Scripts\liw.exe serve --backend flash --device cuda:1 --checkpoint .tools/model-reference/pplx-flash-v1.3
~~~

The FLA settings shown above apply to the tested `gfx1201` GPU. The server loads the checkpoint once per process, so run one process per assigned GPU when scaling to multiple devices. Both backend deployments expose the same [pruning HTTP API](../README.md#integrate-over-http).

## QA reader benchmark

The [QA reader profile](qa-reader-profile.json) runs stock Qwen3.5 4B on port 8091 for downstream answer-preservation comparisons. It generates QA answers from the original and pruned inputs. The Flash model handles pruning. [Passage quality benchmark](../benchmarks/PASSAGE_QUALITY.md).

~~~powershell
uv run python scripts/install_local.py
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/local-server.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/local-server.ps1 -Action Stop
~~~

The [benchmark index](../benchmarks/README.md) links to the historical Decider profiles and tools.
