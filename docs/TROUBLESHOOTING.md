# Troubleshooting

Start with `formic doctor`: it checks the processor, the memory, the GPU and its driver, the engine's libraries, the disk,
and tells what to expect from the machine. Add `-v` to any command to see the engine's own log.

| Symptom | Cause and fix |
|---|---|
| `No NVIDIA GPU found` | `nvidia-smi` is missing or sees no card. Install the NVIDIA driver. In Docker, start the container with `--gpus all` (NVIDIA Container Toolkit). In WSL 2, install the Windows NVIDIA driver; nothing is needed inside WSL. |
| `NVRTC library not found` | `pip install nvidia-cuda-nvrtc-cu12` in the same environment (it is a dependency of the wheel on Linux and Windows x86-64). |
| `libformic_core.so not found` | You are running from a source tree: build the core with `sh native/build.sh`, or install the wheel. |
| `not enough disk space` | The model needs about 80 to 100 GB in all. Point `FORMIC_HOME` at a larger disk. `FORMIC_FX_CACHE=0` (the default on Windows) saves up to 16 GB of cache for a longer load. |
| The download stops | Run the same command again: it resumes. A private or gated repository needs `HF_TOKEN`. |
| Slow answers (under 30 tokens/s) on a 12 or 16 GB card | Part of the experts stay in host memory; the card keeps a cache of them (`-v` prints its size). `formic bench` measures it (`--long`: as the context fills up); a smaller `--ctx` leaves more room for experts and for the cache. The cache needs page-locked host memory: with 16 GB of RAM the least used experts are loaded from disk instead, slower. |
| `the cache of the experts kept in host memory needs at least 64 slots` | The card has almost no VRAM left once the rest is placed: use a smaller `--ctx`. |
| `a context of N tokens does not fit on this machine`, or `prompts are read more slowly with a context of N tokens` | The context leaves too little room for the experts, on the card or in the memory the driver can lock (Windows: about half of the RAM). Use the size the message gives. |
| `still too little for every expert, prompts will be read slowly` (Windows) | Too little memory was free when the model loaded, even after waiting for it. Close other programs, or wait for the previous server to end, and start again; or use a smaller `--ctx`. |
| Free memory drops while the server runs (Windows) | The pages of the model's lookup table (20 GB of file) count as memory in use. The engine hands them back after an answer when less than 8 GB stay free. |
| `no drafter on this machine` | `--drafter` alone uses the drafter downloaded with the model: `formic pull formic-v2-flash --drafter` (0.8 GB). |
| The drafter makes answers slower | Expected: on every card measured so far (RTX 3090, full and limited to 12 GB) checking its drafts costs more than they save, above all on prose in other languages than English. Drop `--drafter` (the MTP block is used again); the answers are the same either way. |
| Slow in a container or on a shared machine | The engine uses the CPUs the container is allowed (its quota), not the cores the host shows. `--threads N` overrides. |
| `CUDA error 2 (out of memory)` at load | Another program holds VRAM: close it, or give the weights less with `--vram-gb N`, or lower `--ctx`. |
| `CUDA error 2 (out of memory)` while reading a long prompt, on a 12 or 16 GB card | The buffers of the fast prompt reading did not fit next to the expert cache. Leave it more room: `FORMIC_Q4_XC_MARGIN_GB=1.2` (default 0.8), or read by smaller blocks: `FORMIC_Q4_READ_BLOCK_AUTO=0`. |
| Prompts read slowly with `cuBLAS` missing from `-v` | The prompt reading uses NVIDIA cuBLAS for its matrix products: `pip install "nvidia-cublas-cu12>=12.9,<12.10"` (a dependency of the wheel on Linux and Windows x86-64). Without it the engine's own kernels do them, slower. |
| `the conversation fills the context` | The prompt plus the answer exceed `--ctx`. Use a larger context (slower beyond what the card holds) or start a new conversation. |
| `model formic-v1 is not installed on this machine` (HTTP 404) | The request named a model that is not downloaded: `formic pull formic-v1`, then send it again. `formic list` shows what is installed. |
| The first request for another model is slow, or the client times out | The server is switching models (about a minute). Raise the client's timeout, send a first short request to the new model, or start one server per model (`--port`, `--no-switch`). |
| A client keeps switching the server between two models | Each switch reloads a model. Pin the server with `--no-switch`, or give each model its own server and port. |
| A client fails on `logprobs`, `logit_bias`, a penalty or JSON mode | Not served for this model yet; remove the option in the client. |
| First start is long | Downloading (24 GB) and preparing the cache (10 to 40 minutes) happen once. Later starts take about a minute. |
| Different answers between two runs | Sampling is random by default: set `seed` (and the same settings) to reproduce an answer, or `temperature: 0`. Prompts are read on the Tensor Cores (not bit-identical); `--exact-read` reads them exactly. |
| The reasoning repeats "Let me do it." without acting, or the answer comes back empty | A known defect of the original model. The engine closes such a reasoning by itself (`--think-guard`, on by default; `-v` prints when it does) and leaves the repetitions out of the next prompts. If an answer is still cut, raise `max_tokens` in the client (16,384 or more). |

## Reporting a problem

Send the output of `formic doctor`, the command you ran with `-v`, and the last lines it printed.
