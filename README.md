# Formic-Nest

**Website: [formic.ulycorp.com](https://formic.ulycorp.com)** · Model: [Ulycorp/Formic-V2-Flash](https://huggingface.co/Ulycorp/Formic-V2-Flash)

**Formic Nest** is the inference engine of the **Formic** models. It runs them on your own computer and serves them behind
an OpenAI-compatible API, so that your chat client, coding agent or script can use them like any other endpoint. Nothing is
sent to a remote service: the only network access is downloading a model.

- [What it is](#what-it-is)
- [Models](#models)
- [Requirements](#requirements)
- [Installation](#installation)
- [Using it](#using-it)
- [The OpenAI-compatible API](#the-openai-compatible-api)
- [How it works](#how-it-works)
- [Speed](#speed)
- [Options](#options)
- [Current limits](#current-limits)

## What it is

The Formic models are open models compressed with **Lumen**, Ulycorp's quantization method. A compressed model is several
times smaller than the original, which is what lets it fit on a consumer graphics card.

Formic Nest is the program that runs those compressed weights. It reads them directly on the graphics card, without ever
inflating them back to full size, and it decides by itself where each part of the model should live (graphics card, system
memory or disk) according to the machine it runs on.

It is one command line, `formic`:

```bash
formic serve      # an OpenAI-compatible server on your machine
formic chat       # or talk to the model in the terminal
```

## Models

| Model | Based on | Download | Quality, measured | Status |
|---|---|---|---|---|
| [`formic-v2-flash`](https://huggingface.co/Ulycorp/Formic-V2-Flash) | Qwen4-35B-A3B (mixture of experts, about 3 billion active parameters per token), text and images | 24.6 GB (14 GB core) | GPQA Diamond **86.9 %** (original: 86.9 %), MMMU-Pro **77.0 %** (original: 76 %) | default |
| `formic-v1` | Qwen3.8-27B (dense), text and images | 9.97 GB | KL divergence 0.0596 from the original | available |
| `formic-v1.5` | Inkling 2 Mini (mixture of experts), text and images | 8.86 GB | KL divergence 0.0584 from the original | experimental |
| [`formic-muse-1.5`](https://huggingface.co/Ulycorp/Formic-Muse-1.5) | Muse Glimmer 1.5 30B (dense), text and images | 16.0 GB (12.9 GB of text weights) | KL divergence 0.019 from the original | experimental |
| [`formic-muse-1.5-mini`](https://huggingface.co/Ulycorp/Formic-Muse-1.5-Mini) | the same model, smaller and faster on small cards | 12.1 GB (8.9 GB of text weights) | KL divergence 0.079 from the original | experimental |

GPQA Diamond: 198 questions, 2 passes, reasoning `xhigh`. MMMU-Pro: 10 options, 500 random questions, reasoning `xhigh`
(the score of the original is the one published by Artificial Analysis, on 1,730 questions).

**Formic V2 Flash: a 14 GB core, a 24.6 GB download.** The core (13.6 GB) is the compressed model itself. The rest of the
download is the n-gram memory table it looks words up in (10.2 GB) and, for 0.7 GB, the draft-token block, the image part
and the tokenizer files. Plan for the full 24.6 GB, plus the cache built on your machine (see [Requirements](#requirements)).

> **Published on Hugging Face: [Formic V2 Flash](https://huggingface.co/Ulycorp/Formic-V2-Flash),
> [Formic Muse 1.5](https://huggingface.co/Ulycorp/Formic-Muse-1.5) and [Formic Muse 1.5 Mini](https://huggingface.co/Ulycorp/Formic-Muse-1.5-Mini).**
> `formic pull` and the first `formic serve` download them from there. Formic V1 and V1.5 are not published yet: for them these commands
> answer that the repository was not found.

**Formic Muse 1.5 or Mini.** With 16 GB of graphics memory or more, take `formic-muse-1.5`: it is the closest to the original
and is entirely on the card. With 12 GB, the Mini is entirely on the card with 131,072 tokens of context; `formic-muse-1.5`
runs there too, but some of its matrices stay in the memory of the computer, cross to the card at each pass, and the processor
computes a part of them. The share left out follows the length of the conversation. Measured with `formic serve --ctx 131072`
on an RTX 3060 (12 GB, Windows, PCIe 3.0, Ryzen 9 5900X), one conversation at a time:

| | Muse 1.5 Mini | Muse 1.5 |
|---|---|---|
| Writing, short conversation | 83.8 tokens/s \* | up to 37 tokens/s |
| Writing, four ordinary answers of 400 tokens, average | 55 tokens/s | 22 tokens/s |
| Writing, about 90,000 tokens of context | 53 to 68 tokens/s | 27 to 32 tokens/s |
| Reading a prompt | 804 tokens/s \* | 758 tokens/s |

\* the full speed test of the Uly app: 10 questions and a long message.

Writing speed depends on the text: code and repeated passages are faster, because more draft tokens are kept.

**Which model on which card.** Writing speed in tokens/s, one conversation, short context. The engine places the model by itself
for the memory of the card; what does not fit stays in the memory of the computer.

| Graphics memory | V2 Flash | V1.5 | Muse 1.5 Mini | Muse 1.5 |
|---|---|---|---|---|
| 8 GB | 44 (RTX 3060 Ti) | 44 * | 22 * | |
| 10 GB | 45 (RTX 3080) | 52 * | 44 * | |
| 12 GB (RTX 3060) | 43 to 53 | 73 | 84 | 37 |
| 24 GB (RTX 3090) | 124 to 137 | | | |
| 32 GB (RTX 5090) | up to 290 | | | |

\* measured on an RTX 3060 held to that memory with `--vram-gb` (PCIe 3.0). An empty cell was not measured on such a card.

## Requirements

| | Minimum | Recommended |
|---|---|---|
| Graphics card | NVIDIA RTX 20 or later, 8 GB (12 GB for Muse 1.5) | **NVIDIA, 24 GB or more** (RTX 3090 / 4090 / 5090, A5000...) |
| Driver | a recent NVIDIA driver (tested: 576, 580 and 595) | |
| System | Linux x86-64 (glibc 2.28 or later), or 64-bit Windows (directly, or through WSL 2) | |
| Processor | x86-64 with AVX2 and FMA | |
| System memory | 16 GB | 32 GB or more |
| Free disk | 25 GB (V1, V1.5), 80 GB (V2 Flash) | 100 GB (V2 Flash) |
| Software | Python 3.11 or later, `g++` 9 or later (to build the engine core; not needed with the Windows package) | |

**Generations of cards.** The engine chooses its kernels for the card it finds: RTX 30, 40 and 50 cards run the same ones. RTX 20
cards have Tensor Cores without the bf16 format, so the same values go through them in another one (fp16): same quality, close
speed. That path was checked on an RTX 3060 made to play an RTX 20, not yet on a real one. The GTX cards have no Tensor Cores:
V2 Flash and V1.5 can run on them but read prompts slowly, and Muse 1.5 refuses to start.

No CUDA toolkit is needed: the GPU kernels are compiled for your card when a model loads, with the NVRTC library that
`pip` installs. Without an NVIDIA card the engine can run on the processor, which works but is very slow.

**macOS (Apple Silicon).** The engine also runs on Mac: it uses the GPU of the Apple chip (Metal), with the same commands.
You need an Apple Silicon Mac (M1 or later), macOS, Python 3.11 or later and the Xcode command-line tools (to build the
engine core). Intel Macs are not supported.

## Installation

On Windows, in PowerShell, with [Python](https://www.python.org/downloads/) 3.11 or later and the NVIDIA driver (no WSL, no
compiler):

```powershell
py -m venv formic
formic\Scripts\activate
pip install https://github.com/Ulycorp/Formic-Nest/releases/download/v0.5.8/formic_nest-0.5.8-py3-none-win_amd64.whl

formic doctor             # checks your card, driver, memory and disk
```

The Windows package is still version 0.5.8: it does not read Formic Muse 1.5. To use version 0.6.0 on Windows, install it inside WSL 2 as below
until its package is published.

If PowerShell refuses to run `activate`, call the command by its path instead: `formic\Scripts\formic.exe doctor`.

On Linux, or inside WSL 2 on Windows:

```bash
sudo apt install -y g++ python3-venv git          # if you do not have them

git clone https://github.com/Ulycorp/Formic-Nest.git
cd Formic-Nest
python3 -m venv .venv && source .venv/bin/activate

sh native/build.sh        # compiles the engine core (about a minute)
pip install -e .          # installs the `formic` command and its dependencies

formic doctor             # checks your card, driver, memory and disk
```

On a Mac (Apple Silicon):

```bash
xcode-select --install                            # the compiler, once (if you do not have it)
brew install python@3.12 git                      # Python 3.11 or later (Homebrew: https://brew.sh)

git clone https://github.com/Ulycorp/Formic-Nest.git
cd Formic-Nest
python3.12 -m venv .venv && source .venv/bin/activate

sh native/build_mac.sh    # compiles the engine core with its Metal backend
pip install -e .          # installs the `formic` command and its dependencies

formic doctor             # checks the chip, its GPU, memory and disk
```

After a `git pull`, run `sh native/build_mac.sh` again.

> **On a Mac, prefer version 0.5.8 for now:** run `git checkout v0.5.8` before the build. The Metal code of version 0.6.0 was generated again and
> has not been compiled or run on a Mac yet. Formic Muse 1.5 needs an NVIDIA card.

`formic doctor` tells you whether everything is in place and what to expect from your machine.

**Docker or a rented GPU server** work the same way: any Ubuntu image with access to the card. Give the container at least
150 GB of disk for Formic V2 Flash.

## Using it

### 1. Get a model

```bash
formic pull formic-v2-flash     # download, check and prepare it (once)
```

The preparation builds a cache adapted to your card. It happens once and takes from a few minutes to about 40, depending on
the processor and the disk. Everything is stored under `~/.cache/formic`; set `FORMIC_HOME` to use another disk.

### 2. Tune the engine to your machine (recommended)

```bash
formic tune                     # 5 to 20 minutes, once
```

`tune` measures on your own hardware the settings that are the fastest, checks that they give the same answers, and saves
them. `serve`, `chat` and `run` then apply them automatically. It writes and reads varied texts, as the server does; give it
the `--ctx` you serve with. After an update of the engine, `formic serve` tells you when the settings come from an older
version: `formic tune --force` measures them again.

### 3. Use it

```bash
formic serve                    # OpenAI-compatible API on http://127.0.0.1:8000/v1
formic chat                     # chat in the terminal
formic run "Explain RAID 5."    # one answer, then exit
formic bench                    # writing and reading speed on your machine
formic bench --long             # the same, then the speeds as the context fills up
```

### Choosing and switching models

```bash
formic list                     # the models: installed or not, which one is the default
formic pull formic-v1           # install another one
formic use formic-v1            # make it the default
formic serve formic-v1.5        # or serve another one for this run only
formic show formic-v1           # details: repository, sizes on disk, paths
formic rm formic-v1             # delete it (--cache-only: only its cache)
```

While a server runs, a request whose `"model"` field names another installed model switches the server to it (about a
minute). `formic serve --no-switch` keeps it on one model.

## The OpenAI-compatible API

Point any OpenAI-compatible client at your machine:

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8000/v1` |
| API key | any text (none is required unless you set one) |
| Model | `formic-v2-flash` |

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "formic-v2-flash", "messages": [{"role": "user", "content": "Hello!"}]}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
reply = client.chat.completions.create(model="formic-v2-flash",
                                       messages=[{"role": "user", "content": "Hello!"}])
print(reply.choices[0].message.content)
```

Most agents and tools also read the `OPENAI_BASE_URL` and `OPENAI_API_KEY` environment variables.

Served: `POST /v1/chat/completions` (streaming or not, tool calls, reasoning effort, images and PDF documents),
`GET /v1/models`, `GET /health`. The server runs one generation at a time and queues the others; it keeps checkpoints of
the conversation, so an agent that sends its growing history only pays for the new tokens. Details in
[`docs/API.md`](docs/API.md).

**To reach the server from another machine**, open it on the network and always set a key:

```bash
formic serve --host 0.0.0.0 --api-key choose-a-long-secret
```

## How it works

A large model is mostly a very large table of numbers, and a graphics card has a limited amount of fast memory. Formic Nest
deals with both.

- **Compressed weights stay compressed.** The engine decodes them on the card while it computes, or keeps them in a compact
  fixed-width form when there is room. It never rebuilds the full-size model.
- **It places the model for your machine.** Formic V2 Flash is a *mixture of experts*: each layer has 256 small networks,
  and only 8 are used for a given token. On a card too small for all of them, the most used experts stay on the card, the
  others wait in system memory, and a **cache on the card** keeps those the current text actually needs.
- **Draft tokens make writing faster.** A small block of the model guesses the next token. A guess is kept only if the
  model would have written that token anyway, so the answer is the same with or without drafts.
- **Exact by construction.** The GPU computation reproduces a reference computation on the processor bit for bit, which the
  tests check. The one exception is the reading of prompts by Formic V2 Flash, done on the Tensor Cores as in every inference
  engine: very close to the exact computation, not bit-identical. `--exact-read` makes it exact (slower).

## Speed

Formic V2 Flash, writing speed with the default settings (random sampling, draft tokens on), one request at a time.

**RTX 3090 (24 GB): 124 tokens/s with a 155,000-token context** (`--side-ctx 0`), and it stays above 100 tokens/s on very
long answers:

| Length of the answer | Writing |
|---|---|
| Short (under 2,000 tokens) | 124 tokens/s |
| Medium (2,000 to 8,000 tokens) | 115 tokens/s |
| Long (8,000 to 20,000 tokens) | 112 tokens/s |
| Very long (over 20,000 tokens) | 104 tokens/s |

**RTX 5090 (32 GB): up to 290 tokens/s.**

On 12 and 16 GB cards the engine keeps part of the experts in system memory. With an RTX 3090 **limited** to that much
memory, writing reached 92 to 106 tokens/s at 12 GB and 106 to 122 at 16 GB.

**RTX 3060 (12 GB), a Windows PC with 32 GB of RAM and PCIe 3.0**, `formic serve --ctx 131072` (version 0.5.7, after
`formic tune`), measured from a client with varied questions and documents:

| Tokens in the conversation | Reading a new document | Writing |
|---|---|---|
| A short question, just after the start | under a second | 39 to 55 tokens/s (median 43) |
| A short question, later (`--ctx 163840`) | under a second | 49 to 70 tokens/s (median 53) |
| 1,500 | 480 tokens/s | 51 to 57 tokens/s |
| 10,000 | 720 tokens/s | 50 to 52 tokens/s |
| 34,000 | 870 tokens/s | 47 to 51 tokens/s |
| 67,000 | 890 tokens/s | 44 to 50 tokens/s |
| 103,000 | 880 tokens/s | 39 to 42 tokens/s |
| 120,000 | 860 tokens/s | 35 to 41 tokens/s |

A follow-up question only reads what is new: its answer starts after 1 to 3 seconds. The first answers after a start are the
slowest: part of the model is a 20 GB table read from the disk (here a SATA SSD), then kept in the free memory. With
`--ctx 163840` the same PC read a document of 140,000 tokens at 650 tokens/s and wrote 33 to 35 tokens/s. Beyond, prompts are
read much more slowly, and the engine says so when it starts. Run `formic bench --long` to get the figures of your own
machine.

Prompts are read by blocks of 1,024 tokens (fewer when a large context leaves little room on the card) on the Tensor Cores
(NVIDIA cuBLAS for the dense products); when experts live in
system memory the blocks go through the model layer by layer, so that each of these experts crosses the bus once per 4,096
tokens instead of once per block. The reading is very close to the exact one, not bit-identical: over 64 positions after
prompts of 2,000 and 8,000 tokens, the next-token distributions differ from the exact reading by a KL divergence of 0.005 on
average and agree on the most likely token 97 to 98 % of the time, as with the Tensor-Core reading of 0.4.0. `--exact-read`
reads prompts bit-identically (slower).

## Options

| Option | Effect |
|---|---|
| `--ctx N` | Context size in tokens (`65536` or `64k`). Default `auto`. A larger context leaves less room on the card for the experts. |
| `--exact-read` | V2 Flash: read prompts with the exact products, bit-identical to the reference (slower; by default they are read on the Tensor Cores). |
| `--experts auto\|8\|12` | V2 Flash: experts per token. `auto` (default): 12 when the card holds every expert (better on function calling, a few % slower), else the model's 8. |
| `--parallel N\|auto\|off` | V2 Flash, `serve`: requests decoded at the same time, each in its own conversation state. |
| `--slots N`, `--slot-ctx N` | V2 Flash, `serve`: conversations kept on the card at once, and the context of each extra one. |
| `--park-gb N`, `--park-dir DIR` | V2 Flash, `serve`: system memory (then a directory) for the conversations waiting for a place on the card, so they are not read again. |
| `--think-guard on\|off`, `--think-budget TOKENS` | V2 Flash: a reasoning that goes in circles is closed, and so is one about to reach the output limit, while there is room left to answer (`on` by default; a healthy reasoning is not changed). `--think-budget` sets the longest reasoning of every request (default: 16,384 tokens when it has tools, else none). |
| `--host`, `--port`, `--api-key` | `serve`: where to listen, and the key required from clients. |
| `--gpu N` | Use GPU number N (one server uses one GPU; see `docs/API.md` for several). |
| `--vram-gb N` | Limit the graphics memory the model may use. |
| `--cpu` | Run on the processor. |
| `--no-mtp` | Turn the draft tokens off (slower, same answers). |
| `--drafter` | V2 Flash, experimental: use a DFlash2 drafter instead of the built-in draft block. Slower on the cards measured so far. |
| `-v` | Show the engine's log. |

Problems and their fixes: [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md).

## Current limits

- Formic V1 and V1.5 are not published yet (see [Models](#models)).
- Formic Muse 1.5 needs an NVIDIA RTX card (RTX 20 or later). It answers one request at a time; the others wait.
- Formic V2 Flash does not yet serve `logprobs`, repetition / presence / frequency penalties, `logit_bias`, JSON-constrained
  output, video or audio. Such a request is refused with a clear message.
- On Windows, the engine runs directly or through WSL 2 (tested directly on one PC, an RTX 3060). On macOS, Apple Silicon only.

## Licence

The engine is released under the Apache License 2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Model weights are
distributed separately under their own terms, given on each model's page: Formic V2 Flash derives from Qwen4-35B-A3B and
Formic V1 from Qwen3.8-27B (both Apache 2.0); Formic V1.5 derives from Inkling 2 Mini; Formic Muse 1.5
derives from Muse Glimmer 1.5 30B. The optional DFlash2 drafter is a
third-party model by RadixArk (Apache 2.0). NVRTC is installed by `pip` under NVIDIA's licence and is not redistributed
here.

Formic is developed by [Ulycorp](https://ulycorp.com).
