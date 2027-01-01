# The `formic serve` API

`formic serve` speaks the OpenAI chat-completions protocol: any client that lets you set a base URL works
(OpenAI SDKs, LangChain, LiteLLM, Open WebUI, coding agents...). Base URL: `http://127.0.0.1:8000/v1`.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Answer a conversation (JSON, or Server-Sent Events with `"stream": true`). |
| `GET /v1/models` | The models ready on this machine: the loaded one first, with its context size (`context_length`, `max_model_len`, `meta.n_ctx`) and `"loaded": true`; then the others (`"loaded": false`). |
| `GET /health` | `status` (`ok`, `loading` during a switch), the loaded `model`, the requests in progress, and the engine's plan and counters. |

With `--api-key KEY` (or the `FORMIC_API_KEY` variable) every route needs `Authorization: Bearer KEY`.

## Choosing the model

The `"model"` field of a request selects the model:

| `"model"` | What happens |
|---|---|
| the loaded model (`formic-v2-flash`, or a short name such as `v2`) | served at once |
| another installed model (`formic-v1`, `formic-v1.5`, `v1`...) | the requests in progress finish, the server unloads the loaded model and loads this one (about a minute, more on a small card), then answers. Requests that arrive meanwhile wait. The model stays loaded afterwards |
| a model that is not installed | `404`, error code `model_not_found`, with the `formic pull` command to run |
| a name the server does not know (`gpt-4o`, `default`), or no name | the loaded model |

With `formic serve --no-switch` a request for another model gets `400` (`model_not_available`). One model is loaded at a time:
a client that alternates between two models makes the server switch back and forth, which costs a load each time.

## Request fields

| Field | Notes |
|---|---|
| `messages` | Roles `system`, `developer`, `user`, `assistant`, `tool`. Content is a string or OpenAI content parts. |
| `max_tokens` / `max_completion_tokens` | Reasoning included. Default: up to the end of the context. |
| `temperature`, `top_p`, `top_k`, `min_p`, `seed` | Defaults are the model's: temperature 1.0, top-p 0.95, top-k 20. `temperature: 0` is greedy. A given seed gives the same answer on the same machine and settings. |
| `reasoning_effort` (or `reasoning: {"effort": ...}`) | `off`, `low`, `high` (default), `xhigh`. The reasoning comes back in `reasoning_content`, the answer in `content`. |
| `thinking_budget` | V2 Flash: longest reasoning in tokens; it is then closed at the end of a sentence and the answer is written. `0`: no budget. Default: `--think-budget`. Also read: `thinking: {"budget_tokens": N}`, `reasoning: {"max_tokens": N}`. |
| `stream`, `stream_options.include_usage` | SSE chunks; while a long prompt is being read the stream carries empty chunks with the reading progress, so clients do not time out. |
| `tools`, `tool_choice` | Function calling. Calls come back in `tool_calls` (arguments as a JSON string), streamed as they are written. |
| `stop` | Stop strings. |

Images and documents go in the user message as content parts:

```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,...."}},
  {"type": "file", "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,...."}},
  {"type": "text", "text": "Summarize the report and describe the chart."}]}
```

PDF pages with text are read as text; scanned pages are read as images. The vision tower runs on the CPU: an image takes
from a few seconds to a minute, depending on its size and on the processor (measured: 3 to 30 seconds on a 54-thread server).

Refused with an explicit error by Formic V2 Flash (not served for this model yet): `logprobs` / `top_logprobs`, `repetition_penalty`,
non-zero `presence_penalty` / `frequency_penalty`, `logit_bias`, `response_format` of type `json_object` or `json_schema`,
video and audio parts. Neutral values (`0`, `{}`, `{"type": "text"}`) are accepted.

## Response extras

Besides the OpenAI fields, responses carry `usage.prompt_tokens_details.cached_tokens` (tokens of the prompt that were not
read again) and `formic_stats` (reading and writing times, tokens per second, how the prefix was reused; `reasoning`: its length in tokens and what closed
it: `model`, or the guard: `announcements`, `repetition`, `repeated sentences`, `limit`, `budget`).

## Long conversations and agents

The server keeps the state of the conversation it is serving. A request whose messages extend the previous ones only reads
the new tokens; a history edited in the middle restarts from the nearest checkpoint before the change (one every 2 048
tokens; every 4 096 far from the end of a long prompt when experts are kept in system memory). A different, shorter
conversation arriving in between (a title, a sub-agent) is served in a second, smaller slot (`--side-ctx`), so the main one
is not thrown away. When the context asked for sends experts to system memory, that slot is not set aside (its room holds
experts instead) unless `--side-ctx` or `--slots` asks for it: the other conversation waits in system memory.

Several agents on one server (Formic V2 Flash). The GPU holds a few conversations at once: the main one and `--slots N` - 1
smaller ones (`--slot-ctx` tokens each; default `--slots 2`). When more conversations take turns, the one that has waited the
longest is *parked*: its whole state goes to host memory (about 27 KB per token, plus 67 MB) and comes back in a fraction of
a second when the conversation continues, with the same answer it would have had without leaving the GPU. Nothing is read
again. `--park-gb` sets the host memory for parked conversations (default: a quarter of the free memory, at most 32 GB; 0
turns parking off); with `--park-dir DIR` the oldest ones go to disk instead of being forgotten (a forgotten conversation is
read again from its start when it comes back, as without parking).

One server serves one generation at a time; other requests wait in a queue.

## Several GPUs

Start one server per GPU and put the dispatcher in front; it keeps each conversation on the same server:

```bash
formic serve --gpu 0 --port 18001 &
formic serve --gpu 1 --port 18002 &
python -m formic.router --backends http://127.0.0.1:18001,http://127.0.0.1:18002 --port 8000
```

Clients that send an `X-Session-Id` header are pinned by it; otherwise by the first two messages of the conversation.

## Environment variables

| Variable | Effect |
|---|---|
| `FORMIC_HOME` | Where models, caches and machine profiles are stored (default `~/.cache/formic`). |
| `FORMIC_MODEL` | Default model of the commands (overrides `formic use`). |
| `FORMIC_REPO_<MODEL>` | Download a catalog model from another Hugging Face repository, e.g. `FORMIC_REPO_FORMIC_V1_5=org/name`. |
| `FORMIC_API_KEY` | API key of `formic serve`. |
| `HF_TOKEN` | Hugging Face token, for a repository that needs one. |
| `FORMIC_FX_CACHE=0` | Do not keep the fixed-width views on disk: up to 16 GB less cache, a longer load at each start. Already the default on Windows, where reading these 21,000 small files back was slower than making them again (RTX 3060: 284 s against 67); `1` turns them on. |
| `CUDA_VISIBLE_DEVICES` | Standard NVIDIA selection of the visible GPUs (`--gpu N` sets it). |
