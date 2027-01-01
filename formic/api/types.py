"""Types of the frozen engine API (W0, docs/API_MOTEUR.md): requests, sampling parameters, events.

Everything here is plain data (dataclasses), shared by every backend (F1 / Inkling, cuda / cpu, later metal) and by every client
(CLI, server, tests). Field names follow the OpenAI chat API where one exists."""
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

API_VERSION = 1          # Python API version (bumped on any incompatible change of these types or of Engine)


@dataclass
class Sampling:
    """Sampling parameters. None = the package default (aux.generation_config.json) where the model has one.
    temperature 0 (or greedy=True) = argmax decoding."""
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    seed: Optional[int] = None
    greedy: Optional[bool] = None
    # logits processor (W2, docs/CRITERES_INKLING.md addendum E: bias -> repetition -> presence/frequency -> mask, float32)
    repetition_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    logit_bias: Optional[Dict[int, float]] = None
    allowed_token_ids: Optional[List[int]] = None
    banned_token_ids: Optional[List[int]] = None
    logprobs: bool = False
    top_logprobs: int = 0
    # R5: acceptance of sampled speculative drafts. None / "reject" = the model's default (F1: exact rejection sampling, exact in
    # law only; Inkling: draw then compare); "compare" = draw each verified row's token as the loop without speculation would and
    # keep the drafts it equals (same tokens as without speculation at equal seed). F1 option, OFF by default.
    sampling_spec: Optional[str] = None

    def processor_active(self):
        return bool(self.repetition_penalty not in (None, 1.0) or self.presence_penalty or self.frequency_penalty
                    or self.logit_bias or self.allowed_token_ids is not None or self.banned_token_ids)


@dataclass
class Request:
    """One generation. Either `messages` (rendered with the package's chat template) or `prompt_ids` (raw token ids, e.g. synthetic
    packages without tokenizer) must be given."""
    messages: Optional[List[Dict[str, Any]]] = None
    prompt_ids: Optional[List[int]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Any = None                       # None / "auto" / "none" / "required" / {"type":"function","function":{"name":..}}
    sampling: Sampling = field(default_factory=Sampling)
    max_tokens: int = 512
    stop: Optional[List[str]] = None              # stop strings (the matched string is not returned)
    stop_token_ids: Optional[List[int]] = None    # extra stop tokens (on top of the template's end tokens)
    reasoning: Optional[str] = None               # None = template default; "off" or an effort: "low" | "medium" | "high" | "xhigh" (model-specific names accepted)
    thinking_budget: Optional[int] = None         # longest reasoning in tokens (Formic V2 Flash): it is then closed and the answer written; None: the server's, 0: none
    speculation: str = "auto"                     # "auto" (backend's choice), "off", or a drafter: F1 "lookup" | "mtp"; Inkling "ngram" | "dspark"
    response_format: Optional[Dict[str, Any]] = None   # {"type": "json_object"} or {"type": "json_schema", "json_schema": {...}} (W2)
    constrain_tools: bool = False                 # W2: tool-call arguments decoded under the tools' JSON schemas (masked tokens)
    image_max_pixels: Optional[int] = None
    template_kwargs: Optional[Dict[str, Any]] = None  # extra chat-template variables (advanced; e.g. F1 enable_thinking), applied last
    session: Optional[str] = None                 # conversation slot (prefix reuse); None = the engine's default session
    request_id: Optional[str] = None              # set by Engine.submit


@dataclass
class Event:
    """Streamed event. kind:
      "token"     : one emitted token (token_ids = [id]); every token the model produced, in order (raw stream)
      "text"      : text of the answer (channel "content") or of the reasoning (channel "reasoning"); token_ids = the tokens it came from
      "tool_call" : a complete, parsed tool call (W1): data = {"id", "name", "arguments", "valid", "error"}
      "done"      : last event: data = {"finish", "text", "reasoning", "tool_calls", "token_ids", "usage", "stats"}
      "error"     : the request failed: data = {"message", "type"}"""
    kind: str
    text: str = ""
    channel: str = "content"
    token_ids: List[int] = field(default_factory=list)
    data: Dict[str, Any] = field(default_factory=dict)
    logprobs: Optional[List[Dict[str, Any]]] = None

    def to_dict(self):
        return asdict(self)


class EngineError(RuntimeError):
    """Error reported to the client (bad request, context exceeded, unsupported option...). typ follows OpenAI error types."""

    def __init__(self, message, typ="invalid_request_error", code=None):
        super().__init__(message); self.typ = typ; self.code = code
