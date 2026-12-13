"""Agent loop on formic.api.Engine (W1): the model calls tools, Python handlers answer, the conversation goes on until the model
answers without calling a tool (or max_steps).

    from formic.api import Engine, Sampling
    from formic.api.agent import run_agent
    out = run_agent(eng, [{"role": "user", "content": "Météo à Lyon ?"}], TOOLS, {"get_weather": lambda city: {"temp_c": 12}},
                    sampling=Sampling(temperature=0.7, top_p=0.9, seed=1))

Messages follow the OpenAI shape, with tool-call arguments as parsed objects (both templates require a mapping):
assistant {"role": "assistant", "content", "reasoning_content", "tool_calls": [{"id", "type": "function", "function": {"name",
"arguments": {...}}}]} then one {"role": "tool", "tool_call_id", "name", "content"} per call."""
import json
from .types import Request, Sampling


def assistant_message(done):
    """'done' event data -> the assistant message to append to the conversation"""
    msg = {"role": "assistant", "content": done["text"]}
    if done.get("reasoning"):
        msg["reasoning_content"] = done["reasoning"]
    calls = [c for c in done.get("tool_calls", []) if c.get("valid") or (c.get("name") and isinstance(c.get("arguments"), dict))]
    if calls:
        # no message "name": in the Inkling template it would also prefix the text parts, which the model never generates
        msg["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
    return msg


def run_tool(handlers, call):
    """-> content string of the tool message (errors are reported to the model, never raised)"""
    if not call.get("valid"):
        return json.dumps({"error": call.get("error") or "invalid call"}, ensure_ascii=False)
    fn = handlers.get(call["name"])
    if fn is None:
        return json.dumps({"error": f"unknown tool {call['name']}"}, ensure_ascii=False)
    try:
        r = fn(**call["arguments"])
    except Exception as ex:
        return json.dumps({"error": f"{type(ex).__name__}: {ex}"}, ensure_ascii=False)
    return r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)


def run_agent(eng, messages, tools, handlers, sampling=None, max_steps=6, max_tokens=512, on_event=None, **req_kw):
    """Run the tool loop. Returns dict(messages, steps, calls, final, finish). on_event(step, event) sees every streamed event."""
    msgs = list(messages); steps = []; all_calls = []
    samp = sampling or Sampling()
    fin = None
    for step in range(max_steps):
        req = Request(messages=list(msgs), tools=tools, sampling=samp, max_tokens=max_tokens, **req_kw)
        st = eng.submit(req)
        for ev in st:
            if on_event:
                on_event(step, ev)
        fin = st.final
        if fin.kind == "error":
            return dict(messages=msgs, steps=steps, calls=all_calls, final=None, finish="error", error=fin.data)
        d = fin.data
        calls = d.get("tool_calls", [])
        steps.append(dict(finish=d["finish"], calls=calls, text=d["text"], tokens=len(d["token_ids"]), token_ids=list(d["token_ids"])))
        all_calls += calls
        msgs.append(assistant_message(d))
        if not calls:
            return dict(messages=msgs, steps=steps, calls=all_calls, final=d["text"], finish=d["finish"])
        for c in calls:
            msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c.get("name") or "", "content": run_tool(handlers, c)})
        # later steps continue the session's generator (seed only for the first request)
        if samp.seed is not None:
            samp = Sampling(**{**samp.__dict__, "seed": None})
    return dict(messages=msgs, steps=steps, calls=all_calls, final=fin.data["text"] if fin else None, finish="max_steps")
