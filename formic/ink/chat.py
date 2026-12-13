"""Tokenizer and chat template of an Inkling package (aux.tokenizer.json, aux.chat_template.jinja), as transformers
renders them (`apply_chat_template`: jinja2 sandbox, trim_blocks / lstrip_blocks, raise_exception)."""
import json, os


class InkChat:
    def __init__(self, pkg_dir):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(os.path.join(pkg_dir, "aux.tokenizer.json"))
        self.template_src = open(os.path.join(pkg_dir, "aux.chat_template.jinja"), encoding="utf-8").read()
        gen = json.load(open(os.path.join(pkg_dir, "aux.generation_config.json")))
        eos = gen.get("eos_token_id", 200006)
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self._tmpl = None

    def template(self):
        if self._tmpl is None:
            from jinja2 import nodes
            from jinja2.ext import Extension
            from jinja2.sandbox import ImmutableSandboxedEnvironment

            class Generation(Extension):          # transformers' {% generation %} marks assistant spans; rendering = body
                tags = {"generation"}

                def parse(self, parser):
                    lineno = next(parser.stream).lineno
                    body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
                    return nodes.Scope(body).set_lineno(lineno)

            def raise_exception(msg):
                raise ValueError(msg)
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", Generation])
            env.globals["raise_exception"] = raise_exception
            env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, separators=None, sort_keys=False: json.dumps(
                x, indent=indent, ensure_ascii=ensure_ascii, separators=separators, sort_keys=sort_keys)
            self._tmpl = env.from_string(self.template_src)
        return self._tmpl

    def render(self, messages, add_generation_prompt=True, **kw):
        return self.template().render(messages=messages, add_generation_prompt=add_generation_prompt, **kw)

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special_tokens=False):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def prompt_ids(self, messages, **kw):
        return self.encode(self.render(messages, **kw))
