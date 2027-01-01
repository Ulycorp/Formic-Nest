"""Local model store of the `formic` command: which models exist, where they live, how they get there, how they are made ready.

Three models are known by name: formic-v2-flash (Qwen4-35B-A3B), formic-v1 (Qwen3.8-27B) and formic-v1.5 (Inkling 2 Mini,
experimental). A model can also be given as a Hugging Face repository (org/name) or as the directory of a package already on
disk. Everything the command downloads or builds goes under one directory, the Formic home:

    $FORMIC_HOME        default: ~/.cache/formic (Linux, macOS), %LOCALAPPDATA%\\formic (Windows)
      config.json               the default model (`formic use <model>`)
      models/<name>/package/    the package as published, checked against its SHA-256 list
      models/<name>/cache/      the execution cache built once on this machine (index, verified views of every matrix...)
      models/<name>/model.json  what is done (download, verification, cache) and from which repository
      profiles/                 machine profiles written by `formic tune`

A published repository holds tar archives and SHA256SUMS.txt; it may also hold formic.json ({"family", "archives", "sums",
"title"}), which then overrides what the engine knows of its layout. scripts/package_model.py builds that layout from a
package directory.

Nothing here runs code that comes with a model: archives are extracted with path checks, and the decoder used to prepare the
cache is the one shipped with the engine (formic/_codec).
"""
import hashlib, json, os, re, shutil, sys, tarfile, time

DEFAULT_MODEL = "formic-v2-flash"
# name -> what the command needs to know. `repo` can be overridden with FORMIC_REPO_<NAME> (upper case, - and . become _), for
# instance FORMIC_REPO_FORMIC_V1_5=org/name. default_ctx: context of `--ctx auto` on a GPU (V2 Flash computes its own);
# grow_ctx: the one taken when the context only uses the room it needs (V1.5, CUDA).
REGISTRY = {
    "formic-v2-flash": dict(
        repo="Ulycorp/Formic-V2-Flash", family="q4", title="Formic V2 Flash", base="Qwen4-35B-A3B",
        summary="Qwen4-35B-A3B (mixture of experts, 3B active) in a 14 GB core; vision, MTP",
        archives=("coeur.tar", "table_ple_4bits.tar", "annexes.tar"), sums="SHA256SUMS.txt",
        download_gb=24.6, package_gb=24.6, largest_archive_gb=13.6, cache_gb=52.0, aliases=("v2-flash", "flash", "formic-v2", "v2", "formic-v2-flash"),
        # optional DFlash2 drafter (formic.q4.dflash): `formic pull formic-v2-flash --drafter`, then `--drafter` on the commands
        drafter=dict(repo="RadixArk/Qwen4-35B-A3B-Dflash2", files=("config.json", "model.safetensors", "LICENSE", "README.md"), gb=0.79, licence="Apache-2.0")),
    "formic-v1": dict(
        repo="YnsELY/Formic-V1", family="f1", title="Formic V1", base="Qwen3.8-27B",
        summary="Qwen3.8-27B (dense, 27B) in 9.97 GB; vision, MTP",
        archives=("package.tar",), sums="SHA256SUMS.txt", default_ctx=16384,
        download_gb=9.97, package_gb=9.97, cache_gb=10.5, aliases=("v1", "f1", "formic-f1", "formic-v1")),
    "formic-v1.5": dict(
        repo="YnsELY/Formic-V1.5", family="inkling", title="Formic V1.5", base="Inkling 2 Mini", experimental=True,
        summary="Inkling 2 Mini (mixture of experts) in 8.86 GB; vision. Experimental",
        archives=("package.tar",), sums="SHA256SUMS.txt", default_ctx=16384, grow_ctx=131072,
        download_gb=8.86, package_gb=8.86, cache_gb=9.5, aliases=("v1.5", "v15", "formic-v15", "formic-v1-5", "inkling", "formic-v1.5")),
    # one package per version: the matrices in the FG format, the files of the model, the drafter (drafter/); nothing to prepare
    "formic-muse-1.5": dict(
        repo="Ulycorp/Formic-Muse-1.5", family="muse", title="Formic Muse 1.5", base="Muse Glimmer 1.5 30B", experimental=True,
        summary="Muse Glimmer 1.5 (dense, 30B) in 12.9 GB, the closest to the original; vision, DFlash2 drafter. Experimental",
        archives=("package.tar",), sums="SHA256SUMS.txt", default_ctx=131072,
        download_gb=16.0, package_gb=16.0, cache_gb=0.0, aliases=("muse", "muse-1.5", "formic-muse", "formic-muse-1.5")),
    "formic-muse-1.5-mini": dict(
        repo="Ulycorp/Formic-Muse-1.5-Mini", family="muse", title="Formic Muse 1.5 Mini", base="Muse Glimmer 1.5 30B", experimental=True,
        summary="Muse Glimmer 1.5 (dense, 30B) in 8.9 GB, the fastest on small cards; vision, DFlash2 drafter. Experimental",
        archives=("package.tar",), sums="SHA256SUMS.txt", default_ctx=131072,
        download_gb=12.1, package_gb=12.1, cache_gb=0.0, aliases=("muse-mini", "muse-1.5-mini", "formic-muse-mini", "formic-muse-1.5-mini")),
}
ALIASES = {a: n for n, i in REGISTRY.items() for a in i["aliases"]}
FAMILY_MODEL = {i["family"]: n for n, i in reversed(REGISTRY.items())}         # family of a package -> the model it is
FAMILY_TITLE = {"q4": "Formic V2 Flash", "f1": "Formic V1", "inkling": "Formic V1.5", "muse": "Formic Muse 1.5"}
PACKAGE_DIRS = ("coeur", "table_ple_4bits", "annexes")                # Formic V2 Flash; V1 and V1.5 are flat directories with aux.config.json


def detect_family(path):
    """'q4' (Formic V2 Flash: coeur/, table_ple_4bits/, annexes/), 'f1' (Formic V1) or 'inkling' (Formic V1.5) from what a
    package directory holds; None when it is not a Formic package."""
    if not path or not os.path.isdir(path): return None
    if all(os.path.isdir(os.path.join(path, d)) for d in PACKAGE_DIRS): return "q4"
    if os.path.isfile(os.path.join(path, "index.json")) and os.path.isfile(os.path.join(path, "tables.safetensors")): return "muse"
    cfg = os.path.join(path, "aux.config.json")
    if os.path.isfile(cfg):
        try: mt = str(json.load(open(cfg, encoding="utf-8")).get("model_type", ""))
        except (OSError, ValueError): return None
        if mt.startswith("inkling"): return "inkling"
        if mt.startswith("qwen3"): return "f1"
    return None


def package_model(path, family):
    """the model of the store a package directory is: its family, and for Formic Muse 1.5 the size of its matrices"""
    if family == "muse":
        try:
            ix = json.load(open(os.path.join(path, "index.json"), encoding="utf-8")); v = next(m["version"] for n, m in ix["matrices"].items() if n.endswith("down_proj.weight") and "vision" not in n)
            if ix["versions"][v]["MOTS"] < 28: return "formic-muse-1.5-mini"
        except (OSError, ValueError, KeyError, StopIteration): pass
    return FAMILY_MODEL[family]


class StoreError(RuntimeError):
    """A problem the user can act on (no disk space, no network, unknown model...): shown without a traceback."""


def home():
    h = os.environ.get("FORMIC_HOME")
    if not h:
        if sys.platform == "win32":
            h = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "formic")
        else:
            h = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "formic")
    return os.path.abspath(h)


def profiles_dir():
    return os.environ.get("FORMIC_PROFILES") or os.path.join(home(), "profiles")


def is_package(path):
    return detect_family(path) is not None


# ------------------------------------------------------------------------------------------------ default model
def config():
    try: return json.load(open(os.path.join(home(), "config.json"), encoding="utf-8"))
    except (OSError, ValueError): return {}


def save_config(**kw):
    c = config(); c.update(kw); os.makedirs(home(), exist_ok=True); p = os.path.join(home(), "config.json")
    json.dump(c, open(p + ".tmp", "w", encoding="utf-8"), indent=1); os.replace(p + ".tmp", p)


def default_model():
    """$FORMIC_MODEL, else the model chosen with `formic use`, else formic-v2-flash"""
    return os.environ.get("FORMIC_MODEL") or config().get("default_model") or DEFAULT_MODEL


def canonical(spec):
    """The store name of a model given by name, alias or repository (formic-v1, V1, org/name -> org--name); None otherwise."""
    if not spec: return None
    s = str(spec).strip(); low = s.lower()
    if low in REGISTRY: return low
    if low in ALIASES: return ALIASES[low]
    if re.fullmatch(r"[\w.\-]+/[\w.\-]+", s): return s.replace("/", "--")
    if "--" in s and os.path.isdir(os.path.join(home(), "models", s)): return s
    return None


class Model:
    """One model of the store (or a package directory given by the user)."""

    def __init__(self, name, info, package, cache, state_path=None, local=False):
        self.name = name; self.info = info; self.package = package; self.cache = cache; self.state_path = state_path; self.local = local

    @property
    def family(self): return self.state().get("family") or self.info.get("family", "q4")

    @property
    def served_as(self): return self.info.get("served_as") or self.name

    @property
    def title(self): return self.info.get("title") or self.name

    def state(self):
        try: return json.load(open(self.state_path, encoding="utf-8")) if self.state_path else {}
        except (OSError, ValueError): return {}

    def save_state(self, **kw):
        if not self.state_path: return
        s = self.state(); s.update(kw); os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        tmp = self.state_path + ".tmp"; json.dump(s, open(tmp, "w", encoding="utf-8"), indent=1); os.replace(tmp, self.state_path)

    @property
    def drafter_dir(self):
        """where the drafter of this model is kept (formic pull --drafter)"""
        return os.path.join(os.path.dirname(self.cache if self.local else self.package), "drafter")

    def has_drafter(self):
        d = self.drafter_dir
        return os.path.isfile(os.path.join(d, "config.json")) and os.path.isfile(os.path.join(d, "model.safetensors")) and bool(self.state().get("drafter_ready", self.local))

    def downloaded(self):
        f = detect_family(self.package)
        return f is not None and (f == self.family or self.local)

    def ready(self):
        return self.downloaded() and (self.local or bool(self.state().get("package_ready"))) and self.prepared()

    def prepared(self):
        """the execution cache is complete: every view was built and verified (and, for V2 Flash, the PLE table and the
        embedding rows are there)"""
        if self.family == "muse": return self.downloaded()                # read as it is
        need = [os.path.join("fv1", "fv1_report.json")] + (["ple_codes_i8.bin.json", "embed_bf16.bin"] if self.family == "q4" else [])
        if not all(os.path.exists(os.path.join(self.cache, f)) for f in need):
            return False
        if self.state().get("cache_ready"): return True
        try:
            s = json.load(open(os.path.join(self.cache, "fv1", "fv1_report.json"), encoding="utf-8")).get("_summary") or {}
        except (OSError, ValueError):
            return False
        return bool(s) and not s.get("failures") and s.get("verified") == s.get("matrices")


def resolve(spec=None, cache_dir=None):
    """Name, alias, Hugging Face repository or package directory -> Model. No spec: the default model (`formic use`)."""
    spec = (spec or default_model()).strip()
    if os.path.isdir(spec) and canonical(spec) is None:
        p = os.path.abspath(spec); fam = detect_family(p)
        if fam is None:
            raise StoreError(f"{p} is not a Formic package: a Formic V2 Flash package holds the directories {', '.join(PACKAGE_DIRS)}; "
                             f"a Formic V1 or V1.5 package holds aux.config.json and the .fe8 files")
        tag = hashlib.sha256(p.encode("utf-8")).hexdigest()[:12]
        c = os.path.abspath(cache_dir) if cache_dir else os.path.join(home(), "caches", os.path.basename(p.rstrip("/\\")) + "-" + tag)
        name = package_model(p, fam); info = dict(REGISTRY[name], served_as=name, title=f"{REGISTRY[name]['title']} (package {p})")
        return Model(os.path.basename(p.rstrip("/\\")) or "local", info, p, c, state_path=os.path.join(c, "model.json"), local=True)
    name = canonical(spec)
    if name in REGISTRY:
        info = dict(REGISTRY[name]); env = os.environ.get("FORMIC_REPO_" + re.sub(r"[-.]", "_", name.upper()))
        if env: info["repo"] = env
    elif name is not None:                                            # a repository: its formic.json, else the layout of V2 Flash
        repo = name.replace("--", "/", 1)
        info = dict(REGISTRY[DEFAULT_MODEL], repo=repo, title=repo, summary=f"https://huggingface.co/{repo}", served_as=name.split("--")[-1].lower())
        info.pop("aliases", None)
    else:
        raise StoreError(f"unknown model {spec!r}. Known models: {', '.join(REGISTRY)} (see `formic list`); a Hugging Face "
                         f"repository (org/name) or the directory of a package also work")
    d = os.path.join(home(), "models", name)
    m = Model(name, info, os.path.join(d, "package"), os.path.abspath(cache_dir) if cache_dir else os.path.join(d, "cache"), os.path.join(d, "model.json"))
    desc = m.state().get("descriptor")                                # what the repository's formic.json said at download time
    if desc: m.info.update({k: v for k, v in desc.items() if k in ("family", "archives", "sums", "title", "summary")})
    return m


def installed():
    """[(name, Model)] of the models present in the store (downloaded or partly), in catalog order."""
    root = os.path.join(home(), "models"); out = []
    if os.path.isdir(root):
        names = sorted(os.listdir(root), key=lambda n: (list(REGISTRY).index(n) if n in REGISTRY else len(REGISTRY), n))
        for n in names:
            if not os.path.isdir(os.path.join(root, n)): continue
            try: m = resolve(n)
            except StoreError: continue
            out.append((n, m))
    return out


def ready_models():
    """the models of the catalog and of the store that are downloaded and prepared, in catalog order"""
    names = list(REGISTRY) + [n for n, _ in installed() if n not in REGISTRY]
    return [m for m in (resolve(n) for n in names) if m.ready()]


def dir_bytes(path):
    tot = 0
    for r, _, fs in os.walk(path):
        for f in fs:
            try: tot += os.path.getsize(os.path.join(r, f))
            except OSError: pass
    return tot


def free_bytes(path):
    p = path
    while p and not os.path.exists(p): p = os.path.dirname(p)
    return shutil.disk_usage(p or ".").free


def _writable_dir(path):
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".formic_write_test"); open(probe, "w").close(); os.remove(probe)
    except OSError as ex:
        raise StoreError(f"cannot write in {path} ({ex.strerror or ex}). Choose another place with --cache-dir, or set FORMIC_HOME.") from None
    return path


# ------------------------------------------------------------------------------------------------ console
class Console:
    """Plain progress lines: one line rewritten in place on a terminal, a line now and then otherwise (logs, pipes)."""

    def __init__(self, stream=None, quiet=False):
        self.s = stream or sys.stderr; self.quiet = quiet; self.tty = hasattr(self.s, "isatty") and self.s.isatty(); self._last = 0.0; self._open = False

    def say(self, text=""):
        if self.quiet: return
        if self._open: self.s.write("\n"); self._open = False
        self.s.write(text + "\n"); self.s.flush()

    def progress(self, label, done, total, unit="", t0=None, force=False):
        if self.quiet: return
        now = time.time()
        if not force and now - self._last < (0.2 if self.tty else 30.0): return
        self._last = now; frac = min(1.0, done / total) if total else 0.0
        eta = ""
        if t0 and 0 < frac < 1 and now - t0 > 2: eta = f", about {fmt_time((now - t0) * (1 - frac) / frac)} left"
        n = (lambda v: f"{v:,.1f}") if unit == "GB" else (lambda v: f"{v:,.0f}")
        line = f"  {label}: {100 * frac:5.1f} %  ({n(done)} / {n(total)}{(' ' + unit) if unit else ''}{eta})" if total else f"  {label}: {n(done)}{(' ' + unit) if unit else ''}"
        if self.tty:
            self.s.write("\r" + line[:118].ljust(118)); self._open = True
        else:
            self.s.write(line + "\n")
        self.s.flush()

    def done(self):
        if self._open: self.s.write("\n"); self.s.flush(); self._open = False


def fmt_time(s):
    s = int(max(0, s))
    return f"{s} s" if s < 90 else f"{s // 60} min" if s < 5400 else f"{s / 3600:.1f} h"


# ------------------------------------------------------------------------------------------------ download
def _sha256(path, con, label):
    h = hashlib.sha256(); size = os.path.getsize(path); done = 0; t0 = time.time()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b: break
            h.update(b); done += len(b); con.progress(label, done / 1e9, size / 1e9, "GB", t0)
    con.progress(label, size / 1e9, size / 1e9, "GB", t0, force=True); con.done()
    return h.hexdigest()


def _extract(tar_path, dest, con, label):
    """Extract a published archive: regular files and directories only, never outside `dest`."""
    size = os.path.getsize(tar_path); t0 = time.time(); root = os.path.realpath(dest)
    with tarfile.open(tar_path, "r:") as tf:
        for m in tf:
            target = os.path.realpath(os.path.join(dest, m.name))
            if not (target == root or target.startswith(root + os.sep)) or not (m.isfile() or m.isdir()):
                raise StoreError(f"{os.path.basename(tar_path)}: unexpected entry {m.name!r} (only files and directories inside the package are accepted)")
            if m.isdir():
                os.makedirs(target, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with tf.extractfile(m) as src, open(target, "wb") as out: shutil.copyfileobj(src, out, 4 << 20)
            con.progress(label, tf.fileobj.tell() / 1e9, size / 1e9, "GB", t0)
    con.progress(label, size / 1e9, size / 1e9, "GB", t0, force=True); con.done()


def _cut_message(what, ex):
    """One readable line for a download that stopped (no traceback), with what to do."""
    why = " ".join(str(ex).split()) or type(ex).__name__
    why = why if len(why) <= 220 else why[:217] + "..."
    return f"{what}: {why}\n  Check the network and run the same command again: the download resumes where it stopped."


def pull(model, con=None, token=None, force=False):
    """Download, verify and unpack the package of a store model. Each archive is fetched, checked against the published
    SHA-256 list, unpacked and removed before the next one (peak disk use: the package plus its largest archive)."""
    con = con or Console()
    if model.local: return model
    if model.downloaded() and model.state().get("package_ready") and not force: return model
    info = model.info; repo = info["repo"]
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError, HfHubHTTPError, EntryNotFoundError, LocalEntryNotFoundError
    except ImportError:
        raise StoreError("the download needs the huggingface_hub package: pip install huggingface_hub") from None
    need = (info.get("package_gb", 25) + info.get("largest_archive_gb", info.get("package_gb", 25))) * 1e9     # the package, plus the archive being unpacked
    have = free_bytes(model.package)
    if have < need and not model.downloaded():
        raise StoreError(f"not enough disk space in {home()}: {have / 1e9:.0f} GB free, about {need / 1e9:.0f} GB needed to download and unpack {model.name} "
                         f"(and about {info.get('cache_gb', 52):.0f} GB more for its execution cache). Set FORMIC_HOME to a larger disk.")
    dl = os.path.join(os.path.dirname(model.package), "download"); _writable_dir(dl); _writable_dir(model.package)
    token = token or os.environ.get("HF_TOKEN") or None
    con.say(f"Downloading {model.title} ({info.get('base', repo)})\n  from https://huggingface.co/{repo}  ({info.get('download_gb', 24):.1f} GB)\n  to   {model.package}")

    def fetch(name, optional=False):
        try:
            return hf_hub_download(repo, name, local_dir=dl, token=token)
        except LocalEntryNotFoundError as ex:      # Hugging Face not reached (a kind of EntryNotFoundError: caught first)
            raise StoreError(_cut_message(f"download of {name} from {repo} failed (Hugging Face not reached)", ex)) from None
        except EntryNotFoundError:
            if optional: return None
            raise StoreError(f"https://huggingface.co/{repo} has no file {name}: the repository is not in the layout `formic` expects") from None
        except GatedRepoError:
            raise StoreError(f"https://huggingface.co/{repo} asks you to accept its conditions first: open the page, accept, then set HF_TOKEN to a token of your account") from None
        except RepositoryNotFoundError:
            raise StoreError(f"https://huggingface.co/{repo} was not found, or it is private: set HF_TOKEN to a token that can read it") from None
        except Exception as ex:          # network cut, server error, disk: hf_xet raises its own errors (RuntimeError)
            raise StoreError(_cut_message(f"download of {name} from {repo} failed", ex)) from None

    dp = fetch("formic.json", optional=True)                         # the repository may describe its own layout
    if dp:
        try: desc = json.load(open(dp, encoding="utf-8"))
        except ValueError: raise StoreError(f"formic.json of {repo} is not valid JSON") from None
        desc = {k: (tuple(v) if k == "archives" else v) for k, v in desc.items() if k in ("family", "archives", "sums", "title", "summary")}
        if desc.get("family") not in (None, "q4", "f1", "inkling", "muse"):
            raise StoreError(f"formic.json of {repo}: unknown family {desc.get('family')!r} (this version of formic knows q4, f1, inkling, muse)")
        info.update(desc); model.save_state(descriptor={k: (list(v) if isinstance(v, tuple) else v) for k, v in desc.items()}, family=info.get("family", "q4"))
    sums = {}
    for line in open(fetch(info["sums"]), encoding="utf-8"):
        p = line.split()
        if len(p) >= 2: sums[p[-1].lstrip("*")] = p[0].lower()
    st = model.state(); done = set(st.get("archives_done") or [])
    for a in info["archives"]:
        if a in done and not force: continue
        if a not in sums: raise StoreError(f"{info['sums']} of {repo} does not list {a}: the repository is not in the expected layout")
        path = fetch(a)
        got = _sha256(path, con, f"checking {a}")
        if got != sums[a]:
            os.remove(path)
            raise StoreError(f"{a}: SHA-256 {got[:16]}... does not match the published {sums[a][:16]}... The file was removed: run the command again.")
        _extract(path, model.package, con, f"unpacking {a}")
        os.remove(path); done.add(a); model.save_state(repo=repo, archives_done=sorted(done))
    shutil.rmtree(dl, ignore_errors=True)
    got = detect_family(model.package)
    if got is None: raise StoreError(f"{model.package} is not a complete Formic package after the download: the repository is not in the expected layout")
    if got != info.get("family", "q4"):
        raise StoreError(f"{repo} holds a {FAMILY_TITLE[got]} package, not {FAMILY_TITLE.get(info.get('family', 'q4'), info.get('family'))}: "
                         f"check the repository (or FORMIC_REPO_... if you set one)")
    model.save_state(repo=repo, family=got, package_ready=True, package_bytes=dir_bytes(model.package), downloaded=time.strftime("%Y-%m-%d %H:%M:%S"))
    con.say(f"  package ready ({model.state().get('package_bytes', 0) / 1e9:.1f} GB, checksums verified)")
    return model


def pull_drafter(model, con=None, token=None, force=False):
    """Download the optional DFlash2 drafter of a model (Formic V2 Flash): a small draft model of a third party (Apache-2.0)
    that proposes up to 7 tokens per pass; the model keeps only the tokens it draws itself, so the answers do not change.
    The large file is checked against the SHA-256 Hugging Face publishes for it."""
    con = con or Console(); spec = model.info.get("drafter")
    if not spec: raise StoreError(f"{model.name} has no drafter")
    if model.has_drafter() and not force: con.say(f"  drafter already there: {model.drafter_dir}"); return model.drafter_dir
    repo = os.environ.get("FORMIC_DRAFTER_REPO") or spec["repo"]
    try:
        from huggingface_hub import hf_hub_download, get_hf_file_metadata, hf_hub_url
        from huggingface_hub.utils import RepositoryNotFoundError, HfHubHTTPError, EntryNotFoundError, LocalEntryNotFoundError
    except ImportError:
        raise StoreError("the download needs the huggingface_hub package: pip install huggingface_hub") from None
    d = model.drafter_dir; _writable_dir(d); token = token or os.environ.get("HF_TOKEN") or None
    if free_bytes(d) < spec.get("gb", 1.0) * 1.2e9: raise StoreError(f"not enough disk space in {d} for the drafter ({spec.get('gb', 1.0):.1f} GB)")
    con.say(f"Downloading the DFlash2 drafter ({spec.get('licence', '?')})\n  from https://huggingface.co/{repo}  ({spec.get('gb', 1.0):.2f} GB)\n  to   {d}")
    model.save_state(drafter_ready=False)
    for f in spec["files"]:
        try:
            path = hf_hub_download(repo, f, local_dir=d, token=token)
        except LocalEntryNotFoundError as ex:
            raise StoreError(_cut_message(f"download of {f} from {repo} failed (Hugging Face not reached)", ex)) from None
        except EntryNotFoundError:
            if f in ("LICENSE", "README.md"): continue
            raise StoreError(f"https://huggingface.co/{repo} has no file {f}: not a DFlash2 drafter") from None
        except RepositoryNotFoundError:
            raise StoreError(f"https://huggingface.co/{repo} was not found") from None
        except Exception as ex:          # network cut, server error, disk: hf_xet raises its own errors (RuntimeError)
            raise StoreError(_cut_message(f"download of {f} from {repo} failed", ex)) from None
        if f.endswith(".safetensors"):
            try: want = (get_hf_file_metadata(hf_hub_url(repo, f), token=token).etag or "").strip('"').lower()
            except Exception: want = ""
            if re.fullmatch(r"[0-9a-f]{64}", want):
                got = _sha256(path, con, f"checking {f}")
                if got != want:
                    os.remove(path); raise StoreError(f"{f}: SHA-256 {got[:16]}... does not match the published {want[:16]}... The file was removed: run the command again.")
    try:
        cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
        if "DFlash2DraftModel" not in (cfg.get("architectures") or []): raise StoreError(f"{repo} is not a DFlash2 drafter (architectures: {cfg.get('architectures')})")
    except ValueError: raise StoreError(f"config.json of {repo} is not valid JSON") from None
    shutil.rmtree(os.path.join(d, ".cache"), ignore_errors=True)
    model.save_state(drafter_ready=True, drafter_repo=repo)
    con.say(f"  drafter ready: use it with --drafter (same answers, fewer passes)")
    return d


# ------------------------------------------------------------------------------------------------ execution cache
def prepare(model, con=None, threads=0, rebuild=False):
    """Build the execution cache of a model (once per machine): index and verified views of every matrix (all models), the PLE
    table at fixed width and the embedding rows (V2 Flash). Can be interrupted and run again: what is done is kept."""
    con = con or Console()
    if model.prepared() and not rebuild: return model
    from .planner import usable_cpus
    need = model.info.get("cache_gb", 52) * 1e9; have = free_bytes(model.cache); had = dir_bytes(model.cache) if os.path.isdir(model.cache) else 0
    if have + had < 0.7 * need:
        raise StoreError(f"not enough disk space for the execution cache in {model.cache}: {have / 1e9:.0f} GB free, about {need / 1e9:.0f} GB needed. "
                         f"Set FORMIC_HOME to a larger disk (the package can be moved with it).")
    threads = int(threads) if threads and int(threads) > 0 else usable_cpus()
    _writable_dir(model.cache); t0 = time.time()
    est = {"q4": "10 to 40 minutes", "f1": "5 to 20 minutes", "inkling": "5 to 20 minutes"}.get(model.family, "a few minutes")
    con.say(f"Preparing {model.name} for this machine (once; typically {est}, {threads} CPU threads)\n  cache: {model.cache}")
    state = dict(t=time.time(), label="indexing")

    def log(line):                                           # the engine reports "<step> k/n (seconds)": shown as one progress line
        line = str(line); m = re.search(r"(\d+)\s*/\s*(\d+)", line)
        if m:
            lab = "verifying the views" if "verified" in line else "decoding the PLE table" if "PLE" in line else "building the views"
            if lab != state["label"]: state.update(label=lab, t=time.time()); con.done()
            con.progress(lab, int(m.group(1)), int(m.group(2)), "", state["t"], force=True)
    if model.family == "q4":
        s = _prepare_q4(model, con, threads, rebuild, log, state)
    elif model.family == "f1":
        from .prepare import prepare as f1_prepare
        old = os.environ.get("FORMIC_NO_FK"); os.environ["FORMIC_NO_FK"] = "1"    # the FV2-K index only serves the experimental --fk
        try: s = f1_prepare(model.package, model.cache, threads=threads, rebuild=rebuild, log=log)
        finally:
            if old is None: os.environ.pop("FORMIC_NO_FK", None)
            else: os.environ["FORMIC_NO_FK"] = old
    elif model.family == "inkling":
        from .ink.prepare import prepare as ink_prepare, prepare_fk as ink_prepare_fk
        s = ink_prepare(model.package, model.cache, threads, rebuild, log=log)
        if not s.get("failures") and sys.platform != "darwin":           # index of the K segments: the 3-bit experts of the NVIDIA cards need it
            ink_prepare_fk(model.package, model.cache, threads, rebuild, log=lambda *a: None)
    else:
        raise StoreError(f"{model.name}: unknown model family {model.family!r}")
    con.done()
    if s.get("failures"):
        raise StoreError(f"{len(s['failures'])} matrices failed their verification while the cache was built (disk error?). Run `formic prepare {model.name} --rebuild`.")
    if model.family != "q4": con.say(f"  views: {s['verified']:,} matrices verified identical to the package ({fmt_time(time.time() - t0)})")
    model.save_state(cache_ready=True, cache_bytes=dir_bytes(model.cache), prepared=time.strftime("%Y-%m-%d %H:%M:%S"), prepare_seconds=round(time.time() - t0))
    con.say(f"  cache ready ({model.state().get('cache_bytes', 0) / 1e9:.1f} GB) in {fmt_time(time.time() - t0)}")
    return model


def _prepare_q4(model, con, threads, rebuild, log, state):
    from .q4.prepare import prepare as q4_prepare
    from .q4.ple_table import PleTable
    from .q4 import native as q4n
    pkg = model.package; core = os.path.join(pkg, "coeur"); cfg = os.path.join(pkg, "annexes", "modele", "config.json"); mdir = os.path.join(pkg, "annexes", "mtp")
    t0 = time.time()
    s = q4_prepare(core, model.cache, cfg, threads, rebuild, log=log, mtp_dir=mdir if os.path.isdir(mdir) else None); con.done()
    if s.get("failures"): return s
    con.say(f"  views: {s['verified']:,} matrices verified identical to the package ({fmt_time(time.time() - t0)})")
    t = PleTable(os.path.join(pkg, "table_ple_4bits"), cache_path=os.path.join(model.cache, "ple_codes_i8.bin"))
    if rebuild or not os.path.exists(t.cache_path + ".json"):
        t1 = time.time(); state.update(label="decoding the PLE table", t=t1)
        from .planner import memory
        ple_threads = max(1, min(threads, 16, int(memory()[1] / 1.5e9)))       # a shard being decoded holds about 0.7 GB: as many at once as the free memory allows
        t.build_cache(threads=ple_threads, log=log); con.done(); con.say(f"  PLE table: decoded ({fmt_time(time.time() - t1)})")
    m = q4n.Q4Model(core, model.cache, cfg, threads=threads)
    try: m.embed_cache(build=True if rebuild else None)
    finally: m.close()
    return s


def ensure(spec=None, con=None, cache_dir=None, threads=0, token=None, offline=False):
    """The model, downloaded and prepared (what `formic serve`, `chat` and `run` call first)."""
    con = con or Console(); model = resolve(spec, cache_dir)
    if not model.downloaded() or not (model.local or model.state().get("package_ready")):
        if offline: raise StoreError(f"{model.name} is not on this machine and --offline was given (download it with `formic pull {model.name}`)")
        pull(model, con, token=token)
    if not model.prepared(): prepare(model, con, threads=threads)
    return model


def remove(model, cache_only=False):
    """Delete a store model (or only its cache). Returns the bytes freed."""
    if model.local and not cache_only: raise StoreError("a package directory given by path is not removed by formic: delete it yourself")
    target = model.cache if cache_only else os.path.dirname(model.package)
    freed = dir_bytes(target) if os.path.isdir(target) else 0
    shutil.rmtree(target, ignore_errors=True)
    if cache_only: model.save_state(cache_ready=False)
    return freed
