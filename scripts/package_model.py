"""Turn a Formic package directory into the layout `formic pull` downloads from a Hugging Face repository.

    python scripts/package_model.py <package directory> <output directory> [--name formic-v1] [--title "Formic V1"]

Formic V2 Flash (coeur/, table_ple_4bits/, annexes/) gives three archives coeur.tar, table_ple_4bits.tar, annexes.tar;
Formic V1 and V1.5 (a flat directory with aux.config.json and the .fe8 files) give one package.tar with the files at its root.
The output directory then holds the archives, SHA256SUMS.txt, formic.json (family, archives, checksum file: what `formic`
reads to know the layout) and, when there is none yet, a short README.md to complete. Upload it as it is:

    hf upload <org>/<repo> <output directory> . --repo-type model

The archives are plain tar (the weights are already entropy-coded: compression would gain nothing), with sorted entries, no
owner and a fixed date, so that the same package always gives the same checksums. Nothing is changed in the package.
"""
import argparse, hashlib, json, os, sys, tarfile, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from formic.store import detect_family, FAMILY_MODEL, FAMILY_TITLE, REGISTRY      # noqa: E402

MTIME = 1796947200            # 2026-12-11 00:00 UTC: fixed date of every entry


def _add(tf, path, arcname):
    st = os.stat(path); ti = tarfile.TarInfo(arcname); ti.size = st.st_size; ti.mtime = MTIME; ti.mode = 0o644
    ti.uid = ti.gid = 0; ti.uname = ti.gname = ""
    with open(path, "rb") as f: tf.addfile(ti, f)


def _dir_entry(tf, arcname):
    ti = tarfile.TarInfo(arcname); ti.type = tarfile.DIRTYPE; ti.mtime = MTIME; ti.mode = 0o755; ti.uid = ti.gid = 0; ti.uname = ti.gname = ""
    tf.addfile(ti)


def _files(root):
    out = []
    for r, ds, fs in os.walk(root):
        ds.sort()
        for f in sorted(fs): out.append(os.path.join(r, f))
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()


def build(pkg, out, name=None, title=None, log=print):
    fam = detect_family(pkg)
    if fam is None: raise SystemExit(f"{pkg} is not a Formic package (neither coeur/ + table_ple_4bits/ + annexes/, nor aux.config.json)")
    name = name or FAMILY_MODEL[fam]; title = title or FAMILY_TITLE[fam]
    os.makedirs(out, exist_ok=True); t0 = time.time(); archives = []
    groups = [(d + ".tar", [(os.path.join(pkg, d), d)]) for d in ("coeur", "table_ple_4bits", "annexes")] if fam == "q4" else [("package.tar", [(pkg, "")])]
    for arch, roots in groups:
        path = os.path.join(out, arch); tmp = path + ".tmp"; n = 0
        with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tf:
            for root, prefix in roots:
                if prefix: _dir_entry(tf, prefix)
                for p in _files(root):
                    rel = os.path.relpath(p, root).replace(os.sep, "/")
                    if rel.startswith(".") or "/." in rel: continue          # hidden files (.cache, .git...) are not part of a package
                    _add(tf, p, f"{prefix}/{rel}" if prefix else rel); n += 1
        os.replace(tmp, path); archives.append(arch)
        log(f"{arch}: {n} files, {os.path.getsize(path) / 1e9:.2f} GB")
    sums = {a: _sha256(os.path.join(out, a)) for a in archives}
    with open(os.path.join(out, "SHA256SUMS.txt"), "w", encoding="utf-8", newline="\n") as f:
        for a in archives: f.write(f"{sums[a]}  {a}\n")
    desc = dict(format="formic-package 1", family=fam, name=name, title=title, archives=archives, sums="SHA256SUMS.txt",
                package_bytes=sum(os.path.getsize(p) for p in _files(pkg)), created=time.strftime("%Y-%m-%d"))
    json.dump(desc, open(os.path.join(out, "formic.json"), "w", encoding="utf-8"), indent=1)
    readme = os.path.join(out, "README.md")
    if not os.path.exists(readme):
        info = REGISTRY.get(name, {})
        open(readme, "w", encoding="utf-8", newline="\n").write(f"""---
license: apache-2.0
tags:
- formic
---

# {title}

{info.get('summary', title)}.

## Run it

```bash
pip install formic-nest
formic pull {name}
formic serve {name}
```

`formic serve` then answers OpenAI-compatible requests on `http://127.0.0.1:8000/v1` (model name: `{name}`).

## Files

| File | Content |
|---|---|
""" + "".join(f"| `{a}` | {os.path.getsize(os.path.join(out, a)) / 1e9:.2f} GB |\n" for a in archives) + """| `SHA256SUMS.txt` | checksums of the archives |
| `formic.json` | layout of this repository, read by `formic pull` |

The weights are in the Formic format (entropy-coded E8 lattice points, `.fe8` files): they need the Formic Nest engine and are not
readable by Transformers or llama.cpp.
""")
    log(f"{out}: {', '.join(archives)}, SHA256SUMS.txt, formic.json, README.md ({time.time() - t0:.0f} s)")
    return desc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package"); ap.add_argument("out"); ap.add_argument("--name", default=None, help="model name (default: from the package family)")
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    build(os.path.abspath(a.package), os.path.abspath(a.out), a.name, a.title)


if __name__ == "__main__":
    main()
