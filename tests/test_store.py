"""Model store of the `formic` command (formic/store.py): the catalog of three models, names and aliases, the family of a package,
download with a published SHA-256 list (and formic.json), safe unpacking, resume, removal, the publication layout of
scripts/package_model.py. The Hugging Face hub is replaced by a directory; no model and no GPU are needed."""
import hashlib, importlib.util, io, json, os, shutil, sys, tarfile
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from formic import store


def _tar(path, files, evil=None):
    with tarfile.open(path, "w") as tf:
        for name, data in files.items():
            ti = tarfile.TarInfo(name); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
        if evil:
            ti = tarfile.TarInfo(evil); ti.size = 4; tf.addfile(ti, io.BytesIO(b"oops"))


def _sha(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _sums(remote, names):
    (remote / "SHA256SUMS.txt").write_text("".join(f"{_sha(remote / f)}  {f}\n" for f in names))


V2_FILES = {"coeur.tar": {"coeur/a.fe8": b"A" * 1000, "coeur/manifest.json": b"{}"}, "table_ple_4bits.tar": {"table_ple_4bits/manifest.json": b"{}"},
            "annexes.tar": {"annexes/modele/config.json": b"{}", "annexes/mtp/x.fe8": b"B" * 10}}


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """fake repositories: remote/<org>/<repo>/<files>; hf_hub_download copies from there"""
    remote = tmp_path / "remote"; calls = []
    import huggingface_hub
    from huggingface_hub.utils import EntryNotFoundError

    def fake(repo, name, local_dir=None, token=None, **kw):
        src = remote / repo / name; calls.append((repo, name))
        if not src.exists(): raise EntryNotFoundError(f"{name} not in {repo}")
        os.makedirs(local_dir, exist_ok=True); dst = os.path.join(local_dir, name); shutil.copy(src, dst); return dst
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    monkeypatch.setenv("FORMIC_HOME", str(tmp_path / "home")); monkeypatch.delenv("FORMIC_MODEL", raising=False)
    monkeypatch.setattr(store, "free_bytes", lambda p: 10 ** 12)

    def repo(name, files):
        d = remote / name; d.mkdir(parents=True, exist_ok=True)
        for arch, content in files.items(): _tar(d / arch, content)
        _sums(d, list(files)); return d
    return repo, calls


def _flat_package(d, model_type):
    d.mkdir(parents=True, exist_ok=True); (d / "aux.config.json").write_text(json.dumps({"model_type": model_type})); (d / "w.fe8").write_bytes(b"W" * 64)
    return d


def test_catalog_names_and_families(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMIC_HOME", str(tmp_path / "home")); monkeypatch.delenv("FORMIC_MODEL", raising=False)
    assert list(store.REGISTRY) == ["formic-v2-flash", "formic-v1", "formic-v1.5", "formic-muse-1.5", "formic-muse-1.5-mini"]
    for spec, name in (("flash", "formic-v2-flash"), ("V2", "formic-v2-flash"), ("v1", "formic-v1"), ("Formic-V1", "formic-v1"), ("v1.5", "formic-v1.5"),
                       ("inkling", "formic-v1.5"), ("formic-v15", "formic-v1.5"),
                       ("muse", "formic-muse-1.5"), ("muse-mini", "formic-muse-1.5-mini")):
        assert store.resolve(spec).name == name
    assert {store.resolve(n).family for n in store.REGISTRY} == {"q4", "f1", "inkling", "muse"}
    assert store.resolve().name == "formic-v2-flash"
    store.save_config(default_model="formic-v1"); assert store.resolve().name == "formic-v1"
    m = store.resolve("org/model"); assert m.info["repo"] == "org/model" and m.name == "org--model" and m.package.startswith(str(tmp_path / "home"))
    monkeypatch.setenv("FORMIC_REPO_FORMIC_V1_5", "me/other"); assert store.resolve("v1.5").info["repo"] == "me/other"
    with pytest.raises(store.StoreError): store.resolve("no such model")
    # package directories: the family comes from what they hold
    v2 = tmp_path / "pk_v2"; [(v2 / x).mkdir(parents=True) for x in store.PACKAGE_DIRS]
    v1 = _flat_package(tmp_path / "pk_v1", "qwen3_5"); v15 = _flat_package(tmp_path / "pk_v15", "inkling2_loop")
    muse = tmp_path / "pk_muse"; muse.mkdir(); [(muse / x).write_text("{}") for x in ("index.json", "tables.safetensors")]
    for d, fam, served in ((v2, "q4", "formic-v2-flash"), (v1, "f1", "formic-v1"), (v15, "inkling", "formic-v1.5"), (muse, "muse", "formic-muse-1.5")):
        m = store.resolve(str(d)); assert m.local and m.family == fam and m.served_as == served and m.downloaded()
    with pytest.raises(store.StoreError): store.resolve(str(_flat_package(tmp_path / "pk_bad", "llama")))
    with pytest.raises(store.StoreError): store.resolve(str(tmp_path))


def test_pull_verify_unpack_resume(hub):
    repo, calls = hub; repo("org/model", V2_FILES); con = store.Console(quiet=True); m = store.resolve("org/model")
    store.pull(m, con)
    assert m.downloaded() and m.state()["package_ready"] and open(os.path.join(m.package, "coeur", "a.fe8"), "rb").read() == b"A" * 1000
    assert not os.path.exists(os.path.join(os.path.dirname(m.package), "download"))       # the archives are gone once unpacked
    n = len(calls); store.pull(m, con); assert len(calls) == n                              # nothing is fetched again
    assert [x for x, _ in store.installed()] == ["org--model"]
    assert store.remove(m) > 0 and not m.downloaded()


def test_v1_and_v15_layouts(hub, tmp_path):
    """the layout of scripts/package_model.py (one package.tar, formic.json) downloads and unpacks as Formic V1 / V1.5"""
    repo, calls = hub
    spec = importlib.util.spec_from_file_location("package_model", os.path.join(ROOT, "scripts", "package_model.py"))
    pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
    for name, mt, fam in (("formic-v1", "qwen3_5", "f1"), ("formic-v1.5", "inkling2_loop", "inkling")):
        pkg = _flat_package(tmp_path / ("src_" + name), mt)
        out = tmp_path / "remote" / store.REGISTRY[name]["repo"]
        desc = pm.build(str(pkg), str(out), log=lambda *x: None)
        assert desc["family"] == fam and desc["archives"] == ["package.tar"] and (out / "README.md").exists()
        m = store.resolve(name); store.pull(m, store.Console(quiet=True))
        assert m.family == fam and m.downloaded() and open(os.path.join(m.package, "w.fe8"), "rb").read() == b"W" * 64
        assert (store.REGISTRY[name]["repo"], "formic.json") in calls
    # the same package gives the same archive, byte for byte
    o2 = tmp_path / "again"; pm.build(str(tmp_path / "src_formic-v1"), str(o2), log=lambda *x: None)
    assert _sha(o2 / "package.tar") == _sha(tmp_path / "remote" / "YnsELY/Formic-V1" / "package.tar")


def test_wrong_family_is_refused(hub):
    """a repository that holds another model than its name says is refused after the download"""
    repo, _ = hub; repo("YnsELY/Formic-V1", {"package.tar": {"aux.config.json": json.dumps({"model_type": "inkling2"}).encode(), "w.fe8": b"x"}})
    with pytest.raises(store.StoreError, match="holds a Formic V1.5 package"): store.pull(store.resolve("formic-v1"), store.Console(quiet=True))


def test_wrong_checksum_is_refused(hub):
    repo, _ = hub; remote = repo("org/model", V2_FILES); con = store.Console(quiet=True); m = store.resolve("org/model")
    _tar(remote / "annexes.tar", {"annexes/modele/config.json": b"tampered"})                 # not the file the list describes
    with pytest.raises(store.StoreError, match="SHA-256"): store.pull(m, con)
    assert not m.state().get("package_ready") and sorted(m.state()["archives_done"]) == ["coeur.tar", "table_ple_4bits.tar"]
    _tar(remote / "annexes.tar", V2_FILES["annexes.tar"]); _sums(remote, list(V2_FILES))
    store.pull(m, con); assert m.state()["package_ready"]                                     # the run after the fix resumes and completes


def test_archive_cannot_write_outside_the_package(hub, tmp_path):
    repo, _ = hub; remote = repo("org/model", V2_FILES); con = store.Console(quiet=True); m = store.resolve("org/model")
    _tar(remote / "coeur.tar", {"coeur/a.fe8": b"A"}, evil="../../evil.txt"); _sums(remote, list(V2_FILES))
    with pytest.raises(store.StoreError, match="unexpected entry"): store.pull(m, con)
    assert not os.path.exists(tmp_path / "home" / "models" / "evil.txt") and not os.path.exists(tmp_path / "home" / "evil.txt")


def test_no_disk_space_is_said_before_downloading(hub, monkeypatch):
    repo, calls = hub; repo("org/model", V2_FILES); monkeypatch.setattr(store, "free_bytes", lambda p: 5 * 10 ** 9)
    with pytest.raises(store.StoreError, match="disk space"): store.pull(store.resolve("org/model"), store.Console(quiet=True))
    assert calls == []


def test_drafter_download_checked_and_found(hub, monkeypatch):
    repo, calls = hub
    import hashlib, huggingface_hub, pathlib
    base = pathlib.Path(os.environ["FORMIC_HOME"]).parent / "remote" / "me" / "drafter"; base.mkdir(parents=True)
    weights = b"\x00\x01" * 4096
    (base / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"]})); (base / "model.safetensors").write_bytes(weights)
    good = hashlib.sha256(weights).hexdigest()

    class Meta:
        etag = good
    monkeypatch.setattr(huggingface_hub, "get_hf_file_metadata", lambda url, token=None: Meta())
    monkeypatch.setattr(huggingface_hub, "hf_hub_url", lambda r, f: f"{r}/{f}")
    monkeypatch.setenv("FORMIC_DRAFTER_REPO", "me/drafter")
    m = store.resolve("v2")
    assert not m.has_drafter()
    path = store.pull_drafter(m, store.Console(quiet=True))
    assert m.has_drafter() and os.path.isfile(os.path.join(path, "model.safetensors"))
    # a file that does not match the published SHA-256 is refused and removed
    Meta.etag = "0" * 64
    with pytest.raises(store.StoreError, match="SHA-256"):
        store.pull_drafter(m, store.Console(quiet=True), force=True)
    assert not m.has_drafter()
