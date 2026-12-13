"""PLE table of Formic V2 (n-gram embedding table of Qwen4, 160 003 584 rows of 128 values, quantised to 4 bits by LUMEN with ONE
step for the whole table). Package directory `table_ple_4bits/`: 128 shards `ple_table.shard_<s>.fe8`, each an E8 "matrix" of
1 row and shard_rows * 128 columns (V7 FE8 codec), shard s = rows [s * shard_rows, (s + 1) * shard_rows) of the table.

The model reads 16 rows per token (8 bigram heads, 8 trigram heads): random access. The FE8 stream of a shard is sequential, so
`build_cache` decodes every shard once and writes the E8 doubled codes at fixed width (int8, one byte per value) in a file that is
then memory-mapped: 20.5 GB on disk, nothing resident beyond the pages actually read (it never goes to VRAM). A row is decoded
exactly like any Formic weight: bf16_rne(f32(U) * (f32(step) / 2)).
A denser fixed-width layout (4-bit codes with an escape table, like F1X4) is a later optimisation: see docs/PLAN_PORTAGE_QWEN4.md.
"""
import json, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from ..ink.pkg import bf16_round

DIM = 128


class PleTable:
    def __init__(self, ple_dir, cache_path=None, codec=None, dim=DIM):
        self.dim = int(dim)                               # values per row (128 for Qwen4-35B-A3B: ple_embed_dim / n-gram heads)
        self.dir = ple_dir; self.manifest = json.load(open(os.path.join(ple_dir, "manifest.json")))
        self.names = sorted((k for k in self.manifest if k.startswith("ple_table.shard_")), key=lambda k: int(k.rsplit("_", 1)[1]))
        cols = {tuple(self.manifest[k]["shape"]) for k in self.names}
        if len(cols) != 1 or list(cols)[0][0] != 1 or list(cols)[0][1] % self.dim: raise ValueError("unexpected PLE shard shapes: %r" % (cols,))
        self.shard_rows = list(cols)[0][1] // self.dim; self.rows_total = self.shard_rows * len(self.names)
        self.cache_path = cache_path or os.path.join(ple_dir, "ple_codes_i8.bin"); self._codec = codec; self._mm = None; self.half_step = None

    @property
    def codec(self):
        if self._codec is None:
            from .. import oracle_v7
            self._codec = oracle_v7.load()
        return self._codec

    def decode_shard(self, s):
        """E8 doubled codes [shard_rows, 128] (integers) and the FP16 step of shard s, by the unmodified V7 codec."""
        U, steps, _ = self.codec.decode_matrix(open(os.path.join(self.dir, self.manifest[self.names[s]]["file"]), "rb").read())
        return np.asarray(U).reshape(self.shard_rows, self.dim), np.asarray(steps, np.float16).reshape(-1)[0]

    def build_cache(self, threads=16, log=print):
        """Decode the 128 shards and write the fixed-width code file + its description. Returns the description."""
        _ = self.codec                                    # load the codec before the threads start (its import is not re-entrant)
        t0 = time.time(); mm = np.lib.format.open_memmap(self.cache_path + ".tmp", mode="w+", dtype=np.int8, shape=(self.rows_total, self.dim)); steps = [None] * len(self.names)
        amax = [0] * len(self.names)

        def one(s):
            U, st = self.decode_shard(s); a = int(np.abs(U).max())
            if a > 127: raise ValueError(f"shard {s}: code magnitude {a} does not fit in int8")
            mm[s * self.shard_rows:(s + 1) * self.shard_rows] = U.astype(np.int8); steps[s] = st; amax[s] = a
            return s
        with ThreadPoolExecutor(threads) as ex:
            for k, s in enumerate(ex.map(one, range(len(self.names)))):
                if log and (k + 1) % 16 == 0: log(f"  PLE table: {k + 1} / {len(self.names)} shards decoded, {time.time() - t0:.0f}s")
        if len({np.float16(x).tobytes() for x in steps}) != 1: raise ValueError("the shards do not share one step")
        mm.flush(); del mm; os.replace(self.cache_path + ".tmp", self.cache_path)
        meta = dict(format="PLE codes int8 v1", rows=self.rows_total, dim=self.dim, shard_rows=self.shard_rows, step_fp16_bits=int(np.float16(steps[0]).view(np.uint16)),
                    step=float(steps[0]), code_abs_max=max(amax), bytes=os.path.getsize(self.cache_path), seconds=round(time.time() - t0, 1))
        json.dump(meta, open(self.cache_path + ".json", "w"), indent=1)
        return meta

    def open(self):
        meta = json.load(open(self.cache_path + ".json")); self._mm = np.load(self.cache_path, mmap_mode="r")
        self.half_step = np.float32(np.uint16(meta["step_fp16_bits"]).view(np.float16).astype(np.float32) / np.float32(2.0)); return self

    def rows(self, idx):
        """idx [T, heads] row indices -> [T, heads * 128] float32 (bf16 values), the concatenated n-gram rows of each token."""
        if self._mm is None: self.open()
        idx = np.asarray(idx, np.int64); flat = idx.reshape(-1); order = np.argsort(flat)            # sorted reads: friendlier to the page cache
        codes = np.empty((flat.size, self.dim), np.int8); codes[order] = self._mm[flat[order]]
        return bf16_round(codes.astype(np.float32) * self.half_step).reshape(idx.shape[0], -1)
