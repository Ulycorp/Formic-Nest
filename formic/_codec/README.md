# FE8 codec shipped with the engine

`fcodec.py` and `fe8c.c` are byte-for-byte the codec published with the Formic V2 package (`annexes/codec`), itself the
unmodified V7 codec of the Formic project (Apache-2.0, Ulycorp). The engine uses this copy to decode the PLE table when it
prepares the execution cache, so that preparing a model never runs code downloaded with the model.

`_fe8c_<tag>.so` (Linux) and `fe8c_v7_<tag>.dll` (Windows) are `fe8c.c` compiled ahead of time; `<tag>` is the first 12
hexadecimal digits of the SHA-1 of `fe8c.c`, which `fcodec.py` and `formic/oracle_v7.py` check before loading. Without the
compiled file, `fcodec.py` compiles `fe8c.c` with gcc on first use (Linux).
