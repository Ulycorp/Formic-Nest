# Tests of the multi-conversation work (branch `moteur-conversations`)

| File | What | Where |
|---|---|---|
| `test_park.py` | park / unpark of a decoding state: the continuation is bit-identical (GPU and CPU graphs), size and time | synthetic package (any machine) or real package (pod) |
| `test_conversations_logic.py` | routing of many conversations over N states with parking, on fake states (no model): no token read again, files of the parking directory, edits | anywhere, seconds |
| `conv_run.py` + `conv_compare.py` | real server path (formic.api Engine + Q4Backend, greedy, exact reading): 8 conversations of 2K to 30K tokens, alone or interleaved, answers compared token for token, tokens read again | pod |
| `test_conversations.sh` | the whole pod sequence (builds, park test, 6 runs, comparison) | pod |

On a pod (real package and cache prepared, BASE = the engine at commit 2e0a904, NEW = this branch):

    NEW=/workspace/nest_dev_conv BASE=/workspace/nest_base PKG=/workspace/paquet CACHE=/workspace/cache \
    PY=/workspace/venv/bin/python OUT=/workspace/conv_results bash tests_pod/test_conversations.sh

Expected: `1_park.log` all PASS; `compare.log` "same answers everywhere" (steps 3 to 7 equal the reference 2), and the
interleaved NEW runs read far fewer tokens than the interleaved BASE run (7). Duration on an RTX 5090: about 30 to 45 minutes
(estimate: 6 runs reading 130 000 to 300 000 tokens each).

Locally (synthetic package, RTX 2050, WSL):

    FORMIC_NATIVE_LIB=<lib> python -B tests_pod/test_park.py --synth /root/q4_synth/mid --cpu --n1 1500 --n2 400 --gen 16
    python -B tests_pod/test_conversations_logic.py
