"""compiles every kernel of the Muse engine on this machine (no model needed)"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import re
from formic.muse import cuda, kernels as K
from formic.muse.kernels_vision import source
d = cuda.Device(); print(d.name, d.sms, "SM", d.cc)


def show(title, src):
    m = d.module(src)
    for n in re.findall(r'extern "C" __global__ void (?:__launch_bounds__\([^)]*\) )?(\w+)\(', src): print(title, n, "registers", m.attr(n, 4), "stack", m.attr(n, 3), "shared", m.attr(n, 1), "threads", m.attr(n, 0))


show("model", K.TEXT); show("drafter", K.DRAFT); show("vision", source(39, 12, K.plan(39, 1)))
for W, V, L in ((21, 2, 13), (22, 2, 13), (31, 2, 13), (39, 1, 12)):
    for n8, av in ((1, 2), (2, 1), (4, 1)): show(f"{W} words, {8 * n8} tokens", K.fg_source(W, V, L, n8, 512, av))
    if V == 2: show(f"{W} words, block of 256 tokens", K.fgb_source(W, V, L))
