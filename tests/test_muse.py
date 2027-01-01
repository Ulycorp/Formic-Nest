"""Formic Muse without a model or a card: the law of the draws, the places of an image, the room a conversation takes, the output of the model.
    python tests/test_muse.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from formic.muse.model import State, WINDOW
from formic.muse.spec import gumbel
from formic.muse.vision import places


def test_gumbel_is_the_same_for_the_drafter_and_the_model():
    ids = np.arange(1000); a = gumbel(7, 12, ids); assert np.array_equal(a, gumbel(7, 12, ids)) and np.array_equal(a[100:200], gumbel(7, 12, ids[100:200]))
    assert not np.array_equal(a, gumbel(7, 13, ids)) and not np.array_equal(a, gumbel(8, 12, ids))


def test_gumbel_draws_follow_the_law():
    p = np.array([0.5, 0.3, 0.15, 0.05]); ids = np.arange(4); n = np.zeros(4)
    for i in range(20000): n[int(np.argmax(np.log(p) + gumbel(3, i, ids)))] += 1
    assert np.abs(n / n.sum() - p).max() < 0.015


def test_places_of_an_image():
    for h, w in ((24, 32), (78, 138), (2, 2)):
        order, segs, pos, cs, merged = places(h, w); assert sorted(np.asarray(order).reshape(-1).tolist()) == list(range(h * w))


def test_room_of_a_conversation():
    a, b = State.need(16384, 256), State.need(32768, 256); assert b - a == 13 * 528 * 16384 and State.need(1024, 256) == 52 * 528 * 1024 and WINDOW == 2048


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
