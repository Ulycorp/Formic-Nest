"""The expert planner of Formic V2 (formic/q4/placement.py): the cache of tier 5 (pure computation, no GPU)."""
import numpy as np
import pytest

from formic.q4 import placement as pl

L, E = 4, 64


def sizes_uses(seed=0):
    rng = np.random.default_rng(seed)
    s = np.zeros((L + 1, E, 3))
    s[:, :, 0] = 1.85e6; s[:, :, 1] = 1.15e6; s[:, :, 2] = 1.64e6 + rng.integers(0, 40000, (L + 1, E))
    uses = rng.pareto(1.2, (L, E)) + 0.01                         # a few hot experts, many cold ones
    return s, uses


def test_cached_plan_keeps_hot_experts_static_and_caches_the_rest():
    s, u = sizes_uses()
    t, summ = pl.plan_cached(s, u, 120 * 1.7e6, L, (1.0, 4.0, 7.0, 1.0, pl.COST_CACHED), 1e12)
    assert t.shape == (L + 1, E)
    assert (t[L] != 5).all()                                      # the MTP row is never cached
    static = np.isin(t[:L], (0, 1, 4)); cached = t[:L] == 5
    assert static.any() and cached.any()
    assert u[static].mean() > u[cached].mean()                    # the most used experts are the ones placed once
    assert summ["xc_slots"] >= 64 and summ["xc_bytes"] > 0
    assert summ["plan"] == "tiers + cache"
    assert abs(sum(summ["share_of_uses"].values()) - 1.0) < 1e-9


def test_cached_plan_spills_to_on_demand_when_host_memory_is_short():
    s, u = sizes_uses(1)
    t, summ = pl.plan_cached(s, u, 400 * 1.7e6, L, (1.0, 4.0, 7.0, 1.0, pl.COST_CACHED), 50e6)
    assert (t == 3).any() and "on demand" in summ["plan"]
    assert summ["host_pinned_bytes"] <= 50e6 + 2e6
    assert summ["od_bytes"] > 0


def test_cached_plan_refuses_a_card_without_room_for_64_slots():
    s, u = sizes_uses(2)
    assert pl.plan_cached(s, u, 30 * 1.7e6, L, (1.0, 4.0, 7.0, 1.0, pl.COST_CACHED), 1e12) is None


def test_plan_tiers_without_cache_is_unchanged():
    s, u = sizes_uses(3)
    t, _ = pl.plan_tiers(s, u, 150 * 1.7e6)
    assert not (t == 5).any()


@pytest.mark.parametrize("share", [0.2, 0.5])
def test_cache_share_moves_vram_from_static_to_the_pool(share):
    s, u = sizes_uses(4)
    t, summ = pl.plan_cached(s, u, 200 * 1.7e6, L, (1.0, 4.0, 7.0, 1.0, pl.COST_CACHED), 1e12, xc_share=share)
    assert summ["xc_bytes"] <= max(share * 200 * 1.7e6, pl.XC_MIN_SLOTS * 1.7e6) + 1e6


def test_drafts_per_pass_follow_the_card():
    from formic.q4.tune import depth_for
    assert depth_for(28, 0.0) == (1, 0.0)                         # RTX 3060
    assert depth_for(68, 0.13) == depth_for(170, 0.2) == (1, 0.0)  # experts in host memory: a further draft costs more than it brings
    assert depth_for(82, 0.0) == (3, 0.75) and depth_for(170, 0.0) == (3, 0.5)
