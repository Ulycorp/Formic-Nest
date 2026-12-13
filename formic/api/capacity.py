"""R1 / PG2: capacity of a paged-KV engine (how many sequences fit, at which context), exposed by Engine.plan().

Inkling: a paged state costs F (its own device buffers: scratch of its pass, sliding rings, histories, verification logs, measured
by fm_ink_state_dev_bytes) and ceil(ctx / 256) pages of B bytes (K + V of every global-attention application). With a pool of N
pages and S slots (max_batch sessions + the pass owner):
    VRAM used by the engine states = (S + 1) * F + N * B
    sequences at context c        = min(S, floor(N / ceil(c / 256)))
F1: same, with F = attention scratch + the Gated DeltaNet state (conv + recurrence, double buffer: 144 MiB per sequence for the full
model) and B = K + V of the 16 attention layers per page."""
import math

PAGE_ROWS = 256


def pages_for(ctx):
    return (int(ctx) + PAGE_ROWS - 1) // PAGE_ROWS


def plan_pool(free_bytes, margin_bytes, fixed_state_bytes, page_bytes, slots, ctx, max_pages=None):
    """pages of the pool for `slots` sequences of `ctx` tokens within the free VRAM; raises if not even one sequence fits"""
    room = free_bytes - margin_bytes - (slots + 1) * fixed_state_bytes
    want = slots * pages_for(ctx)
    n = int(min(want, room // page_bytes)) if page_bytes > 0 else 0
    if max_pages:
        n = min(n, int(max_pages))
    if n < pages_for(ctx):
        raise RuntimeError(f"paged KV: not enough VRAM for one sequence of {ctx} tokens "
                           f"(free {free_bytes / 1e9:.2f} GB, margin {margin_bytes / 1e9:.2f}, fixed per state {fixed_state_bytes / 1e6:.0f} MB, "
                           f"page {page_bytes / 1e6:.2f} MB)")
    return n


def describe(pool_pages, page_bytes, fixed_state_bytes, slots, ctx):
    per = pages_for(ctx)
    return dict(page_rows=PAGE_ROWS, page_bytes=page_bytes, pool_pages=pool_pages, pool_bytes=pool_pages * page_bytes,
                state_fixed_bytes=fixed_state_bytes, slots=slots, ctx=ctx, pages_per_sequence_at_ctx=per,
                sequences_at_ctx=min(slots, pool_pages // per) if per else slots,
                sequences_at_ctx_full_pool=pool_pages // per if per else None,
                formula="sequences(c) = min(slots, floor(pool_pages / ceil(c / 256))); VRAM = (slots + 1) * fixed + pool_pages * page_bytes")
