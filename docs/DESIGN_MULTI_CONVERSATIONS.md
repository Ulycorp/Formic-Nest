# Many conversations on one Formic V2 Flash server: design

Status on branch `moteur-conversations` (December 15, 2026).

## 1. Done: parking and N decoding states

- `fm_q4_state_park` / `fm_q4_state_unpark` (native/q4.inc, q4_gpu.inc): the whole state of a conversation (recurrent
  states + the caches of every position of the 10 QSA layers and of the MTP block + 3D rope positions) to a host buffer and
  back into any state of the model whose context holds it. About 27 KB per position + 67 MB. The unparked state continues
  bit for bit like the parked one (tests_pod/test_park.py: GPU and CPU graphs, synthetic package).
- `formic/api/backend_q4.py`: `slots` decoding states per session (main + N - 1 side states of `slot_ctx` positions;
  default 2 = the previous main + side). A conversation that must give up its state is parked (`park_gb` of host memory,
  then `park_dir` on disk, least recently used first out). A request that continues a parked conversation further than any
  state does is served after unparking it into an empty or the least recently used side state (the main one if it only
  fits there). With parking off and the default 2 states, the routing is exactly the previous one
  (tests_pod/test_conversations_logic.py compares with the base commit on fake states).
- Still one generation at a time: N conversations are served in turn, each without reading again what it had.

## 2. Next: one pass for several conversations (batched decoding)

What it buys (estimate, to be measured): the decode of one token reads every dense weight and 8 experts per layer; K rows of
K conversations in the same pass share the dense weights and the experts they have in common (with K = 8, about 60 distinct
experts per layer instead of 8 x 8). On an RTX 5090, total writing speed x3 to x5 with 8 conversations, each one slower than
alone. On a 12 GB card whose experts stream from host memory the gain is smaller.

How:
- **Rows from several states in one pass.** Today a pass holds T <= 8 rows of ONE state (Q4GState: its streams, its pass
  buffers, its CUDA graphs). The products and the grouped experts already work row by row; what depends on the state is:
  the Gated DeltaNet update (conv history, recurrent state), the QSA attention and its indexer (keys, values, indexer keys,
  group keys, positions), the PLE n-gram context, the MTP cache. Those kernels take a per-row table instead of one state:
  device pointers of the row's caches / recurrent state and the row's position (`p.pos[0] + t` becomes `pos[t]`).
- **Exactness.** Each row's arithmetic must not depend on the other rows: products reduce over the input dimension per row,
  the experts grouped across rows keep the per-row segment order. Criterion before anything else: the tokens of K
  conversations served in one batched pass are the tokens they get one at a time, bit for bit (greedy, exact reading).
- **Host side.** A batch pass builder: per step, the next token (+ drafts) of each active conversation, the embeddings,
  the per-row AUX records (positions, rope tables), the pointer tables in device memory (CUDA graphs keyed by row count and
  indexer bucket, reused with new tables). Speculation per row: verification with each row's drafts, acceptance and commit
  per state.
- **Scheduler.** formic/api/scheduler.py already batches F1 and Inkling (W4, `max_batch`); a Q4Batcher in the same mould:
  decode steps of the active requests together; a new request's prompt is read by blocks between steps, in slices (at most a
  few thousand tokens per step), so that the others keep writing while it is read.
- **Memory.** Per state as today; the batch pass buffers are sized for K x (1 + depth) rows.

Effort: the GDN and attention kernels (pointer tables), the pass builder, the scheduler, the exactness suite. Several work
sessions with a GPU pod.

## 3. Later: a shared-prefix tree (paged caches)

Agents of one harness share their system prompt and tool declarations (5 000 to 20 000 tokens). Today each state holds its
own copy of the caches of that prefix (27 KB per token and per state) and gets it by a device copy (fork) from a state that
has a checkpoint there.

- **Paged caches.** The KV cache of a state becomes a page table (pages of, say, 256 positions in a device pool); the QSA
  and indexer kernels read through it (one indirection per page). First step, with a single owner per page.
- **Shared read-only pages.** A fork no longer copies: the prefix pages are shared (reference counts), new tokens go to the
  state's own pages (copy on write is never needed: the caches are append-only).
- **Prefix tree.** A radix tree of token sequences whose nodes hold the page lists of their segment and a checkpoint of the
  recurrent states at their end (the Gated DeltaNet layers cannot share: they restart from the node's checkpoint, as now). It
  replaces the per-slot checkpoint lists; eviction by least recent use over the nodes, parking the pages to host memory.
- Gains: memory of N agents with a shared prefix P drops from N x P x 27 KB to P x 27 KB; a new agent starts from the node
  without a copy. Cost: the indirection in the attention kernels, the page allocator, the tree; the parking of section 1
  then works on page lists.
