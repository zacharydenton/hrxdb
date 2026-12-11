# Changelog

## Unreleased

- Store each disk posting list as columns -- IDs, inverse norms, then FP16 rows
  -- so a block's norms and rows upload straight from the read buffer. This
  removes a per-row repacking copy of every uncached block. The file version
  is now 2; version 1 indexes are refused and must be rebuilt.

- Train disk centroids and assign postings across all cores. Labels are
  computed in parallel and summed in row order, so indexes are bit-identical
  to a serial build; a 10.4M x 768 build drops from about 40 to 11 minutes.

- Batch multi-list posting construction into bounded, list-grouped positional
  writes, preserving the disk format and insertion order without per-row seeks.

- Skip centroid scoring for exhaustive disk searches and partially select
  approximate-search lists, preserving deterministic routing and file order.

- Merge disk block top-k results in linear time using reusable bounded host
  scratch, preserving score ordering, insertion-ID ties and signed zeros.

- Score cached disk blocks directly in GPU memory, removing cache-hit copies
  while releasing scoring bindings before cache eviction or clearing.

- Add opt-in, budgeted GPU block caching with LRU eviction, protected pending
  hits, explicit clearing and read/upload/cache counters. Reuse scoring graphs
  for blocks of unchanged shape and preserve per-query exclusions on cache hits.
- Extend the disk benchmark with a warmed GPU-cache arm and skewed queries,
  and test eviction, budget pressure, staging growth, dimensions and zero-I/O hits.

- Overlap disk reads with GPU scoring using optional two-buffer host read-ahead,
  with cancellation/error coverage and unchanged GPU memory requirements.
- Copy single-list disk indexes sequentially and decode only selected training
  samples; add disk latency/recall and larger-than-VRAM stress examples.
- Add gfx906 wave64 scan/selection, SIMT batch scoring and shared host staging.
- Pin HRX with discrete VRAM allocation and transfer support; migrate Loom facts
  to the current `multiple_of` spelling.
- Add disk-backed IVF construction and bounded GPU search, preserving insertion
  IDs, deterministic ties and exclusions. Probe every list for exhaustive search.
- Add disk format validation, CPU construction checks and Radeon VII coverage.

## Unreleased — cached native GPU memory, prepared search, live snapshots

- Use HRX 0.12.0 and cache the compiler's launch geometry for each scan variant.
  Let HRX split large mutation copies to fit native queue limits; cover copies
  beyond 4 GiB, offset views and destination guards in a hardware test.
- Support up to 256 queries in host, device and prepared search, profiling,
  and standalone `TopK`. Schedule adjacent 64-query WMMA blocks over the same
  corpus rows without increasing per-workgroup register or shared-memory use.
  Cap score storage at 64 MiB by using 131,072-row tiles at reserved width 128
  and 65,536-row tiles at width 256. Preserve that cap across workspace growth
  and corpus replacement; query and k reservations remain reusable.
- Run the batch scan on the matrix cores: 16x16x16 FP16 WMMA with FP32
  accumulation, eight waves tiling 64 rows by 64 query slots. Queries are
  narrowed to FP16 as they are staged, so a batch cosine is within 2^-11 of the
  FP32 single-query scan's and near-ties can rank differently; an all-subnormal
  FP16 row scores at 2^-14 relative precision. At 2M × 768 with 64 queries the
  scan falls from about 26 ms to 19 ms.
- Prune batch selection after the first tile. `threshold_compact` keeps only
  scores above each query's running k-th -- exact, since later rows lose ties --
  and `candidate_merge` merges those into the running list in place. A query
  overflowing its 4,096 candidates uses a parallel reduction tree over its
  score row, leaving at most 4,096 entries for the final merge. The reduction
  reuses selection scratch; queries within capacity skip it on the device.
  This replaces per-tile sorting and the running `batch_merge`: at 2M × 768
  with 64 queries a search falls from 52 ms to 25 ms at k=50 and from 40 ms to
  23 ms at k=32, interleaved on a shared GPU.
- Dispatch comparison scans with each compiled kernel's declared workgroup
  size. Validate FP32/FP16 query arms against their respective CPU references,
  retaining exact parity checks for arms with the same precision and reporting
  measured score and ranking differences.
- Write four adjacent batch scores per store at compiled widths 16–64, retaining
  scalar stores for partial row groups and width 8. Preserve score bits and
  accumulation order. Dispatch selection and running merges only for real
  queries, sharing the existing compiled kernels across small-k batch counts.
- Merge batch tile results directly from separate score/ID bindings, alternating
  output buffers so the final list always lands in the final result buffer.
  Remove four staging copies per additional tile and halve merge scratch.
  Bound binary search by k instead of always running eleven rounds. Preserve
  exact score bits, tie ordering and padded entries for every k=1–1,024.
- Select top-k up to 32 using wave winners and eight-lane reductions. Alternate
  shared-memory slots to halve workgroup barriers per rank, with unchanged
  score/ID ordering, register counts and zero spills.
- Cache the latest host batch command graph by exact query count, effective k
  and exclusion mode. Invalidate it when workspace or the corpus snapshot
  changes. Queries and mask contents can change between replays. Add separate
  interleaved comparisons for selection, graph reuse and their combined effect.
- Group batch-scan products into ordered eight-component dots and unroll
  cooperative staging. At width 64, emitted arithmetic instructions fall from
  512 to 333, code from 8,576 to 6,648 bytes, and LDS dependency waits from 64 to
  55; spills remain zero. Interleaved 6.9M-row comparisons under GPU contention
  measure 1.12–1.15× speedups with bitwise-identical scores. Retain the previous
  kernel and detailed comparison harness for reproducible qualification.
- Upgrade to HRX 0.8.11 and the published `native-20260927-244cd3801b` bundle.
  Move protobuf to 3.7.2 and remove the obsolete onnx-protobuf dependency.
- Add `Searcher::profile_search` for explicit single/batch GPU timestamp
  replays, command geometry and arguments, transfers, and per-stage totals.
  Use the ordinary search commands and check bitwise result parity; normal
  searches remain uninstrumented.
- Add `Searcher::detailed_compilation_reports` and retain compiler/target
  identity, specialization, resource facts, wait reasons and related diagnostic
  locations. Keep library compilation at summary level; detailed collection
  is explicit and does not replace loaded kernels.
- Benchmark JSON collects detailed compiler reports by default, with
  `--compile-report summary` to omit detailed collection. `--profile` adds three
  diagnostic replays after ordinary measurement windows. Resource selection now
  consumes Loom evidence directly, without an `llvm-readobj` subprocess.

- Add `Corpus::append` and `append_fp16`, returning a snapshot with new rows at
  the next insertion IDs and sharing every existing allocation. Rows fill a
  geometric tail reserve guarded by an atomic claim, so repeated appends keep
  one tail shard. On 7M × 768, appending 50 rows takes 0.54 ms, and after 1,000
  appends search is within 0.1% of a fresh build.
- Add `Corpus::update` and `update_fp16`, replacing rows at existing IDs:
  in place with one scatter dispatch when no other handle shares the storage,
  otherwise copy-on-write of the touched 16,384-row pages and gaps shorter than
  one batch tile. Add `Corpus::compact` to restore the build layout on the device.
- Add `Searcher::set_corpus`, moving a worker to another snapshot and reusing
  its stream, kernels and workspace; 0.14 ms after an append at 7M rows.
- The last shard's single-query scan is specialized to its capacity and scores
  its reserve, whose scores are never selected; score and exclusion workspace
  and batch tiles are sized by `capacity_range()`. `memory_usage` counts each
  allocation once and reports append reserve and superseded rows as slack.
  Residency eviction also requires that no derived snapshot shares storage.
- Add `hrxdb-bench --append` for append, handover and update measurements.

- Require HRX 0.8.3, restoring GPU caching for corpus and search workspace.
- Publish direct host writes to query/exclusion buffers and acquire GPU writes
  before result readback. These transitions also cover batched searches.
- On gfx1151, five alternating process runs at 1M × 384, k=10 reduce full search
  from 4.1591 ms (0.8.2) to 3.4112 ms. Old HRX 0.7.0 measured 3.2765 ms;
  scan time is within 0.6% of that baseline. All timed result IDs/scores match.

- Reuse one prepared scan/mask/selection/readback graph per worker, keyed by
  effective k and exclusion mode; invalidate it when kernels or scratch change.
  Five fresh alternating runs measure 3.2674 ms versus 3.3988 ms without the
  graph and 3.2760 ms on HRX 0.7. All timed result IDs and scores match.

## 0.3.1 — 2026-09-18

- Add `Corpus::build_in` and `build_fp16_in` for a caller's `ModelContext`, with
  retained context identity and shared native allocation/workspace budgeting.
- Add `load_resident_fp16_in` using the context's residency manager, with runtime
  isolation and allocation-owned charges. Context-built corpora reject prepared
  searches in another runtime; `Corpus::context` exposes their retained context.
- Preserve native shard bindings: context and budget sharing do not convert
  corpus storage to HRX runtime-tracked `BufferView`s.

## 0.3.0 — 2026-09-17

- Move to HRX 0.7 and its explicit inference-slot factory API. Search plans own
  their input/output tensors and return their executable graph together.
- Retain shared-context native search semantics, bounded slots and output
  leases. This is an API migration, not a new search-performance claim.

## 0.2.0 — 2026-09-16

- Move to HRX 0.6 and Rust 1.91. Accept compatible HRX patches while the lockfile
  records the qualified release; no local patches or compatibility aliases.
- Add context-bound prepared searches over owned device tensors, bounded private
  inference slots, producer dependencies and retained device results.
- Share corpus build reservations, persistent residency pins and per-worker
  workspace allocations with the application's HRX memory budget. Reject
  insufficient budgets before allocating, and retain charges with native owners.

## 0.1.2 — 2026-09-16

- Accept compatible HRX 0.5 releases instead of requiring an exact patch
  version. Qualify the lockfile against 0.5.1, including its empty ONNX tensor
  fix, so applications can share one runtime with their model libraries.

## 0.1.1 — 2026-09-16

- Require HRX 0.5 and use its shared compiler-target selection,
  specialization builders, and benchmark distributions.

## 0.1.0 — 2026-09-13

First release of hrxdb: an embedded GPU-powered vector database for
unified-memory systems, built on HRX and Loom and targeting AMD Strix Halo
(`gfx1151`) on Linux x86_64.

- Exhaustive cosine search over FP16 vectors with FP32 accumulation and norm
  correction. Deterministic top-k from 1 to 1,024, insertion-position IDs,
  query-time exclusions, and reusable full-score and neighbor outputs.
- Batches of up to 64 queries share corpus reads, with FP16 shared-memory
  staging, bounded score tiles, and running GPU top-k.
- Cheap-clone `Corpus` handles share immutable `Send + Sync` storage. Independent
  `Searcher` workers own streams, cached kernels, and reusable workspaces.
- Automatic sharding at the 2^32-FP16-element allocation boundary, up to 2^30
  logical rows and 16,384 dimensions, subject to available memory.
- Bounded host FP32 ingestion, native FP16 byte ingestion, and validated
  zero-copy adoption of owned device buffers with `Corpus::from_device`.
- Read-only shard bindings expose row ranges, padded dimensions, inverse norms,
  and readable capacity for custom kernels. Public `MAX_K`, `MAX_BATCH`, and
  `capacity_range()` accessors make limits and side-array extents explicit.
- Asynchronous `Corpus::gather_into` writes ordered, duplicate-preserving
  subsets as compact normalized FP32 device matrices, resolving shards
  internally without vector readback.
- `DeviceQueries` and `DeviceNeighbors` support GPU query normalization,
  per-query validity/counts, device results, and event-ordered consumption.
  Persistent `DeviceExclusions` support incremental host and device updates.
- Standalone `TopK` ranks application-defined GPU score matrices with bounded
  workspace. Separate memory accounting covers shared storage and workers.
- Runnable search, album-scoring, device-pipeline, and subset-comparison
  examples; configurable scan schedules, a benchmark CLI, and recorded results.

Search is exact over the stored quantized representation. Device normalization
and import use FP32 reductions and can round differently from host paths.
Independent workers do not guarantee device overlap, priority, or latency
isolation. Persistence, application metadata, mutations, other distance metrics,
and approximate search are outside this release.

Requires Rust 1.88+ and the pinned `hrx-rs =0.4.0` native runtime/compiler for
GPU execution. See the [README](README.md) for platform prerequisites and the
[release guide](RELEASE.md) for qualification and publication status.
