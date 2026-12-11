# Corpus storage and shared contexts

IDs are zero-based insertion positions. Keep external IDs and metadata in
parallel application-owned storage. `Corpus::build` accepts a sized iterator
of FP32 rows, normalizes and quantizes them, and uploads in bounded chunks.
`Corpus::build_fp16` preserves supplied little-endian FP16 values and computes
their inverse norms. Finite, nonzero rows are required.

`corpus.save(path)` writes a versioned native file containing the padded FP16
rows, FP32 inverse norms, and shard counts and capacities. Reload it with
`Corpus::load_in(&context, path)`: 4 MiB reads overlap the preceding upload,
without decoding floats or recomputing norms. Loading checks the file layout
and length, and trusts the saved payload. Save to a temporary file and rename
it to publish a replacement atomically; `save` itself overwrites its path.

When an encoder already has an HRX `ModelContext`, use
`Corpus::build_fp16_in(&context, dimensions, rows)` (or `build_in` for FP32).
The corpus retains that context and uses its GPU and memory budget for native
storage, upload staging and subsequent workspaces. `corpus.context()` returns
the retained context. Prepare search with that context to submit encoder
tensors directly. Existing device-based constructors remain available.

## Choose your operation

| Task | API |
|---|---|
| Search one query or a batch | `Searcher::search`, `search_batch` |
| Reuse host result capacity | `search_into`, `search_batch_into`, `scores_into` |
| Share one corpus across workers | `Corpus::clone`, `Corpus::searcher` |
| Save and reload native storage | `Corpus::save`, `Corpus::load_in` |
| Add rows to a live corpus | `Corpus::append`, `append_fp16`, `Searcher::set_corpus` |
| Replace rows at existing IDs | `Corpus::update`, `update_fp16`, `Corpus::compact` |
| Gather selected rows for a custom kernel | `Corpus::gather_into` |
| Bind resident vectors without a copy | `Corpus::shards` |
| Adopt owned FP16 device allocations | `Corpus::from_device` |
| Search with GPU-produced queries | `Searcher::search_device`, `DeviceQueries` |
| Rank application-defined GPU scores | `TopK`, `ScoreBatch` |
| Keep results and exclusions on the GPU | `DeviceNeighbors`, `DeviceExclusions` |
| Account for shared storage and workspace | `Corpus::memory_usage`, `Searcher::memory_usage` |
| Reserve loader peaks and pin a shared corpus | `Corpus::build_memory`, `Corpus::load_resident_fp16` |
| Load and cache within an encoder's context | `Corpus::build_fp16_in`, `Corpus::load_resident_fp16_in` |

The optional residency API uses an explicit HRX `ResidencyManager`. It reserves
corpus storage and bounded conversion/upload staging before allocating, rolls
back failed loads, and shares storage for the same immutable artifact/device/
shape key. A lease, `lease.pin()`, exported corpus clone or live searcher prevents
eviction. Attach `manager.budget()` with `Corpus::with_workspace_budget` to charge
subsequent searcher, batch and custom scoring allocations on corpus streams to
the same ceiling. Coordinated `prepare_search` uses its context's budget for
private workers. Caller mappings and compiler/driver memory remain separate;
this is not a process-wide memory ceiling.

`Corpus::load_resident_fp16_in(&context, artifact, dimensions, rows)` uses the
live residency manager attached to the context's memory budget. Its cache keys
include runtime identity, and individual allocations carry their charges, so
corpus bytes are not reserved twice. Native shard bindings retain their existing
stream-ordering contract; they are not coordinated `BufferView`s. See the
[shared-context example](../examples/context_search.rs).

`Corpus` is `Clone + Send + Sync`; clones share immutable allocations. Each
`Searcher` owns its stream and workspace.

A corpus is a snapshot. `corpus.append(rows)` returns a new snapshot with the
rows at IDs `len()..len() + n`, sharing every existing allocation: rows go into
a reserve at the end of the last shard, which grows geometrically, so repeated
small appends keep one tail shard and search as fast as a fresh build.
`corpus.update(ids, rows)` replaces vectors at existing IDs. A handle nothing
else shares is rewritten in place; otherwise the touched pages are copied on the
device, so older snapshots and in-flight searches never see a change.
`searcher.set_corpus(next)` moves a worker to the new snapshot, reusing its
stream, kernels and workspace. See the [guide](../docs/guide.md#appending-and-updating-rows)
for placement, costs and the slack contract. Independent workers allow independent
submission, but do not guarantee overlapping execution, higher throughput,
priority, or latency isolation on a saturated GPU. Use batching to share corpus
reads across queries. Use events to order work between streams.

Public `MAX_BATCH` and `MAX_K` expose the supported query and result ceilings.
Logical dimensions are 1–16,384; corpora support up to 2^30 rows, subject to
available memory. Internal shards contain at most 2^32 FP16 elements and include
readable row slack for custom tiled kernels. Only logical rows participate in
search; custom kernels must mask slack.

See the [API and execution guide](../docs/guide.md) for buffer layouts,
normalization, exclusions, memory limits, and synchronization contracts.
See the [API reference](https://docs.rs/hrxdb/0.3.1/hrxdb/), or generate it locally
with `cargo doc --locked --no-deps --open`.

## Disk-backed IVF search

`DiskIndex` keeps postings on disk and uses a bounded GPU block. It works on
`gfx906` and `gfx1151`; it does not reload a native `Corpus::save` snapshot into
VRAM. Building and opening an index require no GPU.

```rust,no_run
use hrxdb::{Device, DiskBuildOptions, DiskIndex, DiskSearchOptions};
# fn main() -> hrxdb::Result<()> {
let index = DiskIndex::build(
    "vectors.ivf", 3,
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
    DiskBuildOptions { lists: 2, training_rows: 3, iterations: 4 },
)?;
let lists = index.lists();
let device = Device::open(0)?;
let mut worker = index.searcher(&device, DiskSearchOptions {
    block_rows: 65_536,
    memory_budget: 512 * 1024 * 1024,
    ..Default::default()
})?;
let exact = worker.search(&[1.0, 0.0, 0.0], 2, lists)?;
let approximate = worker.search(&[1.0, 0.0, 0.0], 2, 1)?;
println!("{:?}", worker.stats());
# let _ = (exact, approximate);
# Ok(())
# }
```

The builder normalizes and quantizes vectors using the resident corpus encoding.
A bounded, deterministic reservoir sample trains spherical k-means centroids on
the CPU. Rows are assigned to contiguous posting lists, each ordered by original
insertion ID. A list stores its u32 IDs, then its FP32 inverse norms, then its
padded FP16 rows, each column contiguous, so a block's norms and rows upload
straight from the read buffer without repacking.
Centroids and a list-count directory precede the payload in a versioned,
little-endian file. Original insertion positions remain public IDs.

The builder consumes its input once, spools vectors and assignments to temporary
files, then scatters records into the final list layout. Temporary files are
created beside the destination and removed on success or failure. Disk usage
peaks near twice the final payload plus four bytes per row. Training RAM scales
with `training_rows * dimensions` and `lists * dimensions`, not corpus size.
Multi-list construction groups records by list in 8 MiB input batches and
issues one positional write per touched list per batch. Two payload buffers
use at most 16 MiB combined, plus a bounded row-order array; the buffers are
independent of corpus size and list count. Grouping preserves insertion-ID
order within and across batches. Bulk construction throughput is not yet
qualified. One-list indexes copy the spool sequentially, skipping assignment
and scatter. Only reservoir-selected rows are decoded for training. At least
`lists` rows are required. Publication refuses an existing filename; the complete
file is synced before hard-link publication. Keep index
files immutable while open. This format is separate from native corpus snapshots.

For each query, the worker selects the nearest `nprobe` centroids on the CPU,
using partial selection with list-ID tie breaking. Exhaustive searches skip
centroid scoring. The worker reads selected lists in file order and uploads
at most `block_rows` records at once
(rounded up to 256 rows). GPU scoring and top-k return only a small candidate
list per block. CPU merging orders results by score, then original insertion ID.
`search_excluding` accepts original IDs and applies exclusions before block top-k.
Probing every list is exhaustive over stored FP16 vectors. Probing fewer lists
is approximate and can miss true neighbors; measure recall on your own queries.
One-list indexes provide a streaming exact-search baseline.

`memory_budget` charges managed GPU storage, shared workspace and retained upload
staging through an HRX budget. Compiler/driver allocations, native internal
transfer staging, CPU buffers and the OS page cache are additional memory.
`reserved_bytes()` reports managed usage; staging may grow during warmup.
CPU read/deinterleave buffers scale with block size. `prefetch` defaults to
`true`: a scoped reader thread fills the next block while the current block is
uploaded and scored. Two reusable host read buffers bound read-ahead memory,
with no extra GPU corpus allocation. Single-block queries bypass the reader
thread. Set `prefetch: false` to use blocking positional reads. Reader cancellation
and I/O failures release the thread before returning an error. `stats()` reports
visited lists, rows and scored blocks for the last successful query. `bytes`
counts posting payload read from the file, including OS page-cache reads;
`cache_hits` and `cache_misses` distinguish GPU cache reuse from file reads.
`uploaded_bytes` counts host-to-GPU vector/norm uploads, excluding GPU-local
cache copies, query/result traffic and IDs. `cache_evictions` counts evicted
blocks during that query.

GPU transfers and scoring remain sequential on one stream. This implementation
does not add double-buffered GPU scoring, disk mutation, compression or product
quantization. Existing resident snapshot/mutation
APIs remain available independently. Benchmark end-to-end disk latency and recall;
resident Strix Halo timings do not predict this path's performance.


### Cache frequently used GPU blocks

`cache_bytes` opts into an immutable, per-worker GPU block cache. Zero (the
default) disables it. Cached blocks count within `memory_budget`. The total managed ceiling covers
cache entries, the streaming workspace and staging.
For example, a worker on a 16 GiB device can use an 8 GiB cache within a 10 GiB
managed ceiling:

```rust,no_run
# use hrxdb::{DiskIndex, DiskSearchOptions, Device};
# fn example(index: DiskIndex, device: &Device) -> hrxdb::Result<()> {
let mut worker = index.searcher(device, DiskSearchOptions {
    cache_bytes: 8 * 1024 * 1024 * 1024,
    memory_budget: 10 * 1024 * 1024 * 1024,
    ..Default::default()
})?;
println!("cached GPU bytes: {}", worker.cached_bytes());
worker.clear_cache()?;
# Ok(())
# }
```

Each cache slot holds a full padded `block_rows` allocation of vectors and
norms, including unused tail rows. `cached_bytes()` reports those GPU bytes;
original insertion-ID maps and LRU metadata live in CPU memory. Admission leaves
one extra block of managed headroom for upload-staging growth. LRU eviction
releases unneeded blocks; hits already planned by a query remain protected until
consumed. If cache capacity or the shared ceiling cannot admit a block, the
query uses its streaming workspace. An entry becomes reusable only after its
upload/copy and scoring have completed successfully.

Block-local top-k results merge on the CPU using two reusable buffers of at
most `k` neighbors each. Sorted blocks merge in linear time; a block whose
GPU ordering differs from the host total ordering (for example, signed zeros)
is sorted before merging. Original insertion IDs break score ties.

Hits skip posting-file reads and host vector uploads. Scoring kernels bind
directly to the immutable cached vectors and norms, avoiding GPU-local copies
into the streaming workspace. Query exclusions are rebuilt from original
insertion IDs on every hit. Cache entries do not store scores, query results
or exclusion state. Each entry retains one reusable command graph for its
latest result count and exclusion mode. The worker returns to its streaming
allocation after scoring; eviction and clearing drop both the cached allocation
and its graph. Streaming blocks of identical shape also reuse their command
graph.

`clear_cache()` drains pending work and releases cached blocks and their host ID
maps, keeping the streaming workspace and read buffers. Caches and managed
ceilings are private to each worker; account for all workers sharing a GPU.
Index files must remain immutable for the lifetime of any worker or cache.

### Examples and measurements

Run the example with a new destination filename:

```sh
cargo run --locked --release --example disk_search -- /tmp/example.ivf
```

Compare blocking reads with read-ahead, reporting latency and recall against an
exhaustive reference. The benchmark builds synthetic clustered vectors and
warms the OS file cache; it does not measure cold SSD latency:

```sh
cargo run --locked --release --example disk_bench -- /path/on/ssd/new-bench.ivf 131072 384 15
```

For an out-of-core correctness check larger than 16 GiB of vectors, use
`disk_stress`. Its default 12M × 768 workload needs about 38 GB of temporary
space beside the destination and leaves an 18.5 GB index. It checks known
matches, global ties and every row while limiting managed memory to 128 MiB:

```sh
cargo run --locked --release --example disk_stress -- /path/on/ssd/new-stress.ivf
```

Add a third, warmed GPU-cache arm by supplying cache MiB after the sample count.
An optional final cluster ID (0–15) makes all generated queries target one
synthetic cluster, so the hot working set can fit while the full corpus exceeds
the cache. Results include cache hits/misses, payload reads, vector uploads and
managed/cache allocation sizes:

```sh
cargo run --locked --release --example disk_bench -- /path/on/ssd/cache-bench.ivf 1048576 384 15 256 0
```

These are warm-cache comparisons on generated data, not cold-disk latency or
recall guarantees for production embeddings.
