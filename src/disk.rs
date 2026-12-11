//! Immutable disk-backed IVF storage with bounded GPU working sets.
use crate::*;
mod cache;
mod merge;
mod routing;
mod scatter;
use cache::BlockCache;
use std::{
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const MAGIC: &[u8; 8] = b"HRXIVF\0\x01";
const HEADER: u64 = 40;
const MAX_LISTS: usize = 65_536;

fn io(e: std::io::Error) -> Error {
    Error::Message(format!("disk index: {e}"))
}
fn word(reader: &mut impl Read) -> Result<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes).map_err(io)?;
    Ok(u64::from_le_bytes(bytes))
}
fn write_word(writer: &mut impl Write, value: usize) -> Result<()> {
    writer.write_all(&(value as u64).to_le_bytes()).map_err(io)
}

/// Bounded CPU training configuration. Building uses temporary disk space,
/// rather than retaining the full corpus in RAM or VRAM.
#[derive(Clone, Copy, Debug)]
pub struct DiskBuildOptions {
    /// Number of IVF lists, 1..=65,536. One list provides streaming exact search.
    pub lists: usize,
    /// Maximum reservoir sample rows retained for spherical k-means training.
    pub training_rows: usize,
    /// Number of deterministic spherical k-means iterations, at least one.
    pub iterations: usize,
}
impl Default for DiskBuildOptions {
    fn default() -> Self {
        Self {
            lists: 64,
            training_rows: 4096,
            iterations: 8,
        }
    }
}

/// GPU working-set controls, independent of total corpus size.
#[derive(Clone, Copy, Debug)]
pub struct DiskSearchOptions {
    /// Logical rows per upload, rounded up to a multiple of 256.
    pub block_rows: usize,
    /// Ceiling for HRX-managed corpus/workspace allocations. Driver, compiler,
    /// native transfer staging and CPU buffers are additional memory.
    pub memory_budget: usize,
    /// Read the next disk block on a worker thread while the GPU scores the
    /// current block. Uses two reusable host read buffers; no extra VRAM.
    /// Enabled by default; single-block queries read inline.
    pub prefetch: bool,
    /// Maximum GPU bytes retained for immutable blocks, charged within
    /// `memory_budget`. Zero (the default) disables caching. Blocks occupy full
    /// `block_rows` allocations, including tail slack. Host insertion-ID maps
    /// and cache metadata are additional CPU memory.
    pub cache_bytes: usize,
}
impl Default for DiskSearchOptions {
    fn default() -> Self {
        Self {
            block_rows: 65_536,
            memory_budget: 512 * 1024 * 1024,
            prefetch: true,
            cache_bytes: 0,
        }
    }
}

/// I/O performed by the last successful disk search (OS cache hits still count).
#[derive(Clone, Copy, Debug, Default)]
pub struct DiskSearchStats {
    /// Number of posting lists visited.
    pub lists: usize,
    /// Logical rows in visited blocks, including excluded rows.
    pub rows: usize,
    /// Posting payload bytes read, excluding the in-memory directory.
    pub bytes: u64,
    /// Number of bounded blocks visited, including GPU cache hits.
    pub blocks: usize,
    /// Blocks served from the GPU cache without file reads or host uploads.
    pub cache_hits: usize,
    /// Blocks read from disk. OS page-cache hits still count as misses here.
    pub cache_misses: usize,
    /// FP16 vector and FP32 norm bytes uploaded from the host. GPU-local cache
    /// copies and insertion IDs are excluded.
    pub uploaded_bytes: u64,
    /// Cached blocks evicted while serving this query.
    pub cache_evictions: usize,
}

/// Open, immutable IVF index. Centroids and the posting directory live in RAM;
/// FP16 vectors, FP32 inverse norms and insertion IDs stay on disk.
/// Building and opening require no GPU. Keep the underlying file immutable.
pub struct DiskIndex {
    file: File,
    dimensions: usize,
    padded: usize,
    count: usize,
    centroids: Vec<f32>,
    counts: Vec<usize>,
    offsets: Vec<u64>,
}

// Temporary files are created exclusively beside the destination. Drop cleans
// up failed builds. Hard-link publication never overwrites an existing index.
struct Temporary {
    file: File,
    path: PathBuf,
}
impl Temporary {
    fn new(destination: &Path) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        for _ in 0..100 {
            let mut path = destination.as_os_str().to_owned();
            path.push(format!(
                ".{}-{}.tmp",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let path = PathBuf::from(path);
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(file) => return Ok(Self { file, path }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(io(e)),
            }
        }
        Err(invalid("cannot create temporary index file"))
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// The nearest centroid of each row, computed across the machine's cores.
///
/// Each thread takes a contiguous run of rows and the labels come back in row
/// order, so the result is the same as assigning the rows one at a time.
fn nearest_each<'a, R>(rows: &'a [R], centroids: &[f32], dimensions: usize) -> Vec<u32>
where
    R: Sync,
    &'a R: Into<RowRef<'a>>,
{
    let mut labels = vec![0u32; rows.len()];
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(rows.len().max(1));
    let span = rows.len().div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| {
        for (rows, labels) in rows.chunks(span).zip(labels.chunks_mut(span)) {
            scope.spawn(move || {
                let mut decoded = Vec::with_capacity(dimensions);
                for (row, label) in rows.iter().zip(labels) {
                    let row: RowRef<'a> = row.into();
                    let row = match row {
                        RowRef::Vector(v) => v,
                        RowRef::Record(r) => {
                            decode_vector(r, dimensions, &mut decoded);
                            &decoded[..]
                        }
                    };
                    *label = nearest(row, centroids, dimensions) as u32;
                }
            });
        }
    });
    labels
}

/// A training row, or a spooled record decoded on the thread that assigns it.
enum RowRef<'a> {
    Vector(&'a [f32]),
    Record(&'a [u8]),
}
impl<'a> From<&'a Vec<f32>> for RowRef<'a> {
    fn from(row: &'a Vec<f32>) -> Self {
        RowRef::Vector(row)
    }
}
impl<'a> From<&'a &'a [u8]> for RowRef<'a> {
    fn from(record: &'a &'a [u8]) -> Self {
        RowRef::Record(record)
    }
}

fn nearest(row: &[f32], centroids: &[f32], dimensions: usize) -> usize {
    centroids
        .chunks_exact(dimensions)
        .enumerate()
        .map(|(i, center)| {
            let dot = row
                .iter()
                .zip(center)
                .map(|(&u, &v)| u as f64 * v as f64)
                .sum::<f64>();
            (i, dot)
        })
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .unwrap()
        .0
}
fn decode_vector(record: &[u8], dimensions: usize, row: &mut Vec<f32>) {
    let inverse = f32::from_le_bytes(record[4..8].try_into().unwrap());
    row.clear();
    row.extend(
        record[8..8 + dimensions * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&v| f16::from_le_bytes(v).to_f32() * inverse),
    );
}
fn train(sample: &[Vec<f32>], dimensions: usize, options: DiskBuildOptions) -> Vec<f32> {
    let mut centroids = Vec::with_capacity(options.lists * dimensions);
    for i in 0..options.lists {
        centroids.extend_from_slice(&sample[i * sample.len() / options.lists]);
    }
    for _ in 0..options.iterations {
        let mut sums = vec![0.0f64; centroids.len()];
        // Assigned in parallel, summed in row order, as a serial pass would.
        let labels = nearest_each(sample, &centroids, dimensions);
        for (row, &list) in sample.iter().zip(&labels) {
            let list = list as usize;
            for (sum, &v) in sums[list * dimensions..(list + 1) * dimensions]
                .iter_mut()
                .zip(row)
            {
                *sum += v as f64;
            }
        }
        for (center, sum) in centroids
            .chunks_exact_mut(dimensions)
            .zip(sums.chunks_exact(dimensions))
        {
            let length = sum.iter().map(|v| v * v).sum::<f64>().sqrt();
            if length > 0.0 {
                for (v, &s) in center.iter_mut().zip(sum) {
                    *v = (s / length) as f32;
                }
            }
        }
    }
    centroids
}

impl DiskIndex {
    /// Build normalized, quantized FP16 postings using bounded reservoir training
    /// and disk staging. Input is consumed once; IDs preserve input positions.
    /// Publishes only a complete, synced file and refuses an existing destination.
    /// Temporary disk usage peaks near twice the final payload plus 4 bytes/row.
    /// Multi-list construction groups writes in bounded host batches, preserving
    /// insertion order within each list.
    pub fn build<I, R>(
        path: impl AsRef<Path>,
        dimensions: usize,
        rows: I,
        options: DiskBuildOptions,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = R>,
        R: AsRef<[f32]>,
    {
        let path = path.as_ref();
        let (padded, _) = layout(dimensions, 0)?;
        if options.lists == 0
            || options.lists > MAX_LISTS
            || options.training_rows < options.lists
            || options.iterations == 0
        {
            return Err(invalid("invalid disk training configuration"));
        }
        let spool = Temporary::new(path)?;
        let assignments = Temporary::new(path)?;
        let output = Temporary::new(path)?;
        let mut sample = Vec::new();
        let mut count = 0usize;
        let record_bytes = padded * 2 + 8;
        let mut record = Vec::with_capacity(record_bytes);
        let mut row = Vec::with_capacity(dimensions);
        let mut random = 0x9e3779b97f4a7c15u64;
        {
            let mut writer = BufWriter::new(&spool.file);
            for input in rows {
                if count == MAX_ROWS {
                    return Err(invalid("disk index exceeds 2^30 rows"));
                }
                record.clear();
                record.extend_from_slice(&(count as u32).to_le_bytes());
                record.extend_from_slice(&[0; 4]);
                let inverse = encode(input.as_ref(), dimensions, padded, &mut record)?;
                record[4..8].copy_from_slice(&inverse.to_le_bytes());
                writer.write_all(&record).map_err(io)?;
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                if sample.len() < options.training_rows {
                    decode_vector(&record, dimensions, &mut row);
                    sample.push(row.clone());
                } else {
                    let slot = (random % (count as u64 + 1)) as usize;
                    if slot < sample.len() {
                        decode_vector(&record, dimensions, &mut row);
                        sample[slot].clone_from(&row);
                    }
                }
                count += 1;
            }
            writer.flush().map_err(io)?;
        }
        if count < options.lists {
            return Err(invalid(
                "disk index needs at least one row per requested list",
            ));
        }
        let centroids = train(&sample, dimensions, options);
        drop(sample);
        let mut counts = vec![0; options.lists];
        if options.lists == 1 {
            counts[0] = count;
        } else {
            let mut spool_file = &spool.file;
            spool_file.seek(SeekFrom::Start(0)).map_err(io)?;
            let mut reader = BufReader::new(spool_file);
            let mut writer = BufWriter::new(&assignments.file);
            // A batch of spooled records at a time, assigned across the cores
            // and written in record order.
            const ASSIGN_BATCH: usize = 32_768;
            let mut batch = vec![0u8; ASSIGN_BATCH * record_bytes];
            let mut done = 0;
            while done < count {
                let n = (count - done).min(ASSIGN_BATCH);
                let bytes = &mut batch[..n * record_bytes];
                reader.read_exact(bytes).map_err(io)?;
                let records: Vec<&[u8]> = bytes.chunks_exact(record_bytes).collect();
                for list in nearest_each(&records, &centroids, dimensions) {
                    counts[list as usize] += 1;
                    writer.write_all(&list.to_le_bytes()).map_err(io)?;
                }
                done += n;
            }
            writer.flush().map_err(io)?;
        }
        let mut file = &output.file;
        file.write_all(MAGIC).map_err(io)?;
        for n in [dimensions, padded, count, options.lists] {
            write_word(&mut file, n)?;
        }
        for &n in &counts {
            write_word(&mut file, n)?;
        }
        for &v in &centroids {
            file.write_all(&v.to_le_bytes()).map_err(io)?;
        }
        let payload = HEADER + options.lists as u64 * (8 + dimensions as u64 * 4);
        file.set_len(payload + count as u64 * record_bytes as u64)
            .map_err(io)?;
        let mut cursors = Vec::with_capacity(options.lists);
        let mut at = payload;
        for &n in &counts {
            cursors.push(at);
            at += n as u64 * record_bytes as u64;
        }
        if options.lists == 1 {
            let mut spool_file = &spool.file;
            spool_file.seek(SeekFrom::Start(0)).map_err(io)?;
            std::io::copy(&mut spool_file, &mut file).map_err(io)?;
        } else {
            let mut spool_file = &spool.file;
            spool_file.seek(SeekFrom::Start(0)).map_err(io)?;
            let mut reader = BufReader::new(spool_file);
            let mut assign_file = &assignments.file;
            assign_file.seek(SeekFrom::Start(0)).map_err(io)?;
            let mut labels = BufReader::new(assign_file);
            scatter::scatter(
                &mut reader,
                &mut labels,
                &output.file,
                &mut cursors,
                count,
                record_bytes,
                scatter::BATCH_BYTES,
            )?;
        }
        file.sync_all().map_err(io)?;
        std::fs::hard_link(&output.path, path).map_err(io)?;
        Self::open(path)
    }

    /// Validate metadata and exact file length without loading posting payloads.
    /// Payload floats are trusted as written by `build`; IDs and list ordering
    /// are checked as blocks are read. Files must remain immutable while open.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let mut file = File::open(path).map_err(io)?;
        let mut magic = [0; 8];
        file.read_exact(&mut magic).map_err(io)?;
        if &magic != MAGIC {
            return Err(invalid("unsupported disk index format"));
        }
        let dimensions =
            usize::try_from(word(&mut file)?).map_err(|_| invalid("dimension overflow"))?;
        let padded = word(&mut file)?;
        let count = word(&mut file)?;
        let lists = word(&mut file)?;
        let (expected_padded, _) = layout(dimensions, 0)?;
        if padded != expected_padded as u64
            || count > MAX_ROWS as u64
            || lists == 0
            || lists > MAX_LISTS as u64
            || lists > count
        {
            return Err(invalid("invalid disk index shape"));
        }
        let record_bytes = padded * 2 + 8;
        let payload = HEADER + lists * (8 + dimensions as u64 * 4);
        if file.metadata().map_err(io)?.len() != payload + count * record_bytes {
            return Err(invalid("disk index length mismatch"));
        }
        let mut counts = Vec::new();
        let mut offsets = Vec::new();
        let mut total = 0u64;
        let mut at = payload;
        for _ in 0..lists {
            let n = word(&mut file)?;
            total = total
                .checked_add(n)
                .filter(|&v| v <= count)
                .ok_or_else(|| invalid("invalid posting count"))?;
            counts.push(n as usize);
            offsets.push(at);
            at += n * record_bytes;
        }
        if total != count {
            return Err(invalid("posting counts do not cover corpus"));
        }
        let mut centroids = Vec::with_capacity(lists as usize * dimensions);
        for _ in 0..lists as usize * dimensions {
            let mut bytes = [0; 4];
            file.read_exact(&mut bytes).map_err(io)?;
            let value = f32::from_le_bytes(bytes);
            if !value.is_finite() {
                return Err(invalid("nonfinite centroid"));
            }
            centroids.push(value);
        }
        Ok(Self {
            file,
            dimensions,
            padded: padded as usize,
            count: count as usize,
            centroids,
            counts,
            offsets,
        })
    }
    /// Number of stored vectors.
    pub fn len(&self) -> usize {
        self.count
    }
    /// Whether the index has no vectors. Built indexes contain at least one row.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    /// Logical dimensions.
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }
    /// Number of IVF posting lists; probing all lists gives exhaustive search.
    pub fn lists(&self) -> usize {
        self.counts.len()
    }
    /// Consume this file handle to create a private, reusable GPU worker.
    pub fn searcher(self, device: &Device, options: DiskSearchOptions) -> Result<DiskSearcher> {
        DiskSearcher::new(self, device, options)
    }
}

/// Bounded disk reader and GPU scorer. No corpus bindings escape this worker;
/// its private block storage is reused only after the previous search completes.
pub struct DiskSearcher {
    index: DiskIndex,
    worker: Searcher,
    storage: Arc<Allocation>,
    capacity: usize,
    manager: hrx::residency::ResidencyManager,
    read_buffers: [Vec<u8>; 2],
    prefetch: bool,
    vectors: Vec<u8>,
    norms: Vec<u8>,
    ids: Vec<u32>,
    stats: DiskSearchStats,
    cache: BlockCache<CachedBlock>,
}
impl DiskSearcher {
    fn new(index: DiskIndex, device: &Device, options: DiskSearchOptions) -> Result<Self> {
        if !matches!(device.target().as_str(), "gfx1151" | "gfx906") {
            return Err(invalid("disk search supports gfx1151 and gfx906"));
        }
        if options.block_rows == 0 || options.block_rows > MAX_ROWS {
            return Err(invalid("invalid disk block size"));
        }
        let capacity = options.block_rows.div_ceil(SHARD_ROW_ALIGNMENT) * SHARD_ROW_ALIGNMENT;
        if capacity > shard_rows(index.padded, MAX_ELEMENTS) {
            return Err(invalid("disk block exceeds shard limit"));
        }
        let manager = hrx::residency::ResidencyManager::new(options.memory_budget)?;
        let stream = device.stream()?.with_memory_budget(manager.budget());
        let storage = Allocation::new(&stream, index.padded, capacity, 0, false)?;
        let corpus = block_corpus(
            &index,
            device.clone(),
            stream.device_id(),
            storage.clone(),
            capacity,
            manager.budget(),
        );
        let mut worker = Searcher::on_stream(corpus, stream, ScanConfig::default())?;
        worker.reserve_search(MAX_K)?;
        let slot_bytes = capacity * (index.padded * 2 + 4);
        Ok(Self {
            index,
            worker,
            storage,
            capacity,
            manager,
            read_buffers: Default::default(),
            prefetch: options.prefetch,
            vectors: Vec::new(),
            norms: Vec::new(),
            ids: Vec::new(),
            stats: DiskSearchStats::default(),
            cache: BlockCache::new(options.cache_bytes, slot_bytes),
        })
    }
    /// Search the closest `nprobe` lists. Probing every list is exhaustive over
    /// stored FP16 values; fewer lists give approximate results. Ties prefer
    /// original insertion IDs. Only block-local top-k lists return from the GPU.
    pub fn search(&mut self, query: &[f32], k: usize, nprobe: usize) -> Result<Vec<Neighbor>> {
        self.search_excluding(query, k, nprobe, &[])
    }
    /// Search while excluding original insertion IDs. Invalid IDs are errors.
    pub fn search_excluding(
        &mut self,
        query: &[f32],
        k: usize,
        nprobe: usize,
        excluded: &[u32],
    ) -> Result<Vec<Neighbor>> {
        norm(query, self.index.dimensions)?;
        if !(1..=MAX_K).contains(&k) || nprobe == 0 || nprobe > self.index.lists() {
            return Err(invalid("invalid disk search k or nprobe"));
        }
        if excluded.iter().any(|&id| id as usize >= self.index.count) {
            return Err(invalid("excluded ID outside disk index"));
        }
        let excluded: std::collections::HashSet<_> = excluded.iter().copied().collect();
        let lists = routing::select(query, &self.index.centroids, self.index.dimensions, nprobe);
        let record_bytes = self.index.padded * 2 + 8;
        let mut result = Vec::with_capacity(k);
        let mut merge_scratch = Vec::with_capacity(k);
        let mut stats = DiskSearchStats {
            lists: nprobe,
            ..Default::default()
        };
        let file = self.index.file.try_clone().map_err(io)?;
        let capacity = self.capacity;
        let selected: Vec<_> = lists
            .into_iter()
            .map(|list| (list, self.index.offsets[list], self.index.counts[list]))
            .collect();
        // Protect snapshot hits until consumed: a preceding miss must not
        // evict a block that the reader has already planned to skip.
        let mut pinned: std::collections::HashSet<u64> = if self.cache.bytes() == 0 {
            Default::default()
        } else {
            selected
                .iter()
                .flat_map(|&(_, offset, count)| {
                    (0..count)
                        .step_by(capacity)
                        .map(move |start| offset + (start * record_bytes) as u64)
                })
                .filter(|&key| self.cache.contains(key))
                .collect()
        };
        let cached_keys = Arc::new(pinned.clone());
        let misses = selected
            .iter()
            .map(|&(_, _, count)| count.div_ceil(capacity))
            .sum::<usize>()
            - pinned.len();
        let prefetch = self.prefetch && misses > 1;
        let requests = selected.into_iter().flat_map(move |(list, offset, count)| {
            let cached_keys = cached_keys.clone();
            (0..count).step_by(capacity).map(move |start| {
                let offset = offset + (start * record_bytes) as u64;
                ReadRequest {
                    list,
                    rows: (count - start).min(capacity),
                    offset,
                    cached: cached_keys.contains(&offset),
                }
            })
        });
        let mut buffers = std::mem::take(&mut self.read_buffers);
        let mut previous = None;
        let mut current_list = None;
        let outcome = read_blocks(
            &file,
            requests,
            record_bytes,
            prefetch,
            &mut buffers,
            |request, records| {
                let rows = request.rows;
                if current_list != Some(request.list) {
                    previous = None;
                    current_list = Some(request.list);
                }
                self.worker.stream.synchronize()?;
                let mut cached_storage = None;
                let mut cached_graph = None;
                if request.cached {
                    let entry = self
                        .cache
                        .get_mut(request.offset)
                        .ok_or_else(|| invalid("planned GPU cache block is missing"))?;
                    if entry.ids.len() != rows || previous.is_some_and(|p| p >= entry.ids[0]) {
                        return Err(invalid("invalid cached posting order"));
                    }
                    previous = entry.ids.last().copied();
                    self.ids.clone_from(&entry.ids);
                    cached_storage = Some(entry.storage.clone());
                    cached_graph = entry.graph.take();
                    stats.cache_hits += 1;
                } else {
                    self.vectors.clear();
                    self.norms.clear();
                    self.ids.clear();
                    for record in records.chunks_exact(record_bytes) {
                        let id = u32::from_le_bytes(record[..4].try_into().unwrap());
                        if id as usize >= self.index.count || previous.is_some_and(|p| p >= id) {
                            return Err(invalid("invalid or unordered disk posting ID"));
                        }
                        previous = Some(id);
                        self.ids.push(id);
                        self.norms.extend_from_slice(&record[4..8]);
                        self.vectors.extend_from_slice(&record[8..]);
                    }
                    self.worker.stream.synchronize()?;
                    // Every upload covers exactly its view; private tail rows are
                    // excluded by the block corpus's logical count.
                    self.worker.stream.upload(
                        self.storage.data.try_slice(0, self.vectors.len())?,
                        &self.vectors,
                    )?;
                    self.worker.stream.upload(
                        self.storage.norms.try_slice(0, self.norms.len())?,
                        &self.norms,
                    )?;
                    stats.cache_misses += 1;
                    stats.bytes += (rows * record_bytes) as u64;
                    stats.uploaded_bytes += (rows * (self.index.padded * 2 + 4)) as u64;
                }
                let local_excluded: Vec<_> = self
                    .ids
                    .iter()
                    .enumerate()
                    .filter(|(_, id)| excluded.contains(id))
                    .map(|(i, _)| i as u32)
                    .collect();
                let admission = if request.cached {
                    None
                } else {
                    self.prepare_cache_entry(rows, &pinned, &mut stats)?
                };
                let direct = cached_storage.is_some();
                if direct || self.worker.len() != rows {
                    let corpus = block_corpus(
                        &self.index,
                        self.worker.corpus.inner.device.clone(),
                        self.worker.stream.device_id(),
                        cached_storage.unwrap_or_else(|| self.storage.clone()),
                        rows,
                        self.manager.budget(),
                    );
                    self.bind_block(corpus);
                }
                if direct {
                    self.worker.search_graph = cached_graph;
                }
                let neighbors = self.worker.search_excluding(query, k, &local_excluded);
                if direct {
                    // Keep one reusable graph with its cache entry. The worker
                    // must release every cache reference before any eviction.
                    self.cache.get_mut(request.offset).unwrap().graph =
                        self.worker.search_graph.take();
                    // Restore even when scoring returns an error.
                    let corpus = block_corpus(
                        &self.index,
                        self.worker.corpus.inner.device.clone(),
                        self.worker.stream.device_id(),
                        self.storage.clone(),
                        rows,
                        self.manager.budget(),
                    );
                    self.bind_block(corpus);
                }
                let mut neighbors = neighbors?;
                if let Some(entry) = admission {
                    self.cache.insert(request.offset, entry);
                }
                pinned.remove(&request.offset);
                for neighbor in &mut neighbors {
                    neighbor.id = self.ids[neighbor.id as usize];
                }
                merge::merge(&mut result, neighbors, &mut merge_scratch, k);
                stats.rows += rows;
                stats.blocks += 1;
                Ok(())
            },
        );
        self.read_buffers = buffers;
        outcome?;
        self.stats = stats;
        Ok(result)
    }
    fn bind_block(&mut self, corpus: Corpus) {
        // Every private block uses the same device, padded dimensions and full
        // allocation capacity. Only storage bindings and logical rows change;
        // compiled scans and preallocated workspaces remain valid. Avoid the
        // general set_corpus path's report copies and workspace reconciliation.
        debug_assert_eq!(corpus.capacity_range(), self.worker.corpus.capacity_range());
        self.worker.search_graph = None;
        self.worker.count = corpus.len();
        self.worker.corpus = corpus;
    }
    fn prepare_cache_entry(
        &mut self,
        rows: usize,
        pinned: &std::collections::HashSet<u64>,
        stats: &mut DiskSearchStats,
    ) -> Result<Option<CachedBlock>> {
        if self.cache.slot_bytes > self.cache.limit {
            return Ok(None);
        }
        loop {
            let fits = self.cache.bytes() <= self.cache.limit - self.cache.slot_bytes;
            // Keep one block of headroom for a later, larger upload. A short
            // first list must not let cache admission crowd out transfer staging.
            let reservation =
                fits.then(|| self.manager.budget().reserve(self.cache.slot_bytes * 2));
            if matches!(reservation, Some(Ok(_))) {
                break;
            }
            if self.cache.evict(pinned).is_none() {
                return Ok(None);
            }
            stats.cache_evictions += 1;
        }
        let storage = Allocation::new(
            &self.worker.stream,
            self.index.padded,
            self.capacity,
            rows,
            false,
        )?;
        self.worker.stream.copy(
            storage.data.try_slice(0, rows * self.index.padded * 2)?,
            self.storage
                .data
                .try_slice(0, rows * self.index.padded * 2)?,
        )?;
        self.worker.stream.copy(
            storage.norms.try_slice(0, rows * 4)?,
            self.storage.norms.try_slice(0, rows * 4)?,
        )?;
        Ok(Some(CachedBlock {
            storage,
            ids: self.ids.clone(),
            graph: None,
        }))
    }
    /// GPU buffer bytes retained in this worker's block cache, including slack.
    /// These bytes are already included in [`Self::reserved_bytes`].
    pub fn cached_bytes(&self) -> usize {
        self.cache.bytes()
    }
    /// Drain device work and release cached blocks and their host ID maps.
    /// Keeps the streaming workspace and reusable host read buffers.
    pub fn clear_cache(&mut self) -> Result<()> {
        self.worker.stream.synchronize()?;
        self.cache.clear();
        Ok(())
    }
    /// Last successful search's disk work.
    pub fn stats(&self) -> DiskSearchStats {
        self.stats
    }
    /// Managed GPU and shared-workspace bytes currently reserved. Native
    /// staging, compiler/driver allocations and CPU buffers are excluded.
    pub fn reserved_bytes(&self) -> usize {
        self.manager.budget().reserved_bytes()
    }
}
struct CachedBlock {
    graph: Option<(usize, bool, hrx::GraphExec)>,
    storage: Arc<Allocation>,
    ids: Vec<u32>,
}

#[derive(Clone, Copy)]
struct ReadRequest {
    list: usize,
    rows: usize,
    offset: u64,
    cached: bool,
}

fn read_blocks(
    file: &File,
    requests: impl Iterator<Item = ReadRequest> + Send,
    record_bytes: usize,
    prefetch: bool,
    buffers: &mut [Vec<u8>; 2],
    mut consume: impl FnMut(ReadRequest, &[u8]) -> Result<()>,
) -> Result<()> {
    if !prefetch {
        for request in requests {
            if request.cached {
                consume(request, &[])?;
                continue;
            }
            buffers[0].resize(request.rows * record_bytes, 0);
            file.read_exact_at(&mut buffers[0], request.offset)
                .map_err(io)?;
            consume(request, &buffers[0])?;
        }
        return Ok(());
    }
    std::thread::scope(|scope| {
        let (free_tx, free_rx) = std::sync::mpsc::sync_channel(2);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        for buffer in std::mem::take(buffers) {
            free_tx.send(buffer).expect("reader channel has a receiver");
        }
        let reader = scope.spawn(move || -> Result<[Vec<u8>; 2]> {
            for request in requests {
                if request.cached {
                    if ready_tx.send((request, Vec::new())).is_err() {
                        break;
                    }
                    continue;
                }
                let Ok(mut buffer) = free_rx.recv() else {
                    break;
                };
                buffer.resize(request.rows * record_bytes, 0);
                file.read_exact_at(&mut buffer, request.offset)
                    .map_err(io)?;
                if ready_tx.send((request, buffer)).is_err() {
                    break;
                }
            }
            // Signal EOF before recovering reusable buffers. On cancellation,
            // dropping the consumer's channels releases either blocked send.
            drop(ready_tx);
            let mut recovered = free_rx.into_iter();
            Ok([
                recovered.next().unwrap_or_default(),
                recovered.next().unwrap_or_default(),
            ])
        });
        let outcome = (|| {
            while let Ok((request, buffer)) = ready_rx.recv() {
                let result = consume(request, &buffer);
                if !request.cached {
                    let _ = free_tx.send(buffer);
                }
                result?;
            }
            Ok(())
        })();
        drop(ready_rx);
        drop(free_tx);
        let read_result = reader
            .join()
            .map_err(|_| invalid("disk reader thread panicked"))?;
        // Preserve the scoring error if cancellation also interrupted the reader.
        match read_result {
            Ok(recovered) => {
                *buffers = recovered;
                outcome
            }
            Err(error) => {
                outcome?;
                Err(error)
            }
        }
    })
}

fn block_corpus(
    index: &DiskIndex,
    device: Device,
    device_id: usize,
    storage: Arc<Allocation>,
    rows: usize,
    budget: hrx::residency::MemoryBudget,
) -> Corpus {
    let capacity = storage.capacity;
    Corpus {
        workspace_budget: Some(budget),
        inner: Arc::new(CorpusStorage {
            context: None,
            device,
            device_id,
            shards: vec![Shard {
                storage,
                offset: 0,
                start: 0,
                count: rows,
                capacity,
            }],
            dimensions: index.dimensions,
            padded: index.padded,
            count: rows,
            gather: Default::default(),
            writer: Default::default(),
        }),
    }
}

#[cfg(test)]
mod read_tests {
    use super::*;

    fn fixture() -> Temporary {
        let temporary = Temporary::new(&std::env::temp_dir().join("hrxdb-reader")).unwrap();
        (&temporary.file)
            .write_all(&(0..32).collect::<Vec<u8>>())
            .unwrap();
        temporary
    }
    fn requests() -> impl Iterator<Item = ReadRequest> + Send {
        [(4, 4), (0, 2), (8, 3)]
            .into_iter()
            .map(|(offset, rows)| ReadRequest {
                cached: false,
                list: 0,
                rows,
                offset,
            })
    }

    #[test]
    fn positional_reads_preserve_order_and_reuse_two_buffers() -> Result<()> {
        let fixture = fixture();
        for prefetch in [false, true] {
            let mut buffers = Default::default();
            for _ in 0..3 {
                let mut seen = Vec::new();
                read_blocks(
                    &fixture.file,
                    requests(),
                    1,
                    prefetch,
                    &mut buffers,
                    |_, data| {
                        seen.push(data.to_vec());
                        Ok(())
                    },
                )?;
                assert_eq!(seen, [vec![4, 5, 6, 7], vec![0, 1], vec![8, 9, 10]]);
                assert!(buffers.iter().all(|b| b.capacity() <= 8));
                assert_eq!((&fixture.file).stream_position().unwrap(), 32);
                if prefetch {
                    assert!(buffers.iter().all(|b| b.capacity() > 0));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn cancellation_and_io_failures_release_the_reader_and_allow_retry() -> Result<()> {
        let fixture = fixture();
        for prefetch in [false, true] {
            let mut buffers = Default::default();
            let many = (0..100).map(|_| ReadRequest {
                cached: false,
                list: 0,
                rows: 1,
                offset: 0,
            });
            let failure = read_blocks(&fixture.file, many, 1, prefetch, &mut buffers, |_, _| {
                Err(invalid("consumer stopped"))
            });
            assert!(matches!(failure, Err(Error::Message(m)) if m == "consumer stopped"));
            let failure = read_blocks(
                &fixture.file,
                [ReadRequest {
                    cached: false,
                    list: 0,
                    rows: 4,
                    offset: 31,
                }]
                .into_iter(),
                1,
                prefetch,
                &mut buffers,
                |_, _| panic!("failed read must not reach consumer"),
            );
            assert!(failure.is_err());
            let mut rows = 0;
            read_blocks(
                &fixture.file,
                requests(),
                1,
                prefetch,
                &mut buffers,
                |r, _| {
                    rows += r.rows;
                    Ok(())
                },
            )?;
            assert_eq!(rows, 9);
            read_blocks(
                &fixture.file,
                std::iter::empty(),
                1,
                prefetch,
                &mut buffers,
                |_, _| panic!("empty read must not reach consumer"),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn reader_skips_cached_blocks_without_recycling_extra_buffers() -> Result<()> {
        let file = Temporary::new(&std::env::temp_dir().join("hrxdb-cached-reader"))?;
        (&file.file).write_all(&[10, 20, 30, 40]).map_err(io)?;
        for prefetch in [false, true] {
            let mut buffers = Default::default();
            for all_hits in [false, true] {
                let requests = (0..8).map(|i| ReadRequest {
                    list: 0,
                    rows: 1,
                    offset: if i % 2 == 0 { u64::MAX } else { i / 2 },
                    cached: all_hits || i % 2 == 0,
                });
                let mut seen = 0;
                read_blocks(
                    &file.file,
                    requests,
                    1,
                    prefetch,
                    &mut buffers,
                    |r, bytes| {
                        if r.cached {
                            assert!(bytes.is_empty());
                        } else {
                            assert_eq!(bytes, [10 * (r.offset + 1) as u8]);
                        }
                        seen += 1;
                        Ok(())
                    },
                )?;
                assert_eq!(seen, 8);
            }
        }
        Ok(())
    }
}
