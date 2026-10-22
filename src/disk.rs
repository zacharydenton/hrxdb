//! Immutable disk-backed IVF storage with bounded GPU working sets.
use crate::*;
use std::{
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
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
}
impl Default for DiskSearchOptions {
    fn default() -> Self {
        Self {
            block_rows: 65_536,
            memory_budget: 512 * 1024 * 1024,
        }
    }
}

/// I/O performed by the last successful disk search (OS cache hits still count).
#[derive(Clone, Copy, Debug, Default)]
pub struct DiskSearchStats {
    /// Number of posting lists visited.
    pub lists: usize,
    /// Number of stored vectors scored.
    pub rows: usize,
    /// Posting payload bytes read, excluding the in-memory directory.
    pub bytes: u64,
    /// Number of bounded blocks uploaded and scored.
    pub blocks: usize,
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
        for row in sample {
            let list = nearest(row, &centroids, dimensions);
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
    /// Posting construction currently uses per-row seeks; build throughput is
    /// intended as a correctness baseline, not a bulk-ingest benchmark.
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
                decode_vector(&record, dimensions, &mut row);
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                if sample.len() < options.training_rows {
                    sample.push(row.clone());
                } else {
                    let slot = (random % (count as u64 + 1)) as usize;
                    if slot < sample.len() {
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
        {
            let mut spool_file = &spool.file;
            spool_file.seek(SeekFrom::Start(0)).map_err(io)?;
            let mut reader = BufReader::new(spool_file);
            let mut writer = BufWriter::new(&assignments.file);
            record.resize(record_bytes, 0);
            for _ in 0..count {
                reader.read_exact(&mut record).map_err(io)?;
                decode_vector(&record, dimensions, &mut row);
                let list = nearest(&row, &centroids, dimensions);
                counts[list] += 1;
                writer.write_all(&(list as u32).to_le_bytes()).map_err(io)?;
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
        {
            let mut spool_file = &spool.file;
            spool_file.seek(SeekFrom::Start(0)).map_err(io)?;
            let mut reader = BufReader::new(spool_file);
            let mut assign_file = &assignments.file;
            assign_file.seek(SeekFrom::Start(0)).map_err(io)?;
            let mut labels = BufReader::new(assign_file);
            for _ in 0..count {
                reader.read_exact(&mut record).map_err(io)?;
                let mut label = [0; 4];
                labels.read_exact(&mut label).map_err(io)?;
                let list = u32::from_le_bytes(label) as usize;
                file.seek(SeekFrom::Start(cursors[list])).map_err(io)?;
                file.write_all(&record).map_err(io)?;
                cursors[list] += record_bytes as u64;
            }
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
    records: Vec<u8>,
    vectors: Vec<u8>,
    norms: Vec<u8>,
    ids: Vec<u32>,
    stats: DiskSearchStats,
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
        Ok(Self {
            index,
            worker,
            storage,
            capacity,
            manager,
            records: Vec::new(),
            vectors: Vec::new(),
            norms: Vec::new(),
            ids: Vec::new(),
            stats: DiskSearchStats::default(),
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
        let mut lists: Vec<_> = self
            .index
            .centroids
            .chunks_exact(self.index.dimensions)
            .enumerate()
            .map(|(i, center)| {
                (
                    i,
                    query
                        .iter()
                        .zip(center)
                        .map(|(&u, &v)| u as f64 * v as f64)
                        .sum::<f64>(),
                )
            })
            .collect();
        lists.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        lists.truncate(nprobe);
        // Physical order improves I/O locality; result ordering is independent.
        lists.sort_unstable_by_key(|v| v.0);
        let record_bytes = self.index.padded * 2 + 8;
        let mut result = Vec::new();
        let mut stats = DiskSearchStats {
            lists: nprobe,
            ..Default::default()
        };
        for (list, _) in lists {
            self.index
                .file
                .seek(SeekFrom::Start(self.index.offsets[list]))
                .map_err(io)?;
            let mut previous = None;
            for start in (0..self.index.counts[list]).step_by(self.capacity) {
                let rows = (self.index.counts[list] - start).min(self.capacity);
                self.records.resize(rows * record_bytes, 0);
                self.index.file.read_exact(&mut self.records).map_err(io)?;
                self.vectors.clear();
                self.norms.clear();
                self.ids.clear();
                let mut local_excluded = Vec::new();
                for (local, record) in self.records.chunks_exact(record_bytes).enumerate() {
                    let id = u32::from_le_bytes(record[..4].try_into().unwrap());
                    if id as usize >= self.index.count || previous.is_some_and(|p| p >= id) {
                        return Err(invalid("invalid or unordered disk posting ID"));
                    }
                    previous = Some(id);
                    self.ids.push(id);
                    if excluded.contains(&id) {
                        local_excluded.push(local as u32);
                    }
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
                let corpus = block_corpus(
                    &self.index,
                    self.worker.corpus.inner.device.clone(),
                    self.worker.stream.device_id(),
                    self.storage.clone(),
                    rows,
                    self.manager.budget(),
                );
                self.worker.set_corpus(corpus)?;
                let neighbors = self.worker.search_excluding(query, k, &local_excluded)?;
                result.extend(neighbors.into_iter().map(|n| Neighbor {
                    id: self.ids[n.id as usize],
                    similarity: n.similarity,
                }));
                result.sort_unstable_by(|a, b| {
                    b.similarity
                        .total_cmp(&a.similarity)
                        .then_with(|| a.id.cmp(&b.id))
                });
                result.truncate(k);
                stats.rows += rows;
                stats.bytes += (rows * record_bytes) as u64;
                stats.blocks += 1;
            }
        }
        self.stats = stats;
        Ok(result)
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
