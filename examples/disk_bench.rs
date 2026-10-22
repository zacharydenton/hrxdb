//! Warm-file-cache disk search benchmark. Build/compile time is excluded.
//! Run on an SSD path: disk_bench NEW_INDEX_PATH [ROWS] [DIMENSIONS] [SAMPLES] [CACHE_MIB=0] [HOT_CLUSTER].
use hrxdb::{Device, DiskBuildOptions, DiskIndex, DiskSearchOptions, DiskSearcher, Neighbor};
use std::{path::PathBuf, time::Instant};

fn row(id: usize, dimensions: usize) -> Vec<f32> {
    let mut state = (id as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
    (0..dimensions)
        .map(|column| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = (state >> 40) as f32 / (1u32 << 24) as f32 - 0.5;
            noise + if column == id % 16 { 8.0 } else { 0.0 }
        })
        .collect()
}
fn worker(
    path: &PathBuf,
    device: &Device,
    prefetch: bool,
    cache_bytes: usize,
) -> hrxdb::Result<DiskSearcher> {
    DiskIndex::open(path)?.searcher(
        device,
        DiskSearchOptions {
            block_rows: 8192,
            memory_budget: (256 * 1024 * 1024usize)
                .checked_add(cache_bytes)
                .ok_or_else(|| hrxdb::Error::Message("cache budget overflow".into()))?,
            prefetch,
            cache_bytes,
        },
    )
}
fn recall(actual: &[Neighbor], reference: &[Neighbor]) -> f64 {
    actual
        .iter()
        .filter(|a| reference.iter().any(|b| a.id == b.id))
        .count() as f64
        / reference.len() as f64
}
fn percentile(samples: &[f64], fraction: f64) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    sorted[((sorted.len() - 1) as f64 * fraction).ceil() as usize]
}
fn main() -> hrxdb::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(args.next().ok_or_else(|| {
        hrxdb::Error::Message(
            "usage: disk_bench NEW_INDEX_PATH [ROWS] [DIMENSIONS] [SAMPLES] [CACHE_MIB=0] [HOT_CLUSTER]".into(),
        )
    })?);
    let mut number = |default| -> hrxdb::Result<usize> {
        args.next()
            .map(|v| {
                v.parse()
                    .map_err(|_| hrxdb::Error::Message("expected positive integer".into()))
            })
            .unwrap_or(Ok(default))
    };
    let rows = number(131_072)?;
    let dimensions = number(384)?;
    let samples = number(7)?;
    let cache_bytes = number(0)?
        .checked_mul(1024 * 1024)
        .ok_or_else(|| hrxdb::Error::Message("cache size overflow".into()))?;
    drop(number);
    let hot_cluster = args
        .next()
        .map(|v| {
            v.parse::<usize>()
                .map_err(|_| hrxdb::Error::Message("invalid hot cluster".into()))
        })
        .transpose()?;
    if hot_cluster.is_some_and(|v| v >= 16) {
        return Err(hrxdb::Error::Message("HOT_CLUSTER must be 0..15".into()));
    }
    if rows < 256 || dimensions < 16 || samples == 0 {
        return Err(hrxdb::Error::Message(
            "need rows >= 256, dimensions >= 16, samples >= 1".into(),
        ));
    }
    let build = Instant::now();
    let index = DiskIndex::build(
        &path,
        dimensions,
        (0..rows).map(|id| row(id, dimensions)),
        DiskBuildOptions {
            lists: 16,
            training_rows: 256,
            iterations: 4,
        },
    )?;
    let build_seconds = build.elapsed().as_secs_f64();
    drop(index);
    let device = Device::open(0)?;
    let mut workers = vec![
        worker(&path, &device, false, 0)?,
        worker(&path, &device, true, 0)?,
    ];
    if cache_bytes > 0 {
        workers.push(worker(&path, &device, true, cache_bytes)?);
    }
    let queries: Vec<_> = (0..samples)
        .map(|q| {
            let id = q * 7919 + rows;
            row(hot_cluster.map_or(id, |c| id - id % 16 + c), dimensions)
        })
        .collect();
    let reference: Vec<_> = queries
        .iter()
        .map(|q| workers[0].search(q, 10, 16))
        .collect::<hrxdb::Result<_>>()?;
    let mut measurements = Vec::new();
    for probes in [1, 4, 16] {
        // Warm every query/probe/reader shape before recording timings. These
        // results measure the warm OS file cache, not cold NVMe throughput.
        for query in &queries {
            for worker in &mut workers {
                worker.search(query, 10, probes)?;
            }
        }
        let arms = workers.len();
        let mut timings = vec![Vec::new(); arms];
        let mut recalls = vec![0.0; arms];
        let mut bytes = vec![0u64; arms];
        let mut uploads = vec![0u64; arms];
        let mut hits = vec![0usize; arms];
        let mut misses = vec![0usize; arms];
        for (i, query) in queries.iter().enumerate() {
            // Rotate the first arm across samples; all GPU work stays serial.
            for turn in 0..arms {
                let mode = (i + turn) % arms;
                let worker = &mut workers[mode];
                let start = Instant::now();
                let neighbors = worker.search(query, 10, probes)?;
                timings[mode].push(start.elapsed().as_secs_f64() * 1000.0);
                recalls[mode] += recall(&neighbors, &reference[i]);
                bytes[mode] += worker.stats().bytes;
                uploads[mode] += worker.stats().uploaded_bytes;
                hits[mode] += worker.stats().cache_hits;
                misses[mode] += worker.stats().cache_misses;
            }
        }
        for mode in 0..arms {
            measurements.push(serde_json::json!({
                "prefetch": mode > 0, "cache_bytes_limit": if mode == 2 { cache_bytes } else { 0 }, "nprobe": probes,
                "cached_bytes": workers[mode].cached_bytes(),
                "managed_bytes": workers[mode].reserved_bytes(),
                "mean_cache_hits": hits[mode] as f64 / samples as f64,
                "mean_cache_misses": misses[mode] as f64 / samples as f64,
                "mean_uploaded_bytes": uploads[mode] / samples as u64,
                "p50_ms": percentile(&timings[mode], 0.5),
                "p95_ms": percentile(&timings[mode], 0.95),
                "samples_ms": timings[mode],
                "mean_recall_at_10": recalls[mode] / samples as f64,
                "mean_payload_bytes": bytes[mode] / samples as u64,
            }));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "target": device.target().as_str(), "rows": rows, "dimensions": dimensions,
            "samples": samples, "k": 10, "lists": 16, "block_rows": 8192,
            "cache": "warm OS file cache; synthetic clustered vectors",
            "build_seconds": build_seconds,
            "blocking_reserved_bytes": workers[0].reserved_bytes(),
            "prefetch_reserved_bytes": workers[1].reserved_bytes(),
            "gpu_cache_reserved_bytes": workers.get(2).map(DiskSearcher::reserved_bytes),
            "gpu_cache_limit": cache_bytes, "hot_cluster": hot_cluster,
            "measurements": measurements,
        }))?
    );
    Ok(())
}
