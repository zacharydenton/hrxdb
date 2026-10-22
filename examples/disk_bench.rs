//! Warm-file-cache disk search benchmark. Build/compile time is excluded.
//! Run on an SSD path: disk_bench NEW_INDEX_PATH [ROWS] [DIMENSIONS] [SAMPLES].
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
fn worker(path: &PathBuf, device: &Device, prefetch: bool) -> hrxdb::Result<DiskSearcher> {
    DiskIndex::open(path)?.searcher(
        device,
        DiskSearchOptions {
            block_rows: 8192,
            memory_budget: 256 * 1024 * 1024,
            prefetch,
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
            "usage: disk_bench NEW_INDEX_PATH [ROWS] [DIMENSIONS] [SAMPLES]".into(),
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
    let mut blocking = worker(&path, &device, false)?;
    let mut prefetch = worker(&path, &device, true)?;
    let queries: Vec<_> = (0..samples)
        .map(|q| row(q * 7919 + rows, dimensions))
        .collect();
    let reference: Vec<_> = queries
        .iter()
        .map(|q| blocking.search(q, 10, 16))
        .collect::<hrxdb::Result<_>>()?;
    let mut measurements = Vec::new();
    for probes in [1, 4, 16] {
        // Warm every query/probe/reader shape before recording timings. These
        // results measure the warm OS file cache, not cold NVMe throughput.
        for query in &queries {
            blocking.search(query, 10, probes)?;
            prefetch.search(query, 10, probes)?;
        }
        let mut timings = [Vec::new(), Vec::new()];
        let mut recalls = [0.0; 2];
        let mut bytes = [0u64; 2];
        for (i, query) in queries.iter().enumerate() {
            for mode in if i % 2 == 0 { [0, 1] } else { [1, 0] } {
                let worker = if mode == 0 {
                    &mut blocking
                } else {
                    &mut prefetch
                };
                let start = Instant::now();
                let neighbors = worker.search(query, 10, probes)?;
                timings[mode].push(start.elapsed().as_secs_f64() * 1000.0);
                recalls[mode] += recall(&neighbors, &reference[i]);
                bytes[mode] += worker.stats().bytes;
            }
        }
        for mode in 0..2 {
            measurements.push(serde_json::json!({
                "prefetch": mode == 1, "nprobe": probes,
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
            "blocking_reserved_bytes": blocking.reserved_bytes(),
            "prefetch_reserved_bytes": prefetch.reserved_bytes(),
            "measurements": measurements,
        }))?
    );
    Ok(())
}
