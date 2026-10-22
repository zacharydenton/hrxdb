//! Out-of-core correctness check, defaulting to a corpus larger than 16 GiB.
//! Needs an SSD destination with ~38 GB free: disk_stress NEW_INDEX_PATH [ROWS].
use hrxdb::{Device, DiskBuildOptions, DiskIndex, DiskSearchOptions};
use std::{path::PathBuf, time::Instant};

fn main() -> hrxdb::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(args.next().ok_or_else(|| {
        hrxdb::Error::Message(
            "usage: disk_stress NEW_INDEX_PATH [ROWS=12000000]; needs ~38 GB temporary space"
                .into(),
        )
    })?);
    let rows: usize = args
        .next()
        .map(|v| {
            v.parse()
                .map_err(|_| hrxdb::Error::Message("invalid row count".into()))
        })
        .unwrap_or(Ok(12_000_000))?;
    if rows < 4 {
        return Err(hrxdb::Error::Message("need at least four rows".into()));
    }
    const D: usize = 768;
    let special = [0, rows / 3, rows / 2, rows - 1];
    let build = Instant::now();
    let index = DiskIndex::build(
        &path,
        D,
        (0..rows).map(|id| {
            let mut vector = [0.0; D];
            vector[special
                .iter()
                .position(|&s| s == id)
                .map_or(0, |column| column + 1)] = 1.0;
            vector
        }),
        DiskBuildOptions {
            lists: 1,
            training_rows: 1,
            iterations: 1,
        },
    )?;
    let build_seconds = build.elapsed().as_secs_f64();
    let device = Device::open(0)?;
    let mut worker = index.searcher(
        &device,
        DiskSearchOptions {
            block_rows: 16_384,
            memory_budget: 128 * 1024 * 1024,
            prefetch: true,
            cache_bytes: 0,
        },
    )?;
    let mut searches = Vec::new();
    for (column, &id) in special.iter().enumerate() {
        let mut query = [0.0; D];
        query[column + 1] = 1.0;
        let start = Instant::now();
        let actual = worker.search(&query, 5, 1)?;
        let search_ms = start.elapsed().as_secs_f64() * 1000.0;
        let expected: Vec<u32> = std::iter::once(id as u32)
            .chain((0..rows as u32).filter(|&i| i != id as u32))
            .take(rows.min(5))
            .collect();
        assert_eq!(actual.iter().map(|n| n.id).collect::<Vec<_>>(), expected);
        assert_eq!(actual[0].similarity, 1.0);
        assert!(actual[1..].iter().all(|n| n.similarity == 0.0));
        assert_eq!(worker.stats().rows, rows);
        assert!(worker.reserved_bytes() <= 128 * 1024 * 1024);
        searches.push(serde_json::json!({
            "expected_id": id, "search_ms": search_ms,
            "rows_scored": worker.stats().rows, "payload_bytes_read": worker.stats().bytes,
            "blocks": worker.stats().blocks, "managed_bytes": worker.reserved_bytes(),
        }));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "target": device.target().as_str(), "rows": rows, "dimensions": D,
            "vector_bytes": rows as u64 * D as u64 * 2,
            "file_bytes": std::fs::metadata(&path)?.len(),
            "larger_than_16_gib": rows as u64 * D as u64 * 2 > (16u64 << 30),
            "memory_budget": 128 * 1024 * 1024, "block_rows": 16_384,
            "prefetch": true, "build_seconds": build_seconds,
            "validation": "exact IDs, deterministic zero-score ties, scores, row coverage and managed ceiling",
            "timing": "end-to-end; OS cache state is uncontrolled; not a cold-disk benchmark",
            "searches": searches,
        }))?
    );
    Ok(())
}
