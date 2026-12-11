//! Disk index construction, validation, and hardware search checks.
use hrxdb::{Corpus, Device, DiskBuildOptions, DiskIndex, DiskSearchOptions};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TestFile(PathBuf);
impl TestFile {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(std::env::temp_dir().join(format!(
            "hrxdb-disk-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )))
    }
}
impl Drop for TestFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn options(lists: usize) -> DiskBuildOptions {
    DiskBuildOptions {
        lists,
        training_rows: 32,
        iterations: 3,
    }
}
fn rows() -> Vec<[f32; 3]> {
    (0..2057)
        .map(|i| match i % 7 {
            0 => [1.0, 0.0, 0.0],
            1 => [-1.0, 0.0, 0.0],
            _ => [
                ((i * 37 % 101) as f32 - 50.0) / 13.0,
                (i % 17) as f32 - 8.0,
                0.5,
            ],
        })
        .collect()
}

#[test]
fn disk_build_roundtrip_and_publication() -> hrxdb::Result<()> {
    let path = TestFile::new();
    let data = rows();
    let index = DiskIndex::build(&path.0, 3, &data, options(4))?;
    assert_eq!(
        (index.len(), index.dimensions(), index.lists()),
        (2057, 3, 4)
    );
    let original = std::fs::read(&path.0).unwrap();
    assert!(DiskIndex::build(&path.0, 3, &data, options(4)).is_err());
    assert_eq!(std::fs::read(&path.0).unwrap(), original);
    let index = DiskIndex::open(&path.0)?;
    assert_eq!(index.len(), data.len());
    // IDs remain strictly increasing within each list and occur once overall.
    let mut seen = vec![false; data.len()];
    let lists = postings(&original, 4);
    for records in &lists {
        let mut previous = None;
        for record in records {
            let id = u32::from_le_bytes(record[..4].try_into().unwrap()) as usize;
            assert!(!seen[id]);
            assert!(previous.is_none_or(|p| p < id));
            seen[id] = true;
            previous = Some(id);
        }
    }
    assert!(seen.into_iter().all(|v| v));
    Ok(())
}

#[test]
fn malformed_disk_files_and_invalid_builds() -> hrxdb::Result<()> {
    let path = TestFile::new();
    DiskIndex::build(&path.0, 3, [[1.0, 0.0, 0.0]], options(1))?;
    let original = std::fs::read(&path.0).unwrap();
    for (offset, value) in [
        (0, 0u64),
        (8, 0),
        (8, 16385),
        (16, 0),
        (24, 0),
        (24, u64::MAX),
        (32, 0),
        (32, 65537),
        (40, 2),
    ] {
        let mut bytes = original.clone();
        bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        std::fs::write(&path.0, bytes).unwrap();
        assert!(
            DiskIndex::open(&path.0).is_err(),
            "offset {offset}, value {value}"
        );
    }
    for length in [0, 7, 39, original.len() - 1] {
        std::fs::write(&path.0, &original[..length]).unwrap();
        assert!(DiskIndex::open(&path.0).is_err());
    }
    let mut bad = original.clone();
    bad[48..52].copy_from_slice(&f32::NAN.to_le_bytes());
    std::fs::write(&path.0, bad).unwrap();
    assert!(DiskIndex::open(&path.0).is_err());
    let absent = TestFile::new();
    for row in [[0.0; 3], [f32::NAN, 0.0, 1.0], [1.0, f32::INFINITY, 0.0]] {
        assert!(DiskIndex::build(&absent.0, 3, [row], options(1)).is_err());
        assert!(!absent.0.exists());
    }
    assert!(DiskIndex::build(&absent.0, 3, [[1.0; 3]], options(2)).is_err());
    assert!(DiskIndex::build(&absent.0, 3, std::iter::empty::<[f32; 3]>(), options(1)).is_err());
    assert!(!absent.0.exists());
    Ok(())
}

#[test]
#[ignore = "requires gfx906 or gfx1151"]
fn disk_exact_matches_resident_across_blocks_lists_ties_and_exclusions() -> hrxdb::Result<()> {
    let path = TestFile::new();
    let device = Device::open(0)?;
    let data = rows();
    let corpus = Corpus::build(&device, 3, &data)?;
    let mut resident = corpus.searcher()?;
    let index = DiskIndex::build(&path.0, 3, &data, options(4))?;
    let budget = 16 * 1024 * 1024;
    let mut disk = index.searcher(
        &device,
        DiskSearchOptions {
            block_rows: 256,
            memory_budget: budget,
            ..Default::default()
        },
    )?;
    disk.search(&[1.0, 0.0, 0.0], 5, 4)?;
    let initial = disk.reserved_bytes();
    for q in [[1.0, 0.0, 0.0], [-1.0, -0.1, -0.5], [0.0, 1.0, 0.0]] {
        for k in [1, 5, 32, 33, 1024] {
            for exclusions in [
                vec![],
                vec![0, 7, 14, 0, 2056],
                (0..data.len() as u32).collect(),
            ] {
                let expected = resident.search_excluding(&q, k, &exclusions)?;
                let actual = disk.search_excluding(&q, k, 4, &exclusions)?;
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(&expected) {
                    assert_eq!(a.id, b.id, "k={k}, query={q:?}");
                    assert!((a.similarity - b.similarity).abs() < 1e-6);
                }
                assert_eq!(disk.stats().rows, data.len());
                assert_eq!(disk.stats().bytes, (data.len() * 264) as u64);
                assert!(disk.stats().blocks > 4);
                assert_eq!(disk.reserved_bytes(), initial);
                assert!(disk.reserved_bytes() <= budget);
            }
        }
    }
    let approximate = disk.search(&[1.0, 0.0, 0.0], 5, 1)?;
    assert_eq!(
        approximate.iter().map(|n| n.id).collect::<Vec<_>>(),
        vec![0, 7, 14, 21, 28]
    );
    assert!(disk.stats().rows < data.len());
    assert!(disk.search(&[0.0; 3], 5, 1).is_err());
    assert!(disk.search(&[1.0; 3], 0, 1).is_err());
    assert!(disk.search(&[1.0; 3], 5, 0).is_err());
    assert!(disk.search(&[1.0; 3], 5, 5).is_err());
    assert!(disk.search_excluding(&[1.0; 3], 5, 4, &[2057]).is_err());
    let index = DiskIndex::open(&path.0)?;
    assert!(
        index
            .searcher(
                &device,
                DiskSearchOptions {
                    block_rows: 256,
                    memory_budget: 1024,
                    ..Default::default()
                }
            )
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires gfx906 or gfx1151"]
fn disk_search_preserves_wide_dimensions_and_budget() -> hrxdb::Result<()> {
    let device = Device::open(0)?;
    for dimensions in [129, 384, 768] {
        let path = TestFile::new();
        let data: Vec<Vec<f32>> = (0..777)
            .map(|i| {
                (0..dimensions)
                    .map(|j| ((i * 37 + j * 19) % 101) as f32 - 49.75)
                    .collect()
            })
            .collect();
        let mut resident = Corpus::build(&device, dimensions, &data)?.searcher()?;
        DiskIndex::build(&path.0, dimensions, &data, options(3))?;
        let budget = 8 * 1024 * 1024;
        for cache_bytes in [0, 4 * 1024 * 1024] {
            let mut disk = DiskIndex::open(&path.0)?.searcher(
                &device,
                DiskSearchOptions {
                    block_rows: 257,
                    memory_budget: budget,
                    cache_bytes,
                    ..Default::default()
                },
            )?;
            for (iteration, query) in [&data[0], &data[123], &data[776]].into_iter().enumerate() {
                let expected = resident.search(query, 33)?;
                let actual = disk.search(query, 33, 3)?;
                assert_eq!(actual, expected);
                assert_eq!(disk.stats().rows, data.len());
                assert!(disk.reserved_bytes() <= budget);
                if cache_bytes > 0 && iteration > 0 {
                    assert_eq!(disk.stats().cache_misses, 0);
                    assert_eq!(disk.stats().uploaded_bytes, 0);
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx906 or gfx1151"]
fn prefetch_matches_blocking_for_probes_ties_and_exclusions() -> hrxdb::Result<()> {
    let path = TestFile::new();
    let device = Device::open(0)?;
    DiskIndex::build(&path.0, 3, rows(), options(4))?;
    let worker = |prefetch| {
        DiskIndex::open(&path.0)?.searcher(
            &device,
            DiskSearchOptions {
                block_rows: 256,
                memory_budget: 16 * 1024 * 1024,
                prefetch,
                cache_bytes: 0,
            },
        )
    };
    let mut blocking = worker(false)?;
    let mut prefetch = worker(true)?;
    for probes in [1, 2, 4] {
        for k in [1, 33, 1024] {
            for query in [[1.0, 0.0, 0.0], [-1.0, -0.1, -0.5]] {
                let expected = blocking.search_excluding(&query, k, probes, &[0, 7, 2056])?;
                let actual = prefetch.search_excluding(&query, k, probes, &[0, 7, 2056])?;
                assert_eq!(actual, expected);
                assert_eq!(prefetch.stats().rows, blocking.stats().rows);
                assert_eq!(prefetch.stats().bytes, blocking.stats().bytes);
                assert_eq!(prefetch.reserved_bytes(), blocking.reserved_bytes());
            }
        }
    }
    Ok(())
}

/// Each list's records -- id, inverse norm, padded 128-wide FP16 row -- read
/// back from its columns: the list's ids, then its norms, then its vectors.
fn postings(file: &[u8], lists: usize) -> Vec<Vec<Vec<u8>>> {
    const VECTOR: usize = 256;
    let mut at = 40 + lists * (8 + 3 * 4);
    let mut out = Vec::with_capacity(lists);
    for list in 0..lists {
        let n = u64::from_le_bytes(file[40 + list * 8..48 + list * 8].try_into().unwrap()) as usize;
        let (ids, norms, vectors) = (at, at + n * 4, at + n * 8);
        out.push(
            (0..n)
                .map(|row| {
                    [
                        &file[ids + row * 4..ids + row * 4 + 4],
                        &file[norms + row * 4..norms + row * 4 + 4],
                        &file[vectors + row * VECTOR..vectors + (row + 1) * VECTOR],
                    ]
                    .concat()
                })
                .collect(),
        );
        at += n * (8 + VECTOR);
    }
    assert_eq!(at, file.len());
    out
}

#[test]
fn single_list_copy_preserves_the_partitioned_posting_payload() -> hrxdb::Result<()> {
    let one = TestFile::new();
    let partitioned = TestFile::new();
    let data = rows();
    DiskIndex::build(
        &one.0,
        3,
        &data,
        DiskBuildOptions {
            lists: 1,
            training_rows: 1,
            iterations: 1,
        },
    )?;
    DiskIndex::build(&partitioned.0, 3, &data, options(4))?;
    let a = std::fs::read(&one.0)?;
    let b = std::fs::read(&partitioned.0)?;
    let mut records: Vec<_> = postings(&b, 4).concat();
    records.sort_unstable_by_key(|r| u32::from_le_bytes(r[..4].try_into().unwrap()));
    assert_eq!(postings(&a, 1).concat(), records);
    Ok(())
}

#[test]
#[ignore = "requires gfx906 or gfx1151"]
fn gpu_block_cache_preserves_results_and_avoids_reads_and_uploads() -> hrxdb::Result<()> {
    let path = TestFile::new();
    let device = Device::open(0)?;
    let data = rows();
    DiskIndex::build(&path.0, 3, &data, options(4))?;
    let mut reference = Corpus::build(&device, 3, &data)?.searcher()?;
    for prefetch in [false, true] {
        let mut disk = DiskIndex::open(&path.0)?.searcher(
            &device,
            DiskSearchOptions {
                block_rows: 256,
                memory_budget: 16 * 1024 * 1024,
                prefetch,
                cache_bytes: 4 * 1024 * 1024,
            },
        )?;
        let query = [1.0, 0.0, 0.0];
        assert_eq!(disk.search(&query, 5, 4)?, reference.search(&query, 5)?);
        assert_eq!(disk.stats().cache_hits, 0);
        assert_eq!(disk.stats().cache_misses, disk.stats().blocks);
        assert!(disk.cached_bytes() > 0);
        let after_cold = disk.reserved_bytes();
        for query in [query, [-1.0, -0.1, -0.5]] {
            for k in [1, 33, 1024] {
                let excluded = [0, 7, 14, 2056];
                assert_eq!(
                    disk.search_excluding(&query, k, 4, &excluded)?,
                    reference.search_excluding(&query, k, &excluded)?
                );
                assert_eq!(disk.stats().rows, data.len());
                assert_eq!(disk.stats().cache_hits, disk.stats().blocks);
                assert_eq!(disk.stats().cache_misses, 0);
                assert_eq!(disk.stats().bytes, 0);
                assert_eq!(disk.stats().uploaded_bytes, 0);
                assert_eq!(disk.stats().cache_evictions, 0);
                assert_eq!(disk.reserved_bytes(), after_cold);
            }
        }
        let cached = disk.cached_bytes();
        disk.clear_cache()?;
        assert_eq!(disk.cached_bytes(), 0);
        assert_eq!(disk.reserved_bytes(), after_cold - cached);
        assert_eq!(disk.search(&query, 5, 4)?, reference.search(&query, 5)?);
        assert!(disk.stats().bytes > 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx906 or gfx1151"]
fn gpu_cache_eviction_and_budget_pressure_fall_back_to_streaming() -> hrxdb::Result<()> {
    let path = TestFile::new();
    let device = Device::open(0)?;
    let data = rows();
    DiskIndex::build(&path.0, 3, &data, options(4))?;
    let mut reference = Corpus::build(&device, 3, &data)?.searcher()?;
    let slot = 256 * (128 * 2 + 4);
    let mut streaming = DiskIndex::open(&path.0)?.searcher(
        &device,
        DiskSearchOptions {
            block_rows: 256,
            memory_budget: 1024 * 1024,
            prefetch: true,
            cache_bytes: 0,
        },
    )?;
    // Two slots force eviction, pins, and mixed cached/uncached reader jobs.
    let mut disk = DiskIndex::open(&path.0)?.searcher(
        &device,
        DiskSearchOptions {
            block_rows: 256,
            memory_budget: 1024 * 1024,
            prefetch: true,
            cache_bytes: slot * 2,
        },
    )?;
    let mut observed_hits = 0;
    let mut observed_evictions = 0;
    for query in [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ] {
        for probes in [1, 4] {
            let expected = if probes == 4 {
                Some(reference.search(&query, 33)?)
            } else {
                None
            };
            let actual = disk.search(&query, 33, probes)?;
            assert_eq!(actual, streaming.search(&query, 33, probes)?);
            if let Some(expected) = expected {
                assert_eq!(actual, expected);
            }
            observed_hits += disk.stats().cache_hits;
            observed_evictions += disk.stats().cache_evictions;
            assert!(disk.cached_bytes() <= slot * 2);
            assert!(disk.reserved_bytes() <= 1024 * 1024);
            assert_eq!(
                disk.stats().cache_hits + disk.stats().cache_misses,
                disk.stats().blocks
            );
        }
    }
    assert!(observed_hits > 0);
    assert!(observed_evictions > 0);
    // A cache limit larger than the total managed ceiling must not make search
    // fail: warm staging/workspace take priority over opportunistic admission.
    let mut constrained = DiskIndex::open(&path.0)?.searcher(
        &device,
        DiskSearchOptions {
            block_rows: 256,
            memory_budget: 160 * 1024,
            prefetch: true,
            cache_bytes: 16 * 1024 * 1024,
        },
    )?;
    for _ in 0..2 {
        assert_eq!(
            constrained.search(&[1.0, 0.0, 0.0], 5, 4)?,
            reference.search(&[1.0, 0.0, 0.0], 5)?
        );
        assert!(constrained.reserved_bytes() <= 160 * 1024);
        assert_eq!(constrained.cached_bytes(), 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx906 or gfx1151"]
fn a_short_first_list_does_not_crowd_out_larger_uploads() -> hrxdb::Result<()> {
    let path = TestFile::new();
    let device = Device::open(0)?;
    let data: Vec<_> = (0..602)
        .map(|i| {
            if i < 600 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            }
        })
        .collect();
    DiskIndex::build(
        &path.0,
        3,
        &data,
        DiskBuildOptions {
            lists: 2,
            training_rows: 602,
            iterations: 4,
        },
    )?;
    let mut reference = Corpus::build(&device, 3, &data)?.searcher()?;
    let mut disk = DiskIndex::open(&path.0)?.searcher(
        &device,
        DiskSearchOptions {
            block_rows: 256,
            memory_budget: 180 * 1024,
            prefetch: true,
            cache_bytes: 4 * 1024 * 1024,
        },
    )?;
    for query in [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]] {
        let actual = disk.search(&query, 2, 1)?;
        assert_eq!(actual, reference.search(&query, 2)?);
        assert!(disk.reserved_bytes() <= 180 * 1024);
    }
    assert_eq!(disk.cached_bytes(), 0);
    Ok(())
}
