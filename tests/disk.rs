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
    let mut at = 40 + 4 * (8 + 3 * 4);
    for list in 0..4 {
        let count =
            u64::from_le_bytes(original[40 + list * 8..48 + list * 8].try_into().unwrap()) as usize;
        let mut previous = None;
        for _ in 0..count {
            let id = u32::from_le_bytes(original[at..at + 4].try_into().unwrap()) as usize;
            assert!(!seen[id]);
            assert!(previous.is_none_or(|p| p < id));
            seen[id] = true;
            previous = Some(id);
            at += 264;
        }
    }
    assert!(seen.into_iter().all(|v| v));
    assert_eq!(at, original.len());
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
        let index = DiskIndex::build(&path.0, dimensions, &data, options(3))?;
        let budget = 8 * 1024 * 1024;
        let mut disk = index.searcher(
            &device,
            DiskSearchOptions {
                block_rows: 257,
                memory_budget: budget,
                ..Default::default()
            },
        )?;
        for query in [&data[0], &data[123], &data[776]] {
            let expected = resident.search(query, 33)?;
            let actual = disk.search(query, 33, 3)?;
            assert_eq!(actual, expected);
            assert_eq!(disk.stats().rows, data.len());
            assert!(disk.reserved_bytes() <= budget);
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
    let mut records: Vec<_> = b[40 + 4 * (8 + 3 * 4)..]
        .as_chunks::<264>()
        .0
        .iter()
        .map(|r| r.as_slice())
        .collect();
    records.sort_unstable_by_key(|r| u32::from_le_bytes(r[..4].try_into().unwrap()));
    assert_eq!(a[40 + 8 + 3 * 4..], records.concat());
    Ok(())
}
