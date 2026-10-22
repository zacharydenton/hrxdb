//! Build an IVF file without a GPU, then search with a bounded GPU working set.
use hrxdb::{Device, DiskBuildOptions, DiskIndex, DiskSearchOptions};
fn main() -> hrxdb::Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| hrxdb::Error::Message("usage: disk_search NEW_INDEX_PATH".into()))?;
    let index = DiskIndex::build(
        path,
        3,
        (0..4096).map(|i| [((i * 37 % 101) as f32 - 50.0), (i % 17) as f32 - 8.0, 0.5]),
        DiskBuildOptions {
            lists: 8,
            training_rows: 256,
            iterations: 4,
        },
    )?;
    let lists = index.lists();
    let device = Device::open(0)?;
    let mut worker = index.searcher(&device, DiskSearchOptions::default())?;
    for probes in [1, lists] {
        let neighbors = worker.search(&[1.0, 0.0, 0.0], 5, probes)?;
        println!("nprobe={probes}: {neighbors:?}; {:?}", worker.stats());
    }
    println!("managed allocation bytes: {}", worker.reserved_bytes());
    Ok(())
}
