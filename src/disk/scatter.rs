//! Bounded, list-grouped posting writes during construction.
use super::*;

pub(super) const BATCH_BYTES: usize = 8 * 1024 * 1024;

/// Where each list's region starts, how many rows it holds, and how many of
/// them have been written. A region is the list's ids, then its inverse norms,
/// then its vectors, each in row order.
pub(super) struct Lists<'a> {
    pub(super) bases: &'a [u64],
    pub(super) counts: &'a [usize],
    pub(super) filled: Vec<usize>,
}

/// Write spooled records -- id, inverse norm, vector -- into their lists'
/// columns, a batch at a time. Returns the runs written, each one write per
/// column.
pub(super) fn scatter(
    records: &mut impl Read,
    labels: &mut impl Read,
    output: &File,
    lists: &mut Lists,
    count: usize,
    record_bytes: usize,
    batch_bytes: usize,
) -> Result<usize> {
    let vector_bytes = record_bytes - 8;
    let batch_rows = (batch_bytes / record_bytes).max(1).min(count);
    let mut input = vec![0; batch_rows * record_bytes];
    let mut order = Vec::with_capacity(batch_rows);
    let mut ids = Vec::with_capacity(batch_rows * 4);
    let mut norms = Vec::with_capacity(batch_rows * 4);
    let mut vectors = Vec::with_capacity(batch_rows * vector_bytes);
    let mut writes = 0;
    let mut remaining = count;
    while remaining > 0 {
        let rows = remaining.min(batch_rows);
        records
            .read_exact(&mut input[..rows * record_bytes])
            .map_err(io)?;
        order.clear();
        for row in 0..rows {
            let mut label = [0; 4];
            labels.read_exact(&mut label).map_err(io)?;
            let list = u32::from_le_bytes(label) as usize;
            if list >= lists.bases.len() {
                return Err(invalid("invalid posting assignment"));
            }
            order.push((list, row));
        }
        // The input position breaks ties, preserving insertion-ID order both
        // within a batch and across batches appended to each list's cursor.
        order.sort_unstable();
        let mut start = 0;
        while start < order.len() {
            let list = order[start].0;
            ids.clear();
            norms.clear();
            vectors.clear();
            while start < order.len() && order[start].0 == list {
                let record = &input[order[start].1 * record_bytes..][..record_bytes];
                ids.extend_from_slice(&record[..4]);
                norms.extend_from_slice(&record[4..8]);
                vectors.extend_from_slice(&record[8..]);
                start += 1;
            }
            let (base, n, at) = (
                lists.bases[list],
                lists.counts[list] as u64,
                lists.filled[list] as u64,
            );
            let run = ids.len() / 4;
            if at + run as u64 > n {
                return Err(invalid("posting list overflow"));
            }
            output.write_all_at(&ids, base + at * 4).map_err(io)?;
            output
                .write_all_at(&norms, base + n * 4 + at * 4)
                .map_err(io)?;
            output
                .write_all_at(&vectors, base + n * 8 + at * vector_bytes as u64)
                .map_err(io)?;
            lists.filled[list] += run;
            writes += 1;
        }
        remaining -= rows;
    }
    Ok(writes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_postings_match_row_scatter_with_bounded_writes() -> Result<()> {
        for record_bytes in [8, 264, 1544] {
            for batch_rows in [1, 7, 64, 1024] {
                let count = 259usize;
                let lists = 5;
                let labels: Vec<_> = (0..count).map(|i| (i * 17 % (lists - 1)) as u32).collect();
                let records: Vec<_> = (0..count * record_bytes)
                    .map(|i| (i.wrapping_mul(37) % 251) as u8)
                    .collect();
                let mut expected = vec![0x5a; 19];
                let mut bases = Vec::new();
                let mut counts = Vec::new();
                for list in 0..lists {
                    bases.push(expected.len() as u64);
                    let rows: Vec<_> = (0..count)
                        .filter(|&row| labels[row] as usize == list)
                        .map(|row| &records[row * record_bytes..(row + 1) * record_bytes])
                        .collect();
                    counts.push(rows.len());
                    for range in [0..4, 4..8, 8..record_bytes] {
                        for record in &rows {
                            expected.extend_from_slice(&record[range.clone()]);
                        }
                    }
                }
                let mut layout = Lists {
                    bases: &bases,
                    counts: &counts,
                    filled: vec![0; lists],
                };
                let output = Temporary::new(&std::env::temp_dir().join("hrxdb-scatter"))?;
                output.file.set_len(expected.len() as u64).map_err(io)?;
                output.file.write_all_at(&[0x5a; 19], 0).map_err(io)?;
                let label_bytes: Vec<_> = labels.iter().flat_map(|v| v.to_le_bytes()).collect();
                let writes = scatter(
                    &mut records.as_slice(),
                    &mut label_bytes.as_slice(),
                    &output.file,
                    &mut layout,
                    count,
                    record_bytes,
                    batch_rows * record_bytes,
                )?;
                assert!(writes <= count.min(count.div_ceil(batch_rows) * (lists - 1)));
                let actual = std::fs::read(&output.path).map_err(io)?;
                assert_eq!(actual, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn scatter_rejects_truncated_input_and_invalid_assignments() -> Result<()> {
        let output = Temporary::new(&std::env::temp_dir().join("hrxdb-scatter-error"))?;
        for (records, labels) in [
            (&[0u8; 7][..], &[0u8; 4][..]),
            (&[0; 8], &[0; 3]),
            (&[0; 8], &[1, 0, 0, 0]),
        ] {
            assert!(
                scatter(
                    &mut &records[..],
                    &mut &labels[..],
                    &output.file,
                    &mut Lists {
                        bases: &[0],
                        counts: &[1],
                        filled: vec![0],
                    },
                    1,
                    8,
                    1
                )
                .is_err()
            );
        }
        Ok(())
    }
}
