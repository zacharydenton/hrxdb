//! Bounded, list-grouped posting writes during construction.
use super::*;

pub(super) const BATCH_BYTES: usize = 8 * 1024 * 1024;

pub(super) fn scatter(
    records: &mut impl Read,
    labels: &mut impl Read,
    output: &File,
    cursors: &mut [u64],
    count: usize,
    record_bytes: usize,
    batch_bytes: usize,
) -> Result<usize> {
    let batch_rows = (batch_bytes / record_bytes).max(1).min(count);
    let mut input = vec![0; batch_rows * record_bytes];
    let mut order = Vec::with_capacity(batch_rows);
    let mut grouped = Vec::with_capacity(input.len());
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
            if list >= cursors.len() {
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
            grouped.clear();
            while start < order.len() && order[start].0 == list {
                let row = order[start].1;
                grouped.extend_from_slice(&input[row * record_bytes..(row + 1) * record_bytes]);
                start += 1;
            }
            output.write_all_at(&grouped, cursors[list]).map_err(io)?;
            cursors[list] += grouped.len() as u64;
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
                let mut cursors = Vec::new();
                for list in 0..lists {
                    cursors.push(expected.len() as u64);
                    for (row, &label) in labels.iter().enumerate() {
                        if label as usize == list {
                            expected.extend_from_slice(
                                &records[row * record_bytes..(row + 1) * record_bytes],
                            );
                        }
                    }
                }
                let output = Temporary::new(&std::env::temp_dir().join("hrxdb-scatter"))?;
                output.file.set_len(expected.len() as u64).map_err(io)?;
                output.file.write_all_at(&[0x5a; 19], 0).map_err(io)?;
                let label_bytes: Vec<_> = labels.iter().flat_map(|v| v.to_le_bytes()).collect();
                let writes = scatter(
                    &mut records.as_slice(),
                    &mut label_bytes.as_slice(),
                    &output.file,
                    &mut cursors,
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
                    &mut [0],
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
