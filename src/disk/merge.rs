//! Merge block-local results into a bounded global top-k.
use crate::Neighbor;

fn order(a: &Neighbor, b: &Neighbor) -> std::cmp::Ordering {
    b.similarity
        .total_cmp(&a.similarity)
        .then_with(|| a.id.cmp(&b.id))
}

pub(super) fn merge(
    result: &mut Vec<Neighbor>,
    mut block: Vec<Neighbor>,
    scratch: &mut Vec<Neighbor>,
    k: usize,
) {
    // GPU ties use numerical comparisons; preserve the host's total ordering
    // even if signed zeros arrive in insertion-ID order.
    if !block.is_sorted_by(|a, b| !order(a, b).is_gt()) {
        block.sort_unstable_by(order);
    }
    scratch.clear();
    let mut left = result.iter().peekable();
    let mut right = block.iter().peekable();
    while scratch.len() < k {
        let next = match (left.peek(), right.peek()) {
            (Some(a), Some(b)) if !order(a, b).is_gt() => left.next(),
            (Some(_), Some(_)) | (None, Some(_)) => right.next(),
            (Some(_), None) => left.next(),
            (None, None) => break,
        };
        scratch.push(*next.unwrap());
    }
    std::mem::swap(result, scratch);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_full_sort_across_blocks_and_result_limits() {
        for k in [1, 10, 33, 1024] {
            let mut result = Vec::new();
            let mut scratch = Vec::new();
            let mut reference = Vec::new();
            for block in 0..40 {
                let rows: Vec<_> = (0..137)
                    .map(|i| Neighbor {
                        id: block * 137 + i,
                        similarity: match i % 11 {
                            0 => -0.0,
                            1 => 0.0,
                            _ => ((i * 79 + block * 31) % 43) as f32 - 21.0,
                        },
                    })
                    .collect();
                reference.extend_from_slice(&rows);
                reference.sort_unstable_by(order);
                reference.truncate(k);
                // Exercise both already sorted GPU results and the ordering
                // fallback, including empty blocks and exhausted input sides.
                let mut local = rows;
                local.sort_unstable_by(order);
                local.truncate(k);
                if block % 2 == 0 {
                    local.reverse();
                }
                merge(&mut result, local, &mut scratch, k);
                merge(&mut result, Vec::new(), &mut scratch, k);
                assert_eq!(result.len(), reference.len());
                for (a, b) in result.iter().zip(&reference) {
                    assert_eq!(a.id, b.id);
                    assert_eq!(a.similarity.to_bits(), b.similarity.to_bits());
                }
                assert!(result.len() <= k);
            }
        }
    }
}
