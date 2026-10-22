//! Deterministic CPU routing into physically ordered IVF lists.
pub(super) fn select(
    query: &[f32],
    centroids: &[f32],
    dimensions: usize,
    nprobe: usize,
) -> Vec<usize> {
    let count = centroids.len() / dimensions;
    debug_assert!((1..=count).contains(&nprobe));
    if nprobe == count {
        // Every list will be read regardless of its centroid score.
        return (0..count).collect();
    }
    let mut ranked: Vec<_> = centroids
        .chunks_exact(dimensions)
        .enumerate()
        .map(|(id, center)| {
            let score = query
                .iter()
                .zip(center)
                .map(|(&u, &v)| u as f64 * v as f64)
                .sum::<f64>();
            (id, score)
        })
        .collect();
    ranked.select_nth_unstable_by(nprobe, |a, b| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    });
    ranked.truncate(nprobe);
    let mut selected: Vec<_> = ranked.into_iter().map(|(id, _)| id).collect();
    // Physical order improves I/O locality; result ordering is independent.
    selected.sort_unstable();
    selected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_full_ranking_for_every_probe_count() {
        for dimensions in [1, 3, 129] {
            let query: Vec<_> = (0..dimensions).map(|i| i as f32 % 5.0 - 2.0).collect();
            for count in [1, 2, 17, 256] {
                let centroids: Vec<_> = (0..count * dimensions)
                    .map(|i| ((i * 37 + i / dimensions * 11) % 19) as f32 - 9.0)
                    .collect();
                let mut reference: Vec<_> = centroids
                    .chunks_exact(dimensions)
                    .enumerate()
                    .map(|(id, center)| {
                        let score: f64 = query
                            .iter()
                            .zip(center)
                            .map(|(&q, &c)| f64::from(q) * f64::from(c))
                            .sum();
                        (id, score)
                    })
                    .collect();
                reference.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for nprobe in 1..=count {
                    let mut expected: Vec<_> = reference[..nprobe].iter().map(|v| v.0).collect();
                    expected.sort_unstable();
                    assert_eq!(select(&query, &centroids, dimensions, nprobe), expected);
                }
            }
        }
    }

    #[test]
    fn centroid_ties_prefer_earlier_lists() {
        let centroids = vec![0.0; 1024 * 3];
        for nprobe in [1, 33, 1023, 1024] {
            assert_eq!(
                select(&[1.0, -1.0, 0.0], &centroids, 3, nprobe),
                (0..nprobe).collect::<Vec<_>>()
            );
        }
    }
}
