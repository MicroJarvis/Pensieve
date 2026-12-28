//! Spatial selection uses the same neighborhood rules as Noise Removal.
pub use pensieve_scene::modifiers::outlier::*;

#[cfg(test)]
mod tests {
    use super::*;
    use pensieve_engine::PackedGaussians;
    use pensieve_scene::StablePointId;

    fn model(points: &[[f32; 3]]) -> PackedGaussians {
        let mut transforms = Vec::with_capacity(points.len() * 10);
        let mut sh = Vec::with_capacity(points.len() * 3);
        let opacity = vec![0.; points.len()];
        for [x, y, z] in points {
            transforms.extend([*x, *y, *z, 1., 0., 0., 0., 0., 0., 0.]);
            sh.extend([0.; 3]);
        }
        PackedGaussians::from_parts(points.len(), 1, transforms, sh, opacity).unwrap()
    }

    fn reference(
        points: &[[f32; 3]],
        visible: &[bool],
        radius: f64,
        min_neighbors: u32,
    ) -> (Vec<u32>, Vec<NeighborhoodStat>) {
        let mut words = vec![0; points.len().div_ceil(32)];
        let mut stats = Vec::new();
        for row in 0..points.len() {
            if !visible[row] {
                continue;
            }
            let mut count = 0;
            for other in 0..points.len() {
                if other == row || !visible[other] {
                    continue;
                }
                let dx = f64::from(points[row][0]) - f64::from(points[other][0]);
                let dy = f64::from(points[row][1]) - f64::from(points[other][1]);
                let dz = f64::from(points[row][2]) - f64::from(points[other][2]);
                if dx.mul_add(dx, dy.mul_add(dy, dz * dz)) <= radius * radius {
                    count += 1;
                }
            }
            let id = StablePointId(row as u64 + 1);
            stats.push(NeighborhoodStat {
                id,
                neighbor_count: count,
            });
            if count < min_neighbors {
                words[row / 32] |= 1 << (row % 32);
            }
        }
        (words, stats)
    }

    #[test]
    fn spatial_selection_matches_independent_reference_and_boundaries() {
        let points = [
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [3., 0., 0.],
            [-3., 0., 0.],
            [0., 0., 0.],
        ];
        let visible = [true, true, true, true, true, true, false];
        let ids: Vec<_> = (1..=points.len() as u64).map(StablePointId).collect();
        let parameters = model(&points);
        for (radius, min_neighbors) in [(1., 1.), (1., 3.), (2., 2.), (0.5, 1.)] {
            let query = OutlierQuery::new(radius, min_neighbors);
            let actual = select_cpu(&parameters, &visible, &ids, query).unwrap();
            let expected = reference(&points, &visible, f64::from(radius), min_neighbors as u32);
            assert_eq!(actual.words(), expected.0);
            assert_eq!(actual.stats(), expected.1);
            assert_eq!(actual.replay().radius_bits, radius.to_bits());
        }
    }

    #[test]
    fn invalid_queries_and_tail_bits_are_rejected_or_zeroed() {
        let points = vec![[0., 0., 0.]; 4097];
        let parameters = model(&points);
        let visible = vec![true; points.len()];
        let ids: Vec<_> = (1..=points.len() as u64).map(StablePointId).collect();
        let selection =
            select_cpu(&parameters, &visible, &ids, OutlierQuery::new(1., 4096.)).unwrap();
        assert_eq!(selection.count(), 0);
        assert_eq!(selection.words().len(), 129);
        assert_eq!(selection.words().last().copied().unwrap() & !1, 0);
        for query in [
            OutlierQuery::new(0., 1.),
            OutlierQuery::new(-1., 1.),
            OutlierQuery::new(f32::NAN, 1.),
            OutlierQuery::new(f32::INFINITY, 1.),
            OutlierQuery::new(1., -1.),
            OutlierQuery::new(1., f32::NAN),
            OutlierQuery::new(1., f32::INFINITY),
            OutlierQuery::new(1., 1.5),
        ] {
            assert!(validate(query).is_err(), "query should reject: {query:?}");
        }
    }

    #[test]
    fn empty_and_single_assets_have_zero_neighbor_semantics() {
        let ids = vec![StablePointId(9)];
        let single = model(&[[f32::from_bits(0x8000_0000), 0., 0.]]);
        let visible = vec![true];
        let result = select_cpu(&single, &visible, &ids, OutlierQuery::new(1., 1.)).unwrap();
        assert_eq!(
            result.stats(),
            [NeighborhoodStat {
                id: StablePointId(9),
                neighbor_count: 0,
            }]
        );
        assert_eq!(result.count(), 1);
        assert_eq!(result.words(), [1]);

        let empty = model(&[]);
        let result = select_cpu(&empty, &[], &[], OutlierQuery::new(1., 1.)).unwrap();
        assert_eq!(result.rows(), 0);
        assert_eq!(result.count(), 0);
        assert!(result.words().is_empty());
        assert!(result.stats().is_empty());
    }
}
