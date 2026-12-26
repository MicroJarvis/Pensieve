use super::*;

fn model(ids: &[u64], high: u64, positions: &[f32], revision: u64) -> Model {
    let mut transforms = vec![[0.; 10]; ids.len()];
    for (t, &x) in transforms.iter_mut().zip(positions) {
        t[0] = x;
        t[3] = 1.;
    }
    Model {
        version: Version {
            asset: 19,
            topology: revision,
            data: revision + 5,
        },
        ids: ids.to_vec(),
        last_issued: high,
        parameters: PackedGaussians::from_parts(
            ids.len(),
            16,
            transforms.into_flattened(),
            vec![-0.; 48 * ids.len()],
            vec![1.; ids.len()],
        )
        .unwrap(),
    }
}

#[test]
fn identical_inputs_two_parents_nonmonotone_ids_and_retired_high_water() {
    // The append order is old row 2 then 0. Both children land before
    // their parents. No source is recoverable by matching numeric values.
    let before = model(&[9, 4, 6, 1], 99, &[0.; 4], 2);
    let mid = model(&[9, 6, 1, 100, 101], 101, &[-2., -1., 0., 1., 2.], 3);
    let after = model(&[101, 100, 1, 9, 6], 101, &[2., 1., 0., -2., -1.], 4);
    let trace = Refinement::capture(
        before,
        Operation {
            kept: &[0, 2, 3],
            parents: &[2, 0],
            parameters: &mid.parameters,
            order: &[4, 3, 2, 0, 1],
        },
        after,
    )
    .unwrap();
    let e = trace.event();
    assert_eq!(e.old_to_new, [vec![0, 3], vec![], vec![1, 4], vec![2]]);
    assert_eq!(e.deleted[0].source, Point { row: 1, id: 4 });
    assert_eq!(e.rows[0].source, Point { row: 0, id: 9 });
    assert_eq!(e.rows[1].source, Point { row: 2, id: 6 });
    assert_eq!(e.splits[0].retained.row, 4);
    assert_eq!(e.splits[0].child.row, 1);
    assert_eq!(e.splits[1].retained.row, 3);
    assert_eq!(e.splits[1].child.row, 0);
    let prior = trace.replay(e, e.after).unwrap();
    assert_eq!(prior.last_issued, 99);
    assert_eq!(prior.ids, [9, 4, 6, 1]);
    assert_eq!(trace.replay(e, e.before).unwrap().ids, [101, 100, 1, 9, 6]);
    let mut bad = e.clone();
    bad.rows[0].opacity_xor ^= 1;
    assert_eq!(trace.replay(&bad, e.after).unwrap_err(), Error::Parameters);
    let mut stale = e.before;
    stale.asset += 1;
    assert_eq!(trace.replay(e, stale).unwrap_err(), Error::Version);
}

#[test]
fn reject_bad_observations_before_publication() {
    let mid = model(&[3, 2, 4], 4, &[0., -1., 1.], 2);
    let check = |kept: &[usize], parent, order: &[usize], ids: &[u64], xs: &[f32]| {
        Refinement::capture(
            model(&[3, 2, 1], 3, &[0.; 3], 1),
            Operation {
                kept,
                parents: &[parent],
                parameters: &mid.parameters,
                order,
            },
            model(ids, 4, xs, 2),
        )
        .unwrap_err()
    };
    let keys = &[3, 2, 4];
    let xs = &[0., -1., 1.];
    let order = &[0, 1, 2];
    assert_eq!(check(&[1, 0], 1, order, keys, xs), Error::Reorder);
    assert_eq!(check(&[0, 0], 1, order, keys, xs), Error::InvalidSource);
    assert_eq!(check(&[0, 1], 2, order, keys, xs), Error::InvalidParent);
    assert_eq!(check(&[0, 1], 1, &[2, 1, 2], keys, xs), Error::Reorder);
    assert_eq!(
        check(&[0, 1], 1, order, &[3, 4, 2], xs),
        Error::InvalidIdentity
    );
    assert_eq!(check(&[0, 1], 1, order, &[3, 2, 2], xs), Error::DuplicateId);
    assert_eq!(
        check(&[0, 1], 1, order, keys, &[-0., -1., 1.]),
        Error::Parameters
    );
}

#[test]
fn deletion_only_and_reorder_only_are_distinct() {
    for (kept, order, ids) in [
        (vec![0], vec![0], vec![1]),
        (vec![0, 1], vec![1, 0], vec![2, 1]),
    ] {
        let before = model(&[1, 2], 2, &[1., 2.], 0);
        let middle = before.parameters.gather(&kept).unwrap();
        let after = model(
            &ids,
            2,
            &ids.iter().map(|x| *x as f32).collect::<Vec<_>>(),
            1,
        );
        let trace = Refinement::capture(
            before,
            Operation {
                kept: &kept,
                parents: &[],
                parameters: &middle,
                order: &order,
            },
            after,
        )
        .unwrap();
        assert_eq!(trace.event().deleted.len(), 2 - ids.len());
        assert!(trace.event().rows.iter().all(|r| r.role == Role::Survivor));
    }
}
