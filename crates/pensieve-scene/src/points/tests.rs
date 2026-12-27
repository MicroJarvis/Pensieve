use super::*;
use crate::SceneNodeId;
use std::collections::BTreeMap;

const ASSET: AssetId = AssetId(7);
const START: u64 = u32::MAX as u64 - 1;

fn pack(k: usize, n: usize, seed: u32) -> PackedGaussians {
    let values = |width: usize, offset: u32| {
        (0..n * width)
            .map(|i| {
                let bits = match i % 13 {
                    0 => 0x8000_0000,
                    1 => 0x7fc0_0000 | i as u32,
                    _ => seed.wrapping_add(i as u32).wrapping_mul(0x9e37_79b9),
                };
                f32::from_bits(bits ^ offset)
            })
            .collect()
    };
    PackedGaussians::from_parts(
        n,
        k,
        values(10, 0),
        values(3 * k, 0x1234),
        values(1, 0x8000_0000),
    )
    .unwrap()
}

fn table(n: usize, last: u64) -> AssetPoints {
    AssetPoints::new(ASSET, pack(1, n, 1), EditMasks::new(n).unwrap(), last).unwrap()
}

fn simple_pack(n: usize, seed: f32) -> PackedGaussians {
    let transforms = (0..n)
        .flat_map(|i| {
            let mut row = [0.; 10];
            row[0] = seed + i as f32;
            row[3] = 1.;
            row
        })
        .collect();
    PackedGaussians::from_parts(n, 1, transforms, vec![seed; n * 3], vec![seed; n]).unwrap()
}

fn model(points: &AssetPoints) -> pensieve_engine::refinement::Model {
    let version = points.version();
    pensieve_engine::refinement::Model {
        version: pensieve_engine::refinement::Version {
            asset: version.asset.0,
            topology: version.topology,
            data: version.data,
        },
        ids: (0..points.parameters().len())
            .map(|row| points.point_at(version, row).unwrap().id.0)
            .collect(),
        last_issued: points.last_issued(),
        parameters: points.parameters().clone(),
    }
}

fn split_once(
    points: &AssetPoints,
    kept: &[usize],
    parent: usize,
    order: &[usize],
) -> pensieve_engine::refinement::Refinement {
    use pensieve_engine::refinement::{Operation, Refinement, Version};

    let before = model(points);
    let mut intermediate = points
        .parameters()
        .gather(
            &kept
                .iter()
                .copied()
                .chain(std::iter::once(parent))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let (mut transforms, sh, opacity) = intermediate.into_parts();
    let parent_slot = kept.iter().position(|&row| row == parent).unwrap();
    transforms[parent_slot * 10] += 0.5;
    intermediate = PackedGaussians::from_parts(
        kept.len() + 1,
        points.parameters().sh_count(),
        transforms,
        sh,
        opacity,
    )
    .unwrap();
    let after_parameters = intermediate.gather(order).unwrap();
    let mut slot_ids = kept.iter().map(|&row| before.ids[row]).collect::<Vec<_>>();
    slot_ids.push(before.last_issued + 1);
    let after_ids = order.iter().map(|&slot| slot_ids[slot]).collect::<Vec<_>>();
    let after = pensieve_engine::refinement::Model {
        version: Version {
            asset: before.version.asset,
            topology: before.version.topology + 1,
            data: before.version.data + 2,
        },
        ids: after_ids,
        last_issued: before.last_issued + 1,
        parameters: after_parameters,
    };
    Refinement::capture(
        before,
        Operation {
            kept,
            parents: &[parent],
            parameters: &intermediate,
            order,
        },
        after,
    )
    .unwrap()
}

#[derive(Debug, PartialEq)]
struct Row {
    transform: Vec<u32>,
    sh: Vec<u32>,
    opacity: u32,
    selected: bool,
    visible: bool,
}

fn row(p: &PackedGaussians, i: usize, selected: bool, visible: bool) -> Row {
    let width = p.sh_count() * 3;
    let bits = |src: &[f32]| src.iter().map(|x| x.to_bits()).collect();
    Row {
        transform: bits(&p.transforms()[10 * i..10 * (i + 1)]),
        sh: bits(&p.sh()[width * i..width * (i + 1)]),
        opacity: p.opacity_logits()[i].to_bits(),
        selected,
        visible,
    }
}

// The oracle retains original row bits by numeric ID, and tracks order
// separately. Decode actual words directly, without using the mask getter.
fn verify(points: &AssetPoints, k: usize, order: &[u64], expected: &BTreeMap<u64, Row>) {
    let v = points.version();
    let p = points.parameters();
    assert_eq!(p.sh_count(), k);
    assert_eq!(p.len(), order.len());
    assert_eq!(points.masks().len(), order.len());
    assert_eq!(points.rows.len(), order.len());
    assert_eq!(expected.len(), order.len());
    for mask in [Mask::Selection, Mask::Visibility] {
        let words = points.masks().words(mask);
        assert_eq!(words.len(), order.len().div_ceil(32));
        if !order.len().is_multiple_of(32) {
            assert_eq!(words.last().unwrap() >> (order.len() % 32), 0);
        }
    }
    for (i, &id) in order.iter().enumerate() {
        let point = PointRef {
            version: v,
            id: StablePointId(id),
        };
        assert_eq!(points.point_at(v, i), Ok(point));
        assert_eq!(points.index_of(point), Ok(i));
        let flag = |m| points.masks().words(m)[i / 32] >> (i % 32) & 1 != 0;
        assert_eq!(
            row(p, i, flag(Mask::Selection), flag(Mask::Visibility)),
            expected[&id],
            "ID {id}"
        );
    }
    assert_eq!(
        points.point_at(v, order.len()),
        Err(PointError::InvalidIndex(order.len()))
    );
}

#[test]
fn shuffled_and_compacted_rows_match_id_oracle() {
    let mut seed = 110_u32;
    let mut random = |n: usize| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as usize % n
    };
    for k in [1, 16] {
        for n in [0, 1, 2, 31, 32, 33, 63, 64, 65, 129] {
            let mut expected = BTreeMap::new();
            let mut order = Vec::new();
            let p = pack(k, n, 110);
            let mut masks = EditMasks::new(n).unwrap();
            let mut last = START;
            for i in 0..n {
                last += 1;
                order.push(last);
                let selected = i % 3 == 1;
                let visible = i % 5 != 0;
                masks.set(Mask::Selection, i, selected).unwrap();
                masks.set(Mask::Visibility, i, visible).unwrap();
                expected.insert(last, row(&p, i, selected, visible));
            }
            let mut points = AssetPoints::new(ASSET, p, masks, START).unwrap();
            verify(&points, k, &order, &expected);
            let mut retired = Vec::new();
            for round in 0..12 {
                let mut permutation: Vec<_> = (0..n).collect();
                for i in (1..n).rev() {
                    permutation.swap(i, random(i + 1));
                }
                let mut generation = points.version().topology;
                generation += u64::from(!permutation.iter().copied().eq(0..n));
                points.permute(points.version(), &permutation).unwrap();
                assert_eq!(points.version().topology, generation);
                order = permutation.iter().map(|&i| order[i]).collect();
                verify(&points, k, &order, &expected);
                if n != 0 {
                    let (a, b) = (random(n), random(n));
                    points.swap(points.version(), a, b).unwrap();
                    generation += u64::from(a != b);
                    assert_eq!(points.version().topology, generation);
                    order.swap(a, b);
                    verify(&points, k, &order, &expected);
                }

                let mut keep = Vec::new();
                for (i, &id) in order.iter().enumerate() {
                    if round != 11 && random(4) != 0 {
                        keep.push(i);
                    } else {
                        retired.push(points.point_at(points.version(), i).unwrap());
                        expected.remove(&id);
                    }
                }
                points.compact(points.version(), &keep).unwrap();
                generation += u64::from(keep.len() != n);
                assert_eq!(points.version().topology, generation);
                order = keep.iter().map(|&i| order[i]).collect();
                assert_eq!(points.last_issued(), last);
                verify(&points, k, &order, &expected);
                let extra = pack(k, n - order.len(), round + 1);
                for i in 0..extra.len() {
                    last += 1;
                    order.push(last);
                    expected.insert(last, row(&extra, i, false, true));
                }
                points.append(points.version(), &extra).unwrap();
                generation += u64::from(!extra.is_empty());
                assert_eq!(
                    points.version(),
                    PointVersion {
                        asset: ASSET,
                        topology: generation,
                        data: generation,
                    }
                );
                assert_eq!(points.last_issued(), last);
                verify(&points, k, &order, &expected);
                for &point in &retired {
                    assert_eq!(points.index_of(point), Err(PointError::WrongVersion));
                    assert_eq!(
                        points.index_of(PointRef {
                            version: points.version(),
                            ..point
                        }),
                        Err(PointError::UnknownId(point.id))
                    );
                }
            }
        }
    }
}

#[test]
fn exact_u32_boundary_and_high_bits_survive_reordering() {
    let mut points = table(1, START);
    let old = points.point_at(points.version(), 0).unwrap();
    assert_eq!(old.id, StablePointId(0xffff_ffff));
    points.append(old.version, &pack(1, 2, 2)).unwrap();
    let v = points.version();
    assert_eq!(
        points.point_at(v, 1).unwrap().id,
        StablePointId(0x1_0000_0000)
    );
    assert_eq!(
        points.point_at(v, 2).unwrap().id,
        StablePointId(0x1_0000_0001)
    );
    points.swap(v, 0, 2).unwrap();
    assert_eq!(points.index_of(old), Err(PointError::WrongVersion));
    let v = points.version();
    assert_eq!(points.index_of(PointRef { version: v, ..old }), Ok(2));
    for alias in [1, 0x2_0000_0001, 0x8000_0001_0000_0001] {
        let id = StablePointId(alias);
        assert_eq!(
            points.index_of(PointRef { version: v, id }),
            Err(PointError::UnknownId(id))
        );
    }
}

// Compare all logical state, including the reverse index and unused tail bits.
#[derive(Debug, PartialEq)]
struct Snapshot {
    version: PointVersion,
    last: u64,
    ids: Vec<StablePointId>,
    rows: HashMap<StablePointId, usize>,
    masks: EditMasks,
    k: usize,
    bits: Vec<u32>,
}

fn snapshot(p: &AssetPoints) -> Snapshot {
    let params = p.parameters();
    Snapshot {
        version: p.version(),
        last: p.last_issued(),
        ids: p.ids.clone(),
        rows: p.rows.clone(),
        masks: p.masks().clone(),
        k: params.sh_count(),
        bits: params
            .transforms()
            .iter()
            .chain(params.sh())
            .chain(params.opacity_logits())
            .map(|x| x.to_bits())
            .collect(),
    }
}

#[test]
fn saturated_ids_never_wrap_or_recycle() {
    use PointError::*;
    assert_eq!(
        AssetPoints::new(
            ASSET,
            pack(1, 2, 2),
            EditMasks::new(2).unwrap(),
            u64::MAX - 1
        )
        .unwrap_err(),
        IdExhausted
    );
    let mut p = table(1, u64::MAX - 2);
    let before = snapshot(&p);
    assert_eq!(p.append(p.version(), &pack(1, 2, 2)), Err(IdExhausted));
    assert_eq!(snapshot(&p), before);
    p.append(p.version(), &pack(1, 1, 2)).unwrap();
    assert_eq!(p.last_issued(), u64::MAX);
    let last = p.point_at(p.version(), 1).unwrap();
    assert_eq!(last.id, StablePointId(u64::MAX));
    p.compact(p.version(), &[]).unwrap();
    assert_eq!(p.last_issued(), u64::MAX);
    let empty = snapshot(&p);
    p.append(p.version(), &pack(1, 0, 2)).unwrap();
    assert_eq!(p.append(p.version(), &pack(1, 1, 2)), Err(IdExhausted));
    assert_eq!(snapshot(&p), empty);
}

#[test]
fn data_edits_invalidate_snapshots_without_changing_identity() {
    let mut p = table(3, 0);
    let old = p.point_at(p.version(), 1).unwrap();
    p.set_mask(old, Mask::Selection, true).unwrap();
    assert_eq!(
        p.version(),
        PointVersion {
            data: 1,
            ..old.version
        }
    );
    assert_eq!(p.index_of(old), Err(PointError::WrongVersion));
    let selected = p.point_at(p.version(), 1).unwrap();
    assert_eq!(selected.id, old.id);
    let before = snapshot(&p);
    p.set_mask(selected, Mask::Selection, true).unwrap();
    p.swap(p.version(), 0, 0).unwrap();
    p.permute(p.version(), &[0, 1, 2]).unwrap();
    assert_eq!(snapshot(&p), before);
    let update = pack(1, 3, 42);
    let expected = (0..3)
        .map(|i| (i as u64 + 1, row(&update, i, i == 1, true)))
        .collect();
    p.replace_parameters(p.version(), update).unwrap();
    assert_eq!(
        p.version(),
        PointVersion {
            data: 2,
            ..old.version
        }
    );
    assert_eq!(p.index_of(selected), Err(PointError::WrongVersion));
    verify(&p, 1, &[1, 2, 3], &expected);
    p.permute(p.version(), &[1, 2, 0]).unwrap();
    assert_eq!(
        p.version(),
        PointVersion {
            topology: 1,
            data: 3,
            ..old.version
        }
    );
    verify(&p, 1, &[2, 3, 1], &expected);
}

#[test]
fn rejects_stale_foreign_and_invalid_edits_atomically() {
    use PointError::*;
    let mut p = table(3, 0);
    let foreign =
        AssetPoints::new(AssetId(8), pack(1, 3, 1), EditMasks::new(3).unwrap(), 0).unwrap();
    let v = p.version();
    let before = snapshot(&p);
    for (version, error) in [
        (PointVersion { topology: 1, ..v }, WrongVersion),
        (PointVersion { data: 1, ..v }, WrongVersion),
        (foreign.version(), WrongAsset),
    ] {
        let point = PointRef {
            version,
            id: StablePointId(1),
        };
        assert_eq!(p.index_of(point), Err(error));
        assert_eq!(p.point_at(version, 0), Err(error));
        assert_eq!(p.set_mask(point, Mask::Selection, true), Err(error));
        assert_eq!(p.swap(version, 0, 1), Err(error));
        assert_eq!(p.permute(version, &[2, 0, 1]), Err(error));
        assert_eq!(p.compact(version, &[2]), Err(error));
        assert_eq!(p.append(version, &pack(1, 1, 0)), Err(error));
        assert_eq!(p.reimport(version, pack(1, 1, 0)), Err(error));
        assert_eq!(p.replace_parameters(version, pack(1, 3, 0)), Err(error));
        assert_eq!(snapshot(&p), before);
    }
    assert_eq!(
        AssetPoints::new(ASSET, pack(1, 3, 1), EditMasks::new(2).unwrap(), 0).unwrap_err(),
        LengthMismatch
    );
    assert_eq!(p.compact(v, &[1, 1]), Err(DuplicateIndex(1)));
    assert_eq!(p.compact(v, &[1, 2, 3]), Err(InvalidIndex(3)));
    assert_eq!(p.permute(v, &[1, 2]), Err(LengthMismatch));
    assert_eq!(p.permute(v, &[2, 1, 2]), Err(DuplicateIndex(2)));
    assert_eq!(p.swap(v, 1, usize::MAX), Err(InvalidIndex(usize::MAX)));
    assert_eq!(p.replace_parameters(v, pack(1, 2, 0)), Err(LengthMismatch));
    assert_eq!(
        p.replace_parameters(v, pack(16, 3, 0)),
        Err(Layout(LayoutError::ShShape))
    );
    assert_eq!(
        p.append(v, &pack(16, 1, 0)),
        Err(Layout(LayoutError::ShShape))
    );
    let id = StablePointId(0);
    assert_eq!(
        p.set_mask(PointRef { version: v, id }, Mask::Visibility, false),
        Err(UnknownId(id))
    );
    assert_eq!(snapshot(&p), before);
}

#[test]
fn exhausted_versions_reject_changes_before_publication() {
    use PointError::VersionExhausted;
    for (topology, data) in [(u64::MAX, 1), (1, u64::MAX)] {
        let mut p = table(3, 0);
        let v = PointVersion {
            asset: ASSET,
            topology,
            data,
        };
        p.version = v;
        let before = snapshot(&p);
        assert_eq!(p.swap(v, 0, 1), Err(VersionExhausted));
        assert_eq!(p.permute(v, &[2, 0, 1]), Err(VersionExhausted));
        assert_eq!(p.compact(v, &[]), Err(VersionExhausted));
        assert_eq!(p.append(v, &pack(1, 1, 0)), Err(VersionExhausted));
        assert_eq!(p.reimport(v, pack(1, 1, 0)), Err(VersionExhausted));
        if data == u64::MAX {
            let point = p.point_at(v, 0).unwrap();
            assert_eq!(
                p.set_mask(point, Mask::Visibility, false),
                Err(VersionExhausted)
            );
            assert_eq!(
                p.replace_parameters(v, pack(1, 3, 2)),
                Err(VersionExhausted)
            );
        }
        assert_eq!(snapshot(&p), before);
    }
}

#[test]
fn reimport_retires_deleted_and_live_ids_without_wraparound() {
    let mut p = table(2, u64::MAX - 3);
    p.compact(p.version(), &[0]).unwrap();
    let first = p.point_at(p.version(), 0).unwrap();
    p.set_mask(first, Mask::Selection, true).unwrap();
    let before = snapshot(&p);
    assert_eq!(
        p.reimport(p.version(), pack(16, 2, 1)),
        Err(PointError::IdExhausted)
    );
    assert_eq!(snapshot(&p), before);
    p.reimport(p.version(), pack(16, 1, 1)).unwrap();
    assert_eq!(
        p.point_at(p.version(), 0).unwrap().id,
        StablePointId(u64::MAX)
    );
    assert_eq!(p.masks(), &EditMasks::new(1).unwrap());
}

#[test]
fn refinement_sync_inherits_direct_parent_state_and_keeps_history() {
    let mut masks = EditMasks::new(4).unwrap();
    masks.set(Mask::Selection, 1, true).unwrap();
    masks.set(Mask::Selection, 2, true).unwrap();
    masks.set(Mask::Visibility, 2, false).unwrap();
    masks.set(Mask::Visibility, 3, false).unwrap();
    let mut points = AssetPoints::new(ASSET, simple_pack(4, 10.), masks, u32::MAX as u64).unwrap();
    let version = points.version();
    points
        .set_attributes(
            points.point_at(version, 2).unwrap(),
            PointAttributes {
                local: 33,
                overrides: [(SceneNodeId(11), 103), (SceneNodeId(12), 203)]
                    .into_iter()
                    .collect(),
            },
        )
        .unwrap();

    // ABCD -> DCEA, with E inheriting C's state and a fresh high-water ID.
    let first = split_once(&points, &[0, 2, 3], 2, &[2, 1, 3, 0]);
    points.apply_refinement(&first).unwrap();
    let current = points.version();
    let e = points.point_at(current, 2).unwrap();
    assert_eq!(points.parent_of(e), Ok(Some(StablePointId(0x1_0000_0002))));
    assert_eq!(points.attributes_of(e).unwrap().local, 33);
    assert_eq!(points.masks().get(Mask::Selection, 2), Ok(true));
    assert_eq!(points.masks().get(Mask::Visibility, 2), Ok(false));

    // Edit E only. C remains unchanged and E's instance override is distinct.
    points
        .set_attributes(
            e,
            PointAttributes {
                local: 55,
                overrides: [(SceneNodeId(11), 105)].into_iter().collect(),
            },
        )
        .unwrap();
    let e = points.point_at(points.version(), 2).unwrap();
    points.set_mask(e, Mask::Selection, false).unwrap();
    let e = points.point_at(points.version(), 2).unwrap();
    points.set_mask(e, Mask::Visibility, true).unwrap();
    let e = points.point_at(points.version(), 2).unwrap();
    assert_eq!(points.attributes_of(e).unwrap().local, 55);
    assert_eq!(
        points.attributes_of(e).unwrap().overrides,
        [(SceneNodeId(11), 105)].into_iter().collect()
    );

    // DCEA -> DCEAF, and F inherits edited E rather than ancestor C.
    let second = split_once(&points, &[0, 1, 2, 3], 2, &[0, 1, 2, 3, 4]);
    points.sync_refinement(&second).unwrap();
    let f = points.point_at(points.version(), 4).unwrap();
    assert_eq!(points.parent_of(f), Ok(Some(StablePointId(0x1_0000_0004))));
    assert_eq!(points.attributes_of(f).unwrap().local, 55);
    assert_eq!(
        points.attributes_of(f).unwrap().overrides,
        [(SceneNodeId(11), 105)].into_iter().collect()
    );
    assert_eq!(points.masks().get(Mask::Selection, 4), Ok(false));
    assert_eq!(points.masks().get(Mask::Visibility, 4), Ok(true));
    assert_ne!(
        points.attributes_of(f),
        points.attributes_of(points.point_at(points.version(), 1).unwrap())
    );

    // Reorder FADEC, then retire E and D in separate publications.
    points.permute(points.version(), &[4, 3, 0, 2, 1]).unwrap();
    assert_eq!(
        (0..points.parameters().len())
            .map(|i| points.point_at(points.version(), i).unwrap().id.0)
            .collect::<Vec<_>>(),
        [
            0x1_0000_0005,
            0x1_0000_0000,
            0x1_0000_0003,
            0x1_0000_0004,
            0x1_0000_0002
        ]
    );
    points.compact(points.version(), &[0, 1, 2, 4]).unwrap();
    assert_eq!(points.masks().words(Mask::Selection), &[8]);
    assert_eq!(points.masks().words(Mask::Visibility), &[3]);
    let f = points.point_at(points.version(), 0).unwrap();
    assert_eq!(points.parent_of(f), Ok(Some(StablePointId(0x1_0000_0004))));
    points.compact(points.version(), &[0, 1, 3]).unwrap();
    assert_eq!(points.last_issued(), 0x1_0000_0005);
    assert_eq!(points.masks().words(Mask::Selection), &[4]);
    assert_eq!(points.masks().words(Mask::Visibility), &[3]);
    assert_eq!(
        points.parent_of(points.point_at(points.version(), 0).unwrap()),
        Ok(Some(StablePointId(0x1_0000_0004)))
    );
    assert_eq!(points.history().len(), 10);
    assert!(points.history().iter().any(|snapshot| {
        snapshot.ids.contains(&StablePointId(0x1_0000_0004))
            && snapshot.attributes.iter().any(|a| {
                a.local == 55 && a.overrides == [(SceneNodeId(11), 105)].into_iter().collect()
            })
    }));
    assert_eq!(points.mappings().len(), 2);
    let last = points.mappings().last().unwrap();
    assert_eq!(last.old_to_new, vec![vec![0], vec![1], vec![2, 4], vec![3]]);
}

#[test]
fn refinement_sync_rejects_stale_asset_and_bad_event_atomically() {
    let mut points = AssetPoints::fresh(ASSET, simple_pack(2, 1.)).unwrap();
    let before = snapshot(&points);
    let first = split_once(&points, &[0], 0, &[0, 1]);
    let stale = split_once(&points, &[0], 0, &[0, 1]);
    assert_eq!(points.apply_refinement(&first), Ok(()));
    let after = snapshot(&points);
    assert_eq!(
        points.apply_refinement(&stale),
        Err(PointError::WrongVersion)
    );
    assert_eq!(snapshot(&points), after);
    assert_ne!(before.version, after.version);

    let foreign = AssetPoints::fresh(AssetId(8), simple_pack(2, 2.)).unwrap();
    let foreign_event = split_once(&foreign, &[0], 0, &[0, 1]);
    assert_eq!(
        points.apply_refinement(&foreign_event),
        Err(PointError::WrongAsset)
    );
    assert_eq!(snapshot(&points), after);
}

#[test]
fn refinement_sync_inherits_both_mask_bits_when_defaults_would_match_neither() {
    let mut masks = EditMasks::new(4).unwrap();
    masks.set(Mask::Selection, 1, true).unwrap();
    masks.set(Mask::Visibility, 3, false).unwrap();
    let mut points = AssetPoints::new(ASSET, simple_pack(4, 1.), masks, u32::MAX as u64).unwrap();

    let first = split_once(&points, &[0, 2, 3], 2, &[2, 1, 3, 0]);
    points.apply_refinement(&first).unwrap();
    let e = points.point_at(points.version(), 2).unwrap();
    points.set_mask(e, Mask::Selection, true).unwrap();
    let e = points.point_at(points.version(), 2).unwrap();
    points.set_mask(e, Mask::Visibility, false).unwrap();

    let second = split_once(&points, &[0, 1, 2, 3], 2, &[0, 1, 2, 3, 4]);
    points.apply_refinement(&second).unwrap();
    points.permute(points.version(), &[4, 3, 0, 2, 1]).unwrap();
    points.compact(points.version(), &[0, 1, 2, 4]).unwrap();
    assert_eq!(points.masks().words(Mask::Selection), &[1]);
    assert_eq!(points.masks().words(Mask::Visibility), &[10]);
    points.compact(points.version(), &[0, 1, 3]).unwrap();
    assert_eq!(points.masks().words(Mask::Selection), &[1]);
    assert_eq!(points.masks().words(Mask::Visibility), &[6]);
}
