use super::*;
use crate::SceneNodeId;
use pensieve_engine::refinement::{Error, Model, Operation, Refinement, Version};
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

fn model(points: &AssetPoints) -> Model {
    let version = points.version();
    Model {
        version: Version {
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

// Only the backend observation is synthetic. Capture, replay and scene
// publication all use the production paths, including pure row edits.
fn capture(before: Model, kept: &[usize], parents: &[usize], order: &[usize]) -> Refinement {
    let sources = [kept, parents].concat();
    let (mut transforms, sh, opacity) = before.parameters.gather(&sources).unwrap().into_parts();
    for parent in parents {
        let slot = kept.iter().position(|row| row == parent).unwrap();
        transforms[slot * 10] += 0.5;
    }
    let intermediate = PackedGaussians::from_parts(
        sources.len(),
        before.parameters.sh_count(),
        transforms,
        sh,
        opacity,
    )
    .unwrap();
    let mut slots = kept.iter().map(|&row| before.ids[row]).collect::<Vec<_>>();
    let last_issued = before.last_issued + parents.len() as u64;
    slots.extend((before.last_issued..last_issued).map(|id| id + 1));
    let topology_steps = if kept.len() < before.ids.len() && !parents.is_empty() {
        3
    } else {
        1
    };
    let after = Model {
        version: Version {
            asset: before.version.asset,
            topology: before.version.topology + topology_steps,
            data: before.version.data + topology_steps + u64::from(!parents.is_empty()),
        },
        ids: order.iter().map(|&slot| slots[slot]).collect(),
        last_issued,
        parameters: intermediate.gather(order).unwrap(),
    };
    Refinement::capture(
        before,
        Operation {
            kept,
            parents,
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

fn id(name: char) -> StablePointId {
    StablePointId((1 << 32) + u64::from(name as u8 - b'A'))
}

fn attributes(name: char) -> PointAttributes {
    let (local, values): (_, &[(u64, i64)]) = match name {
        'A' => (11, &[(11, 101)]),
        'B' => (22, &[(12, 202)]),
        'C' | 'G' => (33, &[(11, 103), (12, 203)]),
        'D' => (44, &[]),
        'E' | 'F' => (55, &[(11, 105)]),
        _ => unreachable!(),
    };
    PointAttributes {
        local,
        overrides: values.iter().map(|&(n, v)| (SceneNodeId(n), v)).collect(),
    }
}

fn initial(inverted: bool) -> AssetPoints {
    let (selected, visible) = if inverted { (2, 7) } else { (6, 3) };
    let masks = EditMasks::from_words(4, vec![selected], vec![visible]).unwrap();
    let mut points =
        AssetPoints::new(AssetId(129), simple_pack(4, 10.), masks, u32::MAX as u64).unwrap();
    for (i, name) in "ABCD".chars().enumerate() {
        points
            .set_attributes(
                points.point_at(points.version(), i).unwrap(),
                attributes(name),
            )
            .unwrap();
    }
    points
}

fn edit_e(points: &mut AssetPoints, inverted: bool) {
    let e = |p: &AssetPoints| PointRef {
        version: p.version(),
        id: id('E'),
    };
    points.set_attributes(e(points), attributes('E')).unwrap();
    points
        .set_mask(e(points), Mask::Selection, inverted)
        .unwrap();
    points
        .set_mask(e(points), Mask::Visibility, !inverted)
        .unwrap();
}

fn check_stage(
    p: &AssetPoints,
    order: &str,
    high: char,
    generations: (u64, u64),
    words: (u32, u32),
) {
    let (topology, data) = generations;
    let version = PointVersion {
        asset: AssetId(129),
        topology,
        data,
    };
    assert_eq!(p.version(), version);
    assert_eq!(p.last_issued(), id(high).0);
    assert_eq!(p.parameters().len(), order.len());
    assert_eq!(p.rows.len(), order.len());
    assert_eq!(p.masks().words(Mask::Selection), &[words.0]);
    assert_eq!(p.masks().words(Mask::Visibility), &[words.1]);
    let h = p.history().last().unwrap();
    assert_eq!(h.version, version);
    assert_eq!(h.last_issued, id(high).0);
    assert_eq!(h.ids, order.chars().map(id).collect::<Vec<_>>());
    assert_eq!(h.masks, *p.masks());
    model(p).verify_parameters(&h.parameters).unwrap();
    for (i, name) in order.chars().enumerate() {
        let point = PointRef {
            version,
            id: id(name),
        };
        assert_eq!(p.point_at(version, i), Ok(point));
        assert_eq!(p.index_of(point), Ok(i));
        let parent = match name {
            'E' | 'G' => Some(id('C')),
            'F' => Some(id('E')),
            _ => None,
        };
        let attr = attributes(if name == 'E' && data == 8 { 'C' } else { name });
        assert_eq!(p.attributes_of(point), Ok(&attr));
        assert_eq!(p.parent_of(point), Ok(parent));
        assert_eq!(h.attributes[i], attr);
        assert_eq!(h.parents[i], parent);
        for (mask, word) in [(Mask::Selection, words.0), (Mask::Visibility, words.1)] {
            assert_eq!(p.masks().get(mask, i), Ok(word & (1 << i) != 0));
        }
    }
    println!("{order} topology={topology} data={data} masks={words:?} high={high}");
}

fn publish(p: &mut AssetPoints, trace: &Refinement, sources: &[usize]) {
    let before = p.version();
    let (h, m) = (p.history().len(), p.mappings().len());
    let mut reverse = vec![vec![]; p.parameters().len()];
    for (target, &source) in sources.iter().enumerate() {
        reverse[source].push(target);
    }
    p.apply_refinement(trace).unwrap();
    trace.after().verify(&model(p)).unwrap();
    assert_eq!(p.history().len(), h + 1);
    assert_eq!(p.mappings().len(), m + 1);
    assert_eq!(
        p.mappings()[m],
        VersionMapping {
            before,
            after: p.version(),
            old_to_new: reverse,
            new_to_old: sources.to_vec(),
        }
    );
}

// Each deletion moves C into the retired point's slot. Check it before
// the next operation changes the row indices again.
fn check_retired(p: &mut AssetPoints, old: PointRef, slot: usize, name: char, selected: bool) {
    assert_eq!(old.id, id(name));
    assert_eq!(p.point_at(p.version(), slot).unwrap().id, id('C'));
    let original = snapshot(p);
    let history = p.history().to_vec();
    let maps = p.mappings().to_vec();
    let h = p
        .history()
        .iter()
        .find(|h| h.version == old.version)
        .unwrap();
    assert_eq!(h.ids[slot], id(name));
    assert_eq!(h.attributes[slot], attributes(name));
    assert_eq!(h.masks.get(Mask::Selection, slot), Ok(selected));
    assert_eq!(
        p.set_mask(old, Mask::Selection, !selected),
        Err(PointError::WrongVersion)
    );
    assert_eq!(
        p.set_attributes(old, attributes('A')),
        Err(PointError::WrongVersion)
    );
    let current = PointRef {
        version: p.version(),
        ..old
    };
    assert_eq!(p.index_of(current), Err(PointError::UnknownId(old.id)));
    assert_eq!(
        p.set_mask(current, Mask::Visibility, false),
        Err(PointError::UnknownId(old.id))
    );

    assert_eq!(snapshot(p), original);
    assert_eq!(p.attributes(), history.last().unwrap().attributes);
    assert_eq!(p.parents(), history.last().unwrap().parents);
    assert_eq!(p.mappings(), maps);
    assert_history(p.history(), &history);
}

fn two_rounds(inverted: bool) {
    let words = if inverted {
        [
            (2, 7),
            (0, 14),
            (4, 10),
            (20, 10),
            (9, 18),
            (1, 10),
            (1, 6),
            (0, 7),
        ]
    } else {
        [
            (6, 3),
            (6, 8),
            (2, 12),
            (2, 28),
            (16, 11),
            (8, 3),
            (4, 3),
            (6, 1),
        ]
    };
    let mut p = initial(inverted);
    check_stage(&p, "ABCD", 'D', (0, 4), words[0]);
    let b = p.point_at(p.version(), 1).unwrap();
    let first = capture(model(&p), &[0, 2, 3], &[2], &[2, 1, 3, 0]);
    publish(&mut p, &first, &[3, 2, 2, 0]);
    check_stage(&p, "DCEA", 'E', (3, 8), words[1]);
    check_retired(&mut p, b, 1, 'B', true);
    edit_e(&mut p, inverted);
    check_stage(&p, "DCEA", 'E', (3, 11), words[2]);
    let second = capture(model(&p), &[0, 1, 2, 3], &[2], &[0, 1, 2, 3, 4]);
    publish(&mut p, &second, &[0, 1, 2, 3, 2]);
    check_stage(&p, "DCEAF", 'F', (4, 13), words[3]);

    let reorder = capture(model(&p), &[0, 1, 2, 3, 4], &[], &[4, 3, 0, 2, 1]);
    publish(&mut p, &reorder, &[4, 3, 0, 2, 1]);
    check_stage(&p, "FADEC", 'F', (5, 14), words[4]);
    let e = p.point_at(p.version(), 3).unwrap();
    let remove_e = capture(model(&p), &[0, 1, 2, 4], &[], &[0, 1, 2, 3]);
    publish(&mut p, &remove_e, &[0, 1, 2, 4]);
    check_stage(&p, "FADC", 'F', (6, 15), words[5]);
    check_retired(&mut p, e, 3, 'E', inverted);
    let d = p.point_at(p.version(), 2).unwrap();
    let remove_d = capture(model(&p), &[0, 1, 3], &[], &[0, 1, 2]);
    publish(&mut p, &remove_d, &[0, 1, 3]);
    check_stage(&p, "FAC", 'F', (7, 16), words[6]);
    check_retired(&mut p, d, 2, 'D', false);
    if inverted {
        assert_ne!(
            (
                p.masks().words(Mask::Selection)[0],
                p.masks().words(Mask::Visibility)[0]
            ),
            (0, 7)
        );
    }

    let split = p.history().iter().find(|h| h.version.data == 8).unwrap();
    assert_eq!(split.ids[2], id('E'));
    assert_eq!(split.attributes[2], attributes('C'));
    assert_eq!(split.masks.get(Mask::Selection, 2), Ok(!inverted));

    // Retire the highest ID before allocating G from C.
    p.compact(p.version(), &[1, 2]).unwrap();
    assert_eq!(p.last_issued(), id('F').0);
    let third = capture(model(&p), &[0, 1], &[1], &[0, 1, 2]);
    publish(&mut p, &third, &[0, 1, 1]);
    check_stage(&p, "ACG", 'G', (9, 19), words[7]);
}

#[test]
fn refinement_sync_inherits_direct_parent_state_and_keeps_history() {
    two_rounds(false);
}

#[test]
fn refinement_sync_inherits_both_mask_bits_when_defaults_would_match_neither() {
    two_rounds(true);
}

// Compare every historical entry, including unused mask bits and raw FP32 bits.
fn assert_history(actual: &[PointSnapshot], expected: &[PointSnapshot]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.version, b.version);
        assert_eq!(a.last_issued, b.last_issued);
        assert_eq!(a.ids, b.ids);
        assert_eq!(a.masks, b.masks);
        assert_eq!(a.parents, b.parents);
        assert_eq!(a.attributes, b.attributes);
        assert_eq!(a.parameters.sh_count(), b.parameters.sh_count());
        for (x, y) in [
            (a.parameters.transforms(), b.parameters.transforms()),
            (a.parameters.sh(), b.parameters.sh()),
            (a.parameters.opacity_logits(), b.parameters.opacity_logits()),
        ] {
            assert!(
                x.iter()
                    .map(|v| v.to_bits())
                    .eq(y.iter().map(|v| v.to_bits()))
            );
        }
    }
}

#[test]
fn refinement_sync_rejects_stale_asset_and_bad_event_atomically() {
    let mut p = initial(true);
    let first = capture(model(&p), &[0, 2, 3], &[2], &[2, 1, 3, 0]);
    publish(&mut p, &first, &[3, 2, 2, 0]);
    let split = |m| capture(m, &[0, 1, 2, 3], &[2], &[0, 1, 2, 3, 4]);
    let stale_data = split(model(&p));
    edit_e(&mut p, true);

    let mut foreign = model(&p);
    foreign.version.asset += 1;
    let valid = split(model(&p));
    let event = valid.event();
    // The public scene API accepts only a sealed Refinement. Test malformed
    // event copies at the engine replay boundary used by that API.
    let mut duplicate = event.clone();
    duplicate.rows[4].target.row = 2;
    let mut ancestor = event.clone();
    ancestor.rows[4].source = event.rows[1].source;
    let mut missing = event.clone();
    missing.old_to_new[2].pop();
    for (bad, error) in [
        (duplicate, Error::DuplicateTarget),
        (ancestor, Error::InvalidParent),
        (missing, Error::ReverseMap),
    ] {
        assert_eq!(valid.replay(&bad, event.before).unwrap_err(), error);
    }

    let old = snapshot(&p);
    let history = p.history().to_vec();
    let maps = p.mappings().to_vec();
    for (trace, error) in [
        (&first, PointError::WrongVersion),
        (&stale_data, PointError::WrongVersion),
        (&split(foreign), PointError::WrongAsset),
    ] {
        assert_eq!(p.apply_refinement(trace), Err(error));
        assert_eq!(snapshot(&p), old);
        assert_history(p.history(), &history);
        assert_eq!(p.mappings(), maps);
        check_stage(&p, "DCEA", 'E', (3, 11), (4, 10));
    }
    p.sync_refinement(&valid).unwrap();
    check_stage(&p, "DCEAF", 'F', (4, 13), (20, 10));
    // Keep the ordinary scene permutation and compaction paths covered too.
    p.permute(p.version(), &[4, 3, 0, 2, 1]).unwrap();
    check_stage(&p, "FADEC", 'F', (5, 14), (9, 18));
    p.compact(p.version(), &[0, 1, 2, 4]).unwrap();
    check_stage(&p, "FADC", 'F', (6, 15), (1, 10));
    p.compact(p.version(), &[0, 1, 3]).unwrap();
    check_stage(&p, "FAC", 'F', (7, 16), (1, 6));
}

#[test]
fn refinement_sync_late_parameter_mismatch_rolls_back_and_retries() {
    let mut p = initial(true);
    let first = capture(model(&p), &[0, 2, 3], &[2], &[2, 1, 3, 0]);
    publish(&mut p, &first, &[3, 2, 2, 0]);
    edit_e(&mut p, true);
    let old = snapshot(&p);
    let history = p.history().to_vec();
    let maps = p.mappings().to_vec();
    let e = p.point_at(p.version(), 2).unwrap();

    // A valid, independently replayable observation of the same generation
    // and IDs, with one source bit different in the edited parent's opacity.
    let mut other = model(&p);
    let (t, sh, mut a) = other.parameters.into_parts();
    a[2] = f32::from_bits(a[2].to_bits() ^ 1);
    other.parameters = PackedGaussians::from_parts(4, 1, t, sh, a).unwrap();
    let wrong = capture(other, &[0, 1, 2, 3], &[2], &[0, 1, 2, 3, 4]);
    let candidate = wrong.replay(wrong.event(), wrong.before().version).unwrap();
    assert_eq!(candidate.ids[4], id('F').0);
    assert_eq!(candidate.last_issued, id('F').0);
    assert_eq!(
        p.apply_refinement(&wrong),
        Err(PointError::Refinement(Error::Parameters))
    );
    assert_eq!(snapshot(&p), old);
    assert_eq!(p.mappings(), maps);
    assert_history(p.history(), &history);
    check_stage(&p, "DCEA", 'E', (3, 11), (4, 10));
    assert_eq!(p.index_of(e), Ok(2));
    let f = PointRef {
        version: e.version,
        id: id('F'),
    };
    assert_eq!(p.index_of(f), Err(PointError::UnknownId(f.id)));

    let valid = capture(model(&p), &[0, 1, 2, 3], &[2], &[0, 1, 2, 3, 4]);
    publish(&mut p, &valid, &[0, 1, 2, 3, 2]);
    assert_history(&p.history()[..history.len()], &history);
    assert_eq!(&p.mappings()[..maps.len()], maps);
    check_stage(&p, "DCEAF", 'F', (4, 13), (20, 10));
    assert_eq!(p.last_issued(), old.last + 1);
    assert_eq!(p.point_at(p.version(), 4).unwrap().id, f.id);
}
