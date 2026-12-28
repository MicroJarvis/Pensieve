//! All cases share the real registered Metal device in the parent test.
use super::*;
use PickingMode::{Dominant, Through, VisibleOnly};
use pensieve_core::Cancellation;

const MODES: [PickingMode; 3] = [VisibleOnly, Through, Dominant];
const RETIRE: (f32, f32, f32) = (1., 0., 0.9);

pub(super) fn id(asset: AssetId, instance: SceneNodeId, suffix: u64) -> PickPoint {
    PickPoint {
        asset,
        instance,
        stable_id: StablePointId(RETIRED + suffix),
    }
}

// These queries cover uniform selections. Assert every pixel, including empty
// ones, and the complete deduplicated selection independently of hit order.
pub(super) fn expect(case: &str, table: &Picks, expected: [&[PickPoint]; 3]) {
    for (mode, ids) in MODES.into_iter().zip(expected) {
        let result = select(table, mode);
        assert_eq!(result.points, ids, "{case} {mode:?}");
        assert_eq!(
            result.per_pixel,
            vec![ids; table.pixels.len()],
            "{case} {mode:?}"
        );
        println!(
            "case={case} mode={mode:?} bytes={} ids={ids:?}",
            table.metrics.readback_bytes
        );
    }
}

pub(super) fn check(viewer: &BrushViewer, gpu: &Gpu) {
    let front = id(A, LEFT, 3);
    let back = id(A, LEFT, 1);
    let thin = Fixture::new(
        A,
        LEFT,
        &[(3., 0., 0.8), RETIRE, (2., 0., 0.1), (1., 0., 0.9999)],
        &[3],
    );
    let one = compare(viewer, gpu, &[&thin], CENTER, [1, 1], 4);
    assert_eq!(one.metrics.projected, 2);
    assert!(one.pixels[0][0].contribution < one.pixels[0][1].contribution);
    let expected: [&[PickPoint]; 3] = [&[front], &[front, back], &[back]];
    expect("thin-hidden", &one, expected);
    let rect = compare(viewer, gpu, &[&thin], [316, 233], [3, 3], 4);
    assert_eq!(rect.pixels[4], one.pixels[0]);
    expect("rectangle", &rect, expected);
    let q = query(CENTER, [1, 1], 4);
    for (mode, ids) in MODES.into_iter().zip(expected) {
        let sources = [thin.source()];
        let result = pick(viewer, gpu, q, &sources)
            .unwrap()
            .accept_mode(q, &sources, mode)
            .unwrap();
        assert_eq!(result.points, ids);
        assert_eq!(result.per_pixel, [ids]);
    }
    let bg = compare(viewer, gpu, &[&thin], [0, 0], [2, 2], 4);
    assert_eq!(bg.metrics.projected, 2);
    expect("background", &bg, [&[]; 3]);
    let hidden = Fixture::new(A, LEFT, &[RETIRE; 3], &[0, 2]);
    let none = compare(viewer, gpu, &[&hidden], CENTER, [1, 1], 4);
    assert_eq!(none.metrics.projected, 0);
    expect("hidden-only", &none, [&[]; 3]);
    deep(viewer, gpu);
    boundaries(viewer, gpu);
    ties(viewer, gpu);
    rounded_depth_ties(viewer, gpu);
    reject_stale(viewer, gpu);
}

fn deep(viewer: &BrushViewer, gpu: &Gpu) {
    let first = id(A, LEFT, 1);
    // 66 rows minus the retired ID 2 and hidden ID 6 exactly fill 64 slots.
    // Also exercise a partial prefix (real empty slots) and overflow by one.
    for n in [22, 66, 67] {
        let mut layers = vec![(2., 0., 0.9999); n];
        // After 12 saturated samples T is about 1e-36. This small alpha
        // drives T*alpha below the normal f32 range while T is still normal.
        // Leave the 64-hit case identical to the original reproducer.
        if n != 66 {
            layers[14].2 = 0.004;
        }
        let fixture = Fixture::new(A, LEFT, &layers, &[5]);
        let raw = compare(viewer, gpu, &[&fixture], CENTER, [1, 1], 64);
        assert_eq!(raw.metrics.projected, n as u32 - 2);
        assert_eq!(raw.metrics.readback_bytes, 2304);
        let hits = &raw.pixels[0];
        assert!(!hits[0].occluded);
        assert!(hits[1..].iter().all(|h| h.occluded));
        assert!(hits[12].transmittance.is_normal());
        if n != 66 {
            assert!(hits[12].contribution < f32::MIN_POSITIVE);
        }
        assert_eq!((hits[19].transmittance, hits[19].contribution), (0., 0.));
        let ids: Vec<_> = (1..=n as u64)
            .filter(|i| ![2, 6].contains(i))
            .take(64)
            .map(|i| id(A, LEFT, i))
            .collect();
        expect("deep", &raw, [&[first], &ids, &[first]]);
        println!(
            "deep projected={} retained={} tiny={:?} last={:?}",
            raw.metrics.projected,
            hits.len(),
            hits[12],
            hits.last()
        );
    }
    let opaque = Fixture::new(
        A,
        LEFT,
        &[(1., 0., 0.99), RETIRE, (2., 0., 0.9999), (3., 0., 0.8)],
        &[],
    );
    let raw = compare(viewer, gpu, &[&opaque], CENTER, [1, 1], 4);
    let crossing = raw.pixels[0][1];
    assert!(crossing.contribution > VISIBLE_CONTRIBUTION_THRESHOLD && crossing.occluded);
    assert!(raw.pixels[0][2].transmittance < 1e-4);
    expect(
        "cutoff",
        &raw,
        [&[first], &[first, id(A, LEFT, 3), id(A, LEFT, 4)], &[first]],
    );
}

fn boundaries(viewer: &BrushViewer, gpu: &Gpu) {
    let first = id(A, LEFT, 1);
    let second = id(A, LEFT, 3);
    let limit = 1.0f32 / 255.;
    assert_eq!(VISIBLE_CONTRIBUTION_THRESHOLD, limit);
    // The f64 reference cannot resolve an f32 sigmoid rounding boundary.
    // Assert the actual Metal value after the logit -> sigmoid round trip.
    let at = Fixture::new(A, LEFT, &[(1., 0., limit.next_down()), RETIRE], &[]);
    let q = query(CENTER, [1, 1], 4);
    let src = [at.source()];
    let raw = pick(viewer, gpu, q, &src).unwrap().accept(q, &src).unwrap();
    assert_eq!(raw.metrics.projected, 1);
    assert_eq!(raw.metrics.readback_bytes, 144);
    assert_eq!(raw.metrics.frame_bytes, 640 * 480 * 4);
    assert_eq!(raw.pixels.len(), 1);
    assert_eq!(raw.pixels[0][0].contribution, limit);
    expect("threshold-equal", &raw, [&[first]; 3]);
    // A sub-threshold alpha by itself would be culled before compositing.
    // Use T=0.5 so the rear alpha survives and its contribution is one ULP low.
    let below = Fixture::new(A, LEFT, &[(1., 0., 0.5), RETIRE, (2., 0., 2. * limit)], &[]);
    let mut raw = compare(viewer, gpu, &[&below], CENTER, [1, 1], 4);
    let rear = raw.pixels[0][1];
    assert_eq!(rear.transmittance, 0.5);
    assert_eq!(rear.contribution, limit.next_down());
    assert!(!rear.occluded);
    expect(
        "threshold-below",
        &raw,
        [&[first], &[first, second], &[first]],
    );
    // Isolate the unmodified GPU sample to prove rejection is due to the
    // threshold even when no nearer or stronger competitor remains.
    raw.pixels[0].remove(0);
    expect("below-isolated", &raw, [&[], &[second], &[]]);
    println!("threshold equal={limit:?} below={:?}", rear.contribution);
}

fn ties(viewer: &BrushViewer, gpu: &Gpu) {
    // 0.2 == (1 - 0.2) * 0.25 in the actual Metal readback.
    for (near, far, z) in [(RIGHT, LEFT, 3.), (LEFT, RIGHT, 2.)] {
        let a = Fixture::new(A, near, &[(2., 0., 0.2), RETIRE], &[]);
        let b = Fixture::new(B, far, &[(z, 0., 0.25), RETIRE], &[]);
        let winner = id(A, near, 1);
        let other = id(B, far, 1);
        for (case, order) in [("tie-forward", [&a, &b]), ("tie-reverse", [&b, &a])] {
            let raw = compare(viewer, gpu, &order, CENTER, [1, 1], 3);
            assert_eq!(
                raw.pixels[0]
                    .iter()
                    .map(|h| h.contribution)
                    .collect::<Vec<_>>(),
                [0.2, 0.2]
            );
            expect(case, &raw, [&[winner], &[winner, other], &[winner]]);
        }
    }
    let same = Fixture::new(A, LEFT, &[(2., 0., 0.2), RETIRE, (2., 0., 0.25)], &[]);
    let raw = compare(viewer, gpu, &[&same], CENTER, [1, 1], 3);
    assert_eq!(raw.pixels[0][0].contribution, raw.pixels[0][1].contribution);
    let winner = id(A, LEFT, 1);
    expect(
        "tie-stable",
        &raw,
        [&[winner], &[winner, id(A, LEFT, 3)], &[winner]],
    );
}

fn rounded_depth_ties(viewer: &BrushViewer, gpu: &Gpu) {
    // The smaller ID is farther in f64 and must composite first in f32.
    // Assign alpha in the corrected order so both contributions really tie.
    let near = (1.5_f32, 0., 0.25);
    let far = (near.0.next_up(), 0., 0.2);
    let right = Fixture::from_world_y(A, RIGHT, [near, RETIRE], &[]);
    let left = Fixture::from_world_y(B, LEFT, [far, RETIRE], &[]);
    let same = Fixture::from_world_y(A, LEFT, [far, RETIRE, near], &[]);
    let depth = pensieve_viewport::picking::axial_depth(query(CENTER, [1, 1], 4).camera());
    let check = |case: &str, fixtures: &[&Fixture], winner: PickPoint, other: PickPoint| {
        // Both the submitted instances and the compacted rows of the single
        // instance put the larger ID first. Check the actual model transforms.
        let z: Vec<_> = fixtures
            .iter()
            .flat_map(|f| {
                f.run
                    .points()
                    .unwrap()
                    .parameters()
                    .transforms()
                    .as_chunks::<10>()
                    .0
                    .iter()
                    .map(&depth)
            })
            .collect();
        assert_eq!(z, [2.0, 2.0 + f64::from(f32::EPSILON)]);
        assert!(z[0] < z[1]);
        assert_eq!(z[0] as f32, z[1] as f32);
        assert!((winner.instance, winner.stable_id) < (other.instance, other.stable_id));

        let raw = compare(viewer, gpu, fixtures, CENTER, [1, 1], 4);
        assert_eq!(raw.metrics.readback_bytes, 144);
        let hits = &raw.pixels[0];
        assert_eq!(hits.len(), 2);
        for (hit, expected) in hits.iter().zip([winner, other]) {
            assert_eq!(PickPoint::from(hit.id), expected);
            assert_eq!(hit.id.depth, 2.0);
            assert_eq!(hit.contribution, 0.2);
        }
        println!("rounded-depth {case} z_f64={z:?} hits={hits:?}");
        expect(case, &raw, [&[winner], &[winner, other], &[winner]]);
    };
    check(
        "rounded-instance",
        &[&right, &left],
        id(B, LEFT, 1),
        id(A, RIGHT, 1),
    );
    check("rounded-stable", &[&same], id(A, LEFT, 1), id(A, LEFT, 3));
}

fn reject_stale(viewer: &BrushViewer, gpu: &Gpu) {
    let q = query(CENTER, [1, 1], 3);
    for commit in [false, true] {
        let mut f = Fixture::new(A, LEFT, &[RETIRE; 3], &[]);
        let pending = MODES.map(|mode| (mode, pick(viewer, gpu, q, &[f.source()]).unwrap()));
        let old = f.frame.snapshot.clone();
        let mut invalid = f.frame.clone();
        invalid.snapshot.point_version.data += 1;
        assert!(matches!(
            f.run.pick_instance(f.lease, &invalid, LEFT),
            Err(EditError::SnapshotChanged)
        ));
        if commit {
            let point = f
                .run
                .points()
                .unwrap()
                .point_at(old.point_version, 0)
                .unwrap();
            f.run
                .commit(f.lease, &f.frame, &[point], &Cancellation::default())
                .unwrap();
        }
        f.run.release(f.lease).unwrap();
        let pause = f.run.request_edit(EditKind::Delete).unwrap();
        f.run.confirm_pause(pause).unwrap();
        let lease = f.run.acquire(pause).unwrap();
        assert!(matches!(
            f.run.pick_instance(f.lease, &f.frame, LEFT),
            Err(EditError::StaleLease)
        ));
        f.lease = lease;
        f.frame = f.run.preview().unwrap();
        assert_eq!(old.point_version != f.frame.snapshot.point_version, commit);
        for (mode, result) in pending {
            assert_eq!(
                result.accept_mode(q, &[f.source()], mode),
                Err(EditError::StaleFrame)
            );
            println!("mode={mode:?} stale-lease rejected snapshot-changed={commit}");
        }
    }
}
