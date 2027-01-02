//! Host-only regression, including live ID gaps, retirement and racing writers.
#[path = "support/delivery.rs"]
mod fixture;
use fixture::*;
use pensieve_editor::{Modifier, ModifierEvaluator, ModifierId, ModifierNode, delivery::*};
use pensieve_scene::{AssetPoints, StablePointId};
use std::{fs, sync::Barrier, thread};

fn reordered() -> AssetPoints {
    let raw = model().gather(&[4, 1, 2, 3, 6, 6, 7, 5, 0, 4]).unwrap();
    let mut p = AssetPoints::fresh(SOURCE, raw).unwrap();
    p.compact(p.version(), &[0, 1, 2, 3, 5, 6, 7, 8]).unwrap();
    p.permute(p.version(), &[7, 1, 2, 3, 0, 6, 4, 5]).unwrap();
    p
}

#[test]
fn real_files_map_reordered_rows_not_retired_slots() {
    let p = reordered();
    let snapshot = p.snapshot_at(p.version()).unwrap();
    assert_eq!(snapshot.ids, [9, 2, 3, 4, 1, 8, 6, 7].map(StablePointId));
    assert_eq!(snapshot.last_issued, 10);
    let (stack, scene) = evaluate(&p);
    let dir = Scratch::new();
    for (format, id) in OUTPUTS {
        let mut prior = None;
        for i in 0..2 {
            let path = dir.0.join(format!("{}-{i}", id.0));
            let receipt =
                deliver(&p, &stack, &scene, format, &path, &Cancellation::default()).unwrap();
            let (asset, meta) = reopen(&path, id).unwrap();
            assert_eq!(receipt, meta);
            verify(&scene, &stack, format, [9, 3, 1, 6], &asset, &meta);
            if let Some(first) = prior.replace(meta.clone()) {
                assert_eq!(first, meta);
            }
            assert!(snapshot.matches(&p));
            let file = path.join(format.filename());
            let bytes = fs::read(&file).unwrap();
            let sidecar = fs::read(path.join("provenance.json")).unwrap();
            assert!(deliver(&p, &stack, &scene, format, &path, &Cancellation::default()).is_err());
            assert_eq!(fs::read(&file).unwrap(), bytes);
            assert_eq!(fs::read(path.join("provenance.json")).unwrap(), sidecar);
            assert_eq!(fs::read_dir(&path).unwrap().count(), 2);
            let text = std::str::from_utf8(&sidecar).unwrap();
            let swapped = text.replace("[9,3,1,6]", "[3,9,1,6]");
            assert_ne!(swapped, text);
            fs::write(path.join("provenance.json"), swapped).unwrap();
            assert!(reopen(&path, id).is_err());
            fs::write(path.join("provenance.json"), sidecar).unwrap();
            fs::write(file, b"truncated").unwrap();
            assert!(reopen(&path, id).is_err());
        }
    }
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 8);
}

#[test]
fn empty_stale_cancel_invalid_failure_retry_and_race() {
    let dir = Scratch::new();
    let root = dir.0.join("out");
    let token = Cancellation::default();
    let mut p = reordered();
    let (old, stale) = evaluate(&p);
    p.swap(p.version(), 0, 2).unwrap();
    let original = p.snapshot_at(p.version()).unwrap();
    let (stack, scene) = evaluate(&p);
    let mut empty = stack.clone();
    empty
        .add(ModifierNode::new(ModifierId(88), Modifier::Hide))
        .unwrap();
    let none = empty.evaluate(&p).unwrap();
    assert!(none.visibility().unwrap().iter().all(|&x| !x));
    let (other, foreign) = evaluate(&p);
    assert_eq!(other.stack_version(), stack.stack_version());
    let mut changed = stack.clone();
    changed.set_enabled(ModifierId(3), false).unwrap();
    let cancelled = Cancellation::default();
    cancelled.cancel();
    for (format, id) in OUTPUTS {
        assert!(deliver(&p, &empty, &none, format, &root, &token).is_err());
        assert!(deliver(&p, &old, &stale, format, &root, &token).is_err());
        assert!(deliver(&p, &stack, &stale, format, &root, &token).is_err());
        assert!(deliver(&p, &changed, &scene, format, &root, &token).is_err());
        assert!(deliver(&p, &stack, &foreign, format, &root, &token).is_err());
        assert!(deliver(&p, &stack, &scene, format, &root.join("missing"), &token).is_err());
        assert!(deliver(&p, &stack, &scene, format, &root, &cancelled).is_err());
        assert!(
            deliver(
                &p,
                &stack,
                &scene,
                Format::Bake {
                    asset: SOURCE.0,
                    mode: pensieve_editor::delivery::BakeMode::CompactLogicalDeleted
                },
                &root,
                &token
            )
            .is_err()
        );
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 0);
        fs::write(&root, b"foreign").unwrap();
        assert!(deliver(&p, &stack, &scene, format, &root, &token).is_err());
        assert_eq!(fs::read(&root).unwrap(), b"foreign");
        fs::remove_file(&root).unwrap();
        let gate = Barrier::new(4);
        let winners = thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        gate.wait();
                        deliver(&p, &stack, &scene, format, &root, &token)
                    })
                })
                .collect();
            handles
                .into_iter()
                .filter_map(|h| h.join().unwrap().ok())
                .collect::<Vec<_>>()
        });
        assert_eq!(winners.len(), 1);
        let (asset, meta) = reopen(&root, id).unwrap();
        assert_eq!(meta, winners[0]);
        verify(&scene, &stack, format, [3, 9, 1, 6], &asset, &meta);
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
        assert!(original.matches(&p));
        fs::remove_dir_all(&root).unwrap();
    }
    // #136 rejects a finite, out-of-range coefficient after staging begins.
    let mut bad = model();
    bad.sh_mut()[0] = 65.;
    let bad = AssetPoints::fresh(SOURCE, bad).unwrap();
    let mut bypass = ModifierEvaluator::new(&bad);
    let raw = bypass.evaluate(&bad).unwrap();
    assert!(deliver(&bad, &bypass, &raw, Format::SogV3, &root, &token).is_err());
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 0);
    deliver(&p, &stack, &scene, Format::SogV3, &root, &token).unwrap();
    eprintln!(
        "#158 empty, stale source/scene/stack, foreign stack, cancellation, invalid path, collision, encoder failure rejected; retry ok; four writers one winner per format"
    );
}
