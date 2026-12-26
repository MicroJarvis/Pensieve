//! Use an independent, untagged native refinement as the parameter oracle.
//! Negative controls mutate the event delivered by the real operation.
use super::*;
use crate::full_step::tests::{fixture, flat};
use pensieve_engine::refinement::{Event, Point, Role};
use serde_json::{Value, json};

const ORDER: [usize; 4] = [2, 1, 3, 0];
const BASE: u64 = 1 << 32;

fn bits(model: &Model) -> Value {
    json!({
        "version":[model.version.asset,model.version.topology,model.version.data],
        "ids":model.ids, "issued":model.last_issued,
        "bits":flat(&model.parameters).into_iter().map(f32::to_bits).collect::<Vec<_>>(),
    })
}

fn record(trace: &Refinement, reference: &PackedGaussians) {
    let event = trace.event();
    let rows: Vec<_> = event
        .rows
        .iter()
        .map(|r| {
            json!({
                "source":[r.source.row,r.source.id], "target":[r.target.row,r.target.id],
                "role":format!("{:?}",r.role),"transform":r.transform_xor,"opacity":r.opacity_xor,
            })
        })
        .collect();
    let deleted: Vec<_> = event.deleted.iter().map(|r| json!({
        "source":[r.source.row,r.source.id],"transform":r.transform,"sh":r.sh,"opacity":r.opacity,
    })).collect();
    let splits: Vec<_> = event
        .splits
        .iter()
        .map(|s| {
            json!({
                "parent":[s.parent.row,s.parent.id], "retained":[s.retained.row,s.retained.id],
                "child":[s.child.row,s.child.id],"slots":[s.parent_slot,s.append_slot],
            })
        })
        .collect();
    println!(
        "REFINE129 {}",
        json!({
            "before":bits(trace.before()), "after":bits(trace.after()),
            "forward":bits(&trace.replay(event,event.before).unwrap()),
            "backward":bits(&trace.replay(event,event.after).unwrap()),
            "native":flat(reference).into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            "deleted":deleted, "splits":splits, "rows":rows,"reverse":event.old_to_new, "order":event.order,
        })
    );
}

fn controls(trace: &Refinement) {
    let event = trace.event();
    let reject = |label: &str, error: Error, mutate: fn(&mut Event)| {
        let mut altered = event.clone();
        mutate(&mut altered);
        assert_ne!(altered, *event);
        for start in [event.before, event.after] {
            assert_eq!(trace.replay(&altered, start).unwrap_err(), error, "{label}");
        }
        trace
            .after()
            .verify(&trace.replay(event, event.before).unwrap())
            .unwrap();
        trace
            .before()
            .verify(&trace.replay(event, event.after).unwrap())
            .unwrap();
        println!("REJECT129 {label} {error:?} RESTORED");
    };
    reject("split", Error::InvalidSplit, |e| e.splits.clear());
    reject("prune", Error::Deletion, |e| e.deleted.clear());
    reject("row", Error::MissingRow, |e| e.rows.truncate(3));
    reject("parent", Error::InvalidParent, |e| {
        e.rows[2].source = e.rows[0].source
    });
    reject("swap", Error::InvalidIdentity, |e| {
        let (left, right) = e.rows.split_at_mut(2);
        std::mem::swap(&mut left[1].target.id, &mut right[0].target.id);
    });
    reject("id", Error::DuplicateId, |e| {
        e.rows[2].target.id = e.rows[1].target.id
    });
    reject("target", Error::DuplicateTarget, |e| {
        e.rows[2].target.row = 1
    });
    reject("order", Error::Reorder, |e| e.order.clear());
    reject("before", Error::Version, |e| e.before.data += 1);
    reject("after", Error::Version, |e| e.after.topology -= 1);
    reject("asset", Error::Version, |e| e.after.asset += 1);
    reject("child-as-survivor", Error::InvalidRole, |e| {
        e.rows[2].role = Role::Survivor
    });
    reject("update", Error::InvalidRole, |e| {
        e.rows[1].role = Role::Survivor
    });
    reject("reverse", Error::ReverseMap, |e| {
        e.old_to_new[2].truncate(1)
    });
    reject("parameter", Error::Parameters, |e| {
        e.rows[1].transform_xor[0] ^= 1
    });
    reject("child", Error::Parameters, |e| e.rows[2].opacity_xor ^= 1);
    reject("source", Error::InvalidSource, |e| {
        e.rows[0].source = e.rows[3].source
    });
}

#[test]
#[ignore = "requires explicit synthetic-128 internal-training admission and isolated Metal process"]
fn native_replacement() {
    let source = block_on(pensieve_gpu::Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
    let device = SyntheticDevice::attach(&gpu).unwrap();
    let (_dir, mut queue) = fixture(synthetic::Target::Base);
    let sample = queue.next().unwrap().unwrap();
    queue.cancel().unwrap();
    let id = TrainingSample(sample.id.0);
    let batch = sample.batch.as_ref();
    let trace = device.refine(AssetId(129), id, batch, &ORDER).unwrap();
    let event = trace.event();
    assert_eq!(trace.before().ids, [BASE, BASE + 1, BASE + 2, BASE + 3]);
    assert_eq!(trace.after().ids, [BASE + 3, BASE + 2, BASE + 4, BASE]);
    assert_eq!(event.deleted.len(), 1);
    assert_eq!(
        event.deleted[0].source,
        Point {
            row: 1,
            id: BASE + 1
        }
    );
    assert_eq!(event.order, ORDER);
    assert_eq!(event.old_to_new, [vec![3], vec![], vec![1, 2], vec![0]]);
    let roles = [
        Role::Survivor,
        Role::UpdatedParent,
        Role::Child,
        Role::Survivor,
    ];
    for (dst, row) in event.rows.iter().enumerate() {
        let src = [3, 2, 2, 0][dst];
        assert_eq!(
            row.source,
            Point {
                row: src,
                id: BASE + src as u64
            }
        );
        assert_eq!(
            row.target,
            Point {
                row: dst,
                id: trace.after().ids[dst]
            }
        );
        assert_eq!(row.role, roles[dst]);
    }
    let (mut native, model, _) = device.prepare_refine(AssetId(130), id, batch).unwrap();
    let (model, stats) = block_on(native.refine(1, model));
    assert_eq!(
        (stats.num_pruned, stats.num_added, stats.total_splats),
        (1, 1, 4)
    );
    let reference = snapshot(&model).unwrap();
    let expected = reference.gather(&ORDER).unwrap();
    let actual = flat(&trace.after().parameters);
    for (i, (a, b)) in actual.iter().zip(flat(&expected)).enumerate() {
        assert!(
            (a - b).abs() <= 2e-4,
            "untagged native lane {i}: {a} vs {b}"
        );
    }
    record(&trace, &reference);
    controls(&trace);
}
