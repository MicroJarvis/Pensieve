use super::*;

pub fn schema() {
    assert!(check_table(FIELDS));
    assert!(!check_table(&FIELDS[1..]));
    let mut bad = FIELDS.to_owned();
    bad[1] = bad[0];
    assert!(!check_table(&bad));
    bad[1] = FIELDS[1];
    bad[1].rule = "";
    assert!(!check_table(&bad));
    let count = FIELDS
        .iter()
        .filter(|f| f.storage == Storage::Persisted)
        .count();
    assert_eq!(count, 32);
    println!(
        "SCHEMA persisted={count} reconstructible={}",
        FIELDS.len() - count
    );
}

pub fn barrier(gate: &StepBoundary<'_>, other: Option<&Snapshot>, expected: Rejection) {
    assert_eq!(gate.capture().unwrap_err(), expected);
    if let Some(incoming) = other {
        assert_eq!(gate.preflight(incoming), Err(expected));
    }
}

pub fn matrix(gate: &StepBoundary<'_>, s: &Snapshot) {
    use Rejection::*;
    let before = blocks(s);
    let reject = |candidate: Snapshot, expected| {
        assert_eq!(gate.preflight(&candidate), Err(expected));
        assert_eq!(blocks(&gate.capture().unwrap()), before);
        println!("REJECT {expected:?} unchanged");
    };
    for &field in &s.manifest.fields {
        let mut bad = s.clone();
        assert!(bad.manifest.fields.remove(&field));
        reject(bad, Missing(field));
    }
    let check = |expected, mutate: fn(&mut Snapshot)| {
        let mut bad = s.clone();
        mutate(&mut bad);
        reject(bad, expected);
    };
    check(Version, |x| x.manifest.version += 1);
    check(Engine, |x| x.manifest.contract.engine.push('x'));
    check(Backend, |x| x.manifest.contract.backend.push('x'));
    check(Dataset, |x| x.manifest.contract.binding.dataset[0] ^= 1);
    check(Dataset, |x| x.manifest.contract.split.swap(0, 1));
    check(Dataset, |x| x.manifest.contract.split.clear());
    check(Branch, |x| x.manifest.contract.binding.run += 1);
    check(Branch, |x| x.manifest.contract.binding.asset += 1);
    check(Branch, |x| {
        x.manifest.contract.binding.lineage = Some(Lineage {
            source_run: 2,
            source_step: 1,
            record: x.manifest.contract.binding.dataset,
        })
    });
    check(Configuration, |x| {
        x.manifest.contract.schedule.initial.opacity *= 2.
    });
    check(Configuration, |x| {
        x.manifest.contract.schedule.position_end *= 2.
    });
    check(Configuration, |x| x.manifest.contract.schedule.steps += 1);
    check(Configuration, |x| {
        x.manifest.contract.path = if x.manifest.contract.path == Path::Photo {
            Path::Fixed
        } else {
            Path::Photo
        }
    });
    check(Unexpected(Field::Filter), |x| {
        x.manifest.fields.insert(Field::Filter);
    });
    check(Configuration, |x| x.manifest.contract.seed = Some(176));
    check(Configuration, |x| x.manifest.contract.split_step = Some(0));
    check(Degree, |x| x.manifest.contract.degree = 2);
    check(Dimensions, |x| x.manifest.contract.initial_count += 1);
    check(Dimensions, |x| x.adam.second[1].shape[1] = 4);
    check(Dimensions, |x| {
        x.adam.first[0].values.pop();
    });
    check(Dtype, |x| x.manifest.dtype = super::Dtype::F16);
    check(Step, |x| x.manifest.step = 0);
    check(Step, |x| x.manifest.step = STEPS + 1);
    check(AdamCount, |x| x.manifest.adam_count -= 1);
    check(Identity, |x| x.manifest.split_parent = Some(0));
    if s.manifest.split_parent.is_some() {
        check(Refinement, |x| x.adam.first[0].values[0] = 1.);
        check(Value(Field::Weight), |x| {
            x.statistics.as_mut().unwrap()[0].values[0] = 1.
        });
    }
    check(Cursor, |x| x.manifest.cursor += 1);
    check(Generation, |x| x.manifest.topology += 1);
    check(Generation, |x| x.manifest.data += 1);
    check(Identity, |x| x.manifest.ids.swap(0, 1));
    check(Identity, |x| x.manifest.ids[0] = x.manifest.ids[1]);
    check(Identity, |x| x.manifest.last_issued -= 1);
    check(Value(Field::Transform), |x| {
        x.model.transforms_mut()[0] = f32::NAN
    });
    check(Value(Field::VarianceSh), |x| {
        x.adam.second[1].values[0] = -1.
    });
    check(Bounds, |x| x.manifest.contract.bounds[0][1] = f64::INFINITY);
    check(Unexpected(Field::Rates), |x| {
        x.manifest.fields.insert(Field::Rates);
    });
    if s.statistics.is_some() {
        check(Missing(Field::Weight), |x| x.statistics = None);
        check(Dimensions, |x| {
            x.statistics.as_mut().unwrap()[0].shape[0] += 1
        });
        check(Value(Field::Radius), |x| {
            x.statistics.as_mut().unwrap()[2].values[0] = -1.
        });
    } else {
        check(Unexpected(Field::Weight), |x| {
            x.statistics = Some(x.adam.first.clone())
        });
    }
    assert!(gate.preflight(s).is_ok());
}

/// A real consumer that accidentally delivered an extra view. The lease
/// must fail closed even if the first sample has exactly the expected ID.
pub fn drift(gpu: &Gpu, f: &Fixture, trainer: &mut pensieve_brush::FixedTrainer, saved: &Snapshot) {
    use pensieve_scene::camera::Camera;
    struct Skip(Prefetch);
    impl SampleStream<Camera> for Skip {
        fn cursor(&self) -> Cursor {
            self.0.cursor()
        }
        fn training_ids(&self) -> Vec<u64> {
            self.0.training_ids()
        }
        fn receive(
            &mut self,
        ) -> Option<(
            pensieve_engine::TrainingSample,
            Box<dyn pensieve_engine::HostBatch<Camera>>,
        )> {
            let sample = self.0.receive();
            self.0.next()?.ok()?;
            sample
        }
    }
    let before = trainer.checkpoint().unwrap();
    let mut stream = Skip(queue(f, START));
    {
        let mut gate = trainer
            .step_boundary(gpu, f.binding.clone(), &mut stream)
            .unwrap();
        assert_eq!(gate.begin_step(), Err(Rejection::OutOfSync));
        barrier(&gate, Some(saved), Rejection::OutOfSync);
        assert_eq!(gate.flush(), Err(Rejection::OutOfSync));
    }
    let after = trainer.checkpoint().unwrap();
    assert_eq!(before.completed, after.completed);
    assert_eq!(before.adam, after.adam);
    assert_eq!(before.statistics, after.statistics);
    assert_eq!(before.model.into_parts(), after.model.into_parts());
    assert_eq!(stream.cursor().position, 2);
    println!("DRIFT actual=2 expected=1 capture=OutOfSync preflight=OutOfSync unchanged");
}

#[cfg(not(feature = "internal-training"))]
pub fn branch(
    gpu: &Gpu,
    f: &Fixture,
    source: &pensieve_application::retrain::Run<'_>,
    original: &Snapshot,
) {
    use pensieve_application::retrain::Destination;
    use pensieve_core::{AssetId, Cancellation, SceneNodeId, TrainingRunId};
    use pensieve_editor::{EditCommandHistory, EditCommandTarget};
    let mut edit = source.edit().unwrap();
    let (lease, frame) = edit.lock().unwrap();
    let target = EditCommandTarget {
        document_id: 176,
        asset: AssetId(source.record().asset),
        instance: SceneNodeId(1),
    };
    let history = EditCommandHistory::bind(edit.scheduler(), lease, &frame, gpu, target).unwrap();
    let dest = Destination {
        run: TrainingRunId(177),
        asset: AssetId(472),
        schedule: source.record().schedule(),
    };
    let mut run = edit
        .branch(
            TrainingRunId(source.record().run),
            lease,
            &frame,
            &history,
            dest,
            &Cancellation::default(),
        )
        .unwrap();
    let mut feed = queue(f, START);
    let mut gate = run.step_boundary(f.binding.dataset, &mut feed).unwrap();
    gate.begin_step().unwrap();
    gate.finish_step().unwrap();
    gate.flush().unwrap();
    let live = gate.capture().unwrap();
    let seal = live.manifest.contract.binding.lineage.as_ref().unwrap();
    assert_eq!(
        (seal.source_run, seal.source_step),
        (source.record().run, STEPS)
    );
    gate.preflight(&live).unwrap();
    assert_eq!(gate.preflight(original), Err(Rejection::Branch));
    let mut altered = live.clone();
    altered
        .manifest
        .contract
        .binding
        .lineage
        .as_mut()
        .unwrap()
        .record[0] ^= 1;
    assert_eq!(gate.preflight(&altered), Err(Rejection::Branch));
    altered.manifest.contract.binding.lineage = None;
    assert_eq!(gate.preflight(&altered), Err(Rejection::Branch));
    assert_eq!(blocks(&gate.capture().unwrap()), blocks(&live));
    println!("BRANCH sealed={seal:?} foreign,changed,missing rejected unchanged");
}
