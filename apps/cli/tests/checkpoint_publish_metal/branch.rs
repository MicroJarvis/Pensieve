use super::*;
use pensieve_application::retrain::{Destination, RunStore};
use pensieve_core::{Cancellation, SceneNodeId, TrainingRunId};
use pensieve_editor::{
    EditCommandHistory, EditCommandTarget,
    document::{Document, Scene, branch_lineage},
};
use pensieve_project::{AssetLineage, Retrain, Stage, Workflow};
use pensieve_scene::PointVersion;

pub fn branch(path: &Path, gpu: &Gpu, brush: &BrushViewer) {
    fixture::create(path);
    let dir = path.parent().unwrap().join("sealed");
    fs::create_dir(&dir).unwrap();
    let src = TrainingRunId(10);
    let dst = TrainingRunId(20);
    let dest = |run: TrainingRunId| Destination {
        run,
        asset: AssetId(run.0 * 10),
        schedule: schedule(),
    };
    {
        let mut project = Project::open(path).unwrap();
        let d = project.dataset("images").unwrap();
        let data = Dataset::synthetic(
            &d.reconstruction().unwrap(),
            &d.index().root,
            clip(),
            &d.index().sampling.validation,
        )
        .unwrap();
        let mut stream = data
            .prefetch(
                Cursor {
                    seed: 128,
                    position: 0,
                },
                2,
                Box::new(BrushLoader),
            )
            .unwrap();
        let store = RunStore::open(&dir, gpu, brush).unwrap();
        let mut source = store.create(dest(src), fixture::model()).unwrap();
        for _ in 0..3 {
            let s = stream.next().unwrap().unwrap();
            source
                .step(TrainingSample(s.id.0), s.batch.as_ref())
                .unwrap();
        }
        source.save().unwrap();
        let points = AssetPoints::trained(
            AssetId(100),
            source.trainer().checkpoint().unwrap().model,
            3,
        )
        .unwrap();
        let mut edit = source.edit().unwrap();
        let (lease, frame) = edit.lock().unwrap();
        let target = EditCommandTarget {
            document_id: 179,
            asset: AssetId(100),
            instance: SceneNodeId(1),
        };
        let history =
            EditCommandHistory::bind(edit.scheduler(), lease, &frame, gpu, target).unwrap();
        let child = edit
            .branch(
                src,
                lease,
                &frame,
                &history,
                dest(dst),
                &Cancellation::default(),
            )
            .unwrap();
        assert_eq!(child.trainer().completed(), 0);
        let (baseline, lineage) = branch_lineage(&store, dst).unwrap();
        project
            .save_gaussian_asset(
                &points,
                AssetLineage {
                    parent_version: Some(PointVersion {
                        asset: AssetId(100),
                        topology: 0,
                        data: 0,
                    }),
                    sources: vec![],
                },
                2,
            )
            .unwrap();
        let workflow = Workflow {
            stage: Stage::Train,
            dataset: Some("images".into()),
            active_run: Some("20".into()),
            retrain: Some(Retrain {
                run: 20,
                baseline,
                lineage,
            }),
        };
        project
            .save_scene(&Document::new(Scene::default(), []).unwrap(), &workflow)
            .unwrap();
    }
    let store = dir.to_str().unwrap();
    let saved = cli(
        path,
        "publish",
        "20",
        &["200", "0", "2", "--store", store],
        None,
    );
    let cold = cli(
        path,
        "resume",
        "20",
        &["200", "2", "4", "--store", store, "--trace"],
        None,
    );
    assert_eq!(saved["result"], cold["trace"][0]);
    assert_eq!(cold["result"]["step"], 4);
    cli(
        path,
        "resume",
        "20",
        &["100", "2", "4", "--store", store],
        Some("checkpoint_branch"),
    );
    let seal = dir.join("run-20/baseline.json");
    let bytes = fs::read(&seal).unwrap();
    fs::write(&seal, b"{}").unwrap();
    let bad = cli(
        path,
        "resume",
        "20",
        &["200", "2", "4", "--store", store],
        Some("checkpoint_invalid"),
    );
    assert!(bad["message"].as_str().unwrap().contains("baseline seal"));
    fs::write(seal, bytes).unwrap();
    println!("BRANCH179 parent=10 source=3 child=20 restored=2 continued=4");
}
