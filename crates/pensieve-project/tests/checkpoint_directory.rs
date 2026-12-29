//! Flat projects need no migration to list an empty catalog. A matching
//! directory planted next to a Run never establishes publication authority.
use pensieve_project::{Project, ProjectError};
use std::fs;

#[test]
fn missing_runs_do_not_create_catalogs() {
    let tmp = tempfile::tempdir().unwrap();
    let anchor = tmp.path().join("flat.pensieve");
    let project = Project::create(&anchor, "flat", "legacy").unwrap();
    assert!(project.checkpoint_steps("../runs").is_err());
    assert!(project.checkpoint_steps("missing").is_err());
    drop(project);
    assert!(
        Project::open_read_only(&anchor)
            .unwrap()
            .run_ids()
            .unwrap()
            .is_empty()
    );
    assert!(!anchor.join("training/runs").exists());
    assert!(!anchor.with_extension("pensieve.generations").exists());
}

#[test]
fn only_canonical_step_directories() {
    let temp = tempfile::tempdir().unwrap();
    let anchor = temp.path().join("empty.pensieve");
    let (project, _, _, _) = support::fixture(&anchor);
    let root = anchor.join("training/runs/10/checkpoints");
    assert_eq!(project.checkpoint_steps("10").unwrap(), Vec::<u32>::new());
    assert!(!root.exists());
    fs::create_dir(&root).unwrap();
    for name in [
        "step_0",
        "step_03",
        "step_+3",
        "step_4294967296",
        ".writing-tmp",
        "asset.ply",
    ] {
        fs::create_dir(root.join(name)).unwrap();
        assert!(matches!(
            project.checkpoint_steps("10"),
            Err(ProjectError::Invalid("checkpoint name"))
        ));
        fs::remove_dir(root.join(name)).unwrap();
    }
    fs::create_dir(root.join("step_3")).unwrap();
    assert!(matches!(
        project.checkpoint_steps("10"),
        Err(ProjectError::Invalid("unpublished checkpoint"))
    ));
    assert!(project.checkpoint_steps("20").unwrap().is_empty());
}
#[allow(dead_code)]
#[path = "support/scene.rs"]
mod support;
