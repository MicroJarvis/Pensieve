use super::*;
pub fn branch(path: &Path, gpu: &Gpu, brush: &BrushViewer) {
    let dir = setup::create(path, gpu, brush, fixture::model());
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
