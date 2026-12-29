use super::*;

pub fn reject(path: &Path, g: &mut StepBoundary<'_>, inputs: Inputs<'_>) {
    use Rejection::*;
    let bytes = inputs.capture(g).unwrap();
    let state = g.capture().unwrap();
    let c = g.contract().clone();
    let p = Project::open_read_only(path).unwrap();
    let before = fs::read(path.join("project.json")).unwrap();
    let reject = |bad: &[u8], why| {
        assert_eq!(c.payload_blocks(5, bad, Some(&state)), Err(why));
        assert!(
            p.prepare_checkpoint(&c, clip(), &state, bad.to_vec())
                .is_err()
        );
    };
    for input in [
        b"ply\nformat ascii 1.0\n".as_slice(),
        b"PK\x03\x04meta.json",
    ] {
        reject(input, Version);
    }
    reject(&bytes[..bytes.len() - 1], Dimensions);
    for (tag, why) in [
        ("ENGN", Engine),
        ("BACK", Backend),
        ("RUNS", Branch),
        ("DATA", Dataset),
        ("VIEW", Dataset),
        ("CONF", Configuration),
        ("TYPE", Dtype),
        ("STEP", Step),
        ("CURS", Rejection::Cursor),
        ("ADAM", AdamCount),
        ("REFN", Refinement),
        ("PERM", Rejection::Cursor),
        ("RNGS", Configuration),
        ("HEAD", Rejection::Cursor),
        ("GENS", Generation),
        ("PIDS", Identity),
        ("TRNS", OutOfSync),
        ("MEAC", OutOfSync),
        ("VARC", OutOfSync),
        ("WGHT", OutOfSync),
    ] {
        let mut bad = bytes.clone();
        let i = bad.windows(4).position(|w| w == tag.as_bytes()).unwrap() + 12;
        bad[i] ^= 1;
        reject(&bad, why);
        assert!(inputs.restore(g, &bad, 3).is_err());
        assert_eq!(inputs.capture(g).unwrap(), bytes);
        println!("ENGINE179 {tag} {why:?} unchanged=true");
    }
    let mut wrong = c.clone();
    wrong.binding.dataset[0] ^= 1;
    assert!(matches!(
        p.load_checkpoint(&wrong, clip(), 5),
        Err(ProjectError::Invalid("checkpoint dataset"))
    ));
    let mut wrong = c.clone();
    wrong.schedule.initial.rotation *= 2.;
    assert!(matches!(
        p.load_checkpoint(&wrong, clip(), 5),
        Err(ProjectError::Invalid("checkpoint configuration"))
    ));
    let mut wrong = c.clone();
    wrong.binding.run = 20;
    assert!(matches!(
        p.load_checkpoint(&wrong, clip(), 5),
        Err(ProjectError::Invalid("checkpoint lineage"))
    ));

    for (args, code) in [
        (&["100", "4", "5"][..], "checkpoint_absent"),
        (&["100", "0", "3"], "usage"),
        (&["100", "../3", "5"], "usage"),
        (&["101", "5", "6"], "checkpoint_branch"),
        (
            &["100", "5", "6", "--seed", "129"],
            "checkpoint_incompatible",
        ),
    ] {
        cli(path, "resume", "10", args, Some(code));
    }
    cli(
        path,
        "resume",
        "99",
        &["100", "5", "6"],
        Some("checkpoint_invalid"),
    );
    cli(
        path,
        "resume",
        "20",
        &["200", "5", "6"],
        Some("checkpoint_branch"),
    );
    cli(
        path,
        "publish",
        "10",
        &["100", "3", "5"],
        Some("checkpoint_exists"),
    );
    let media = path.parent().unwrap().join("62.png");
    let original = fs::read(&media).unwrap();
    fs::write(&media, b"changed holdout").unwrap();
    cli(
        path,
        "resume",
        "10",
        &["100", "5", "6"],
        Some("checkpoint_dataset"),
    );
    fs::write(media, original).unwrap();

    let dir = directory(path, 5);
    let block = dir.join("parameters.bin");
    let original = fs::read(&block).unwrap();
    let corrupted = |case, reason| {
        let err = p.load_checkpoint(&c, clip(), 5).unwrap_err();
        assert!(
            matches!(err,ProjectError::Invalid(r) if r==reason),
            "{case} {err:?}"
        );
        cli(
            path,
            "resume",
            "10",
            &["100", "5", "6"],
            Some("checkpoint_invalid"),
        );
        assert_eq!(before, fs::read(path.join("project.json")).unwrap());
        println!("DISK179 {case} {reason}");
    };
    fs::remove_file(&block).unwrap();
    corrupted("missing", "checkpoint file set");
    std::os::unix::fs::symlink("context.bin", &block).unwrap();
    corrupted("symlink", "checkpoint file type");
    fs::remove_file(&block).unwrap();
    fs::write(&block, &original[1..]).unwrap();
    corrupted("truncated", "checkpoint length");
    for case in ["ply", "sog", "tamper"] {
        let mut bad = original.clone();
        match case {
            "ply" => bad[..4].copy_from_slice(b"ply\n"),
            "sog" => bad[..4].copy_from_slice(b"PK\x03\x04"),
            _ => bad[0] ^= 1,
        }
        fs::write(&block, bad).unwrap();
        corrupted(case, "checkpoint checksum");
    }
    fs::write(&block, original).unwrap();
    let seal = dir.join("manifest.sha256");
    let original = fs::read(&seal).unwrap();
    fs::write(&seal, [0; 32]).unwrap();
    corrupted("seal", "checkpoint manifest checksum");
    fs::write(&seal, original).unwrap();
    assert_eq!(g.last_report().unwrap().step, 5);
    assert_eq!(p.load_checkpoint(&c, clip(), 5).unwrap().unwrap(), bytes);
    list(path, &[3, 5]);
}
