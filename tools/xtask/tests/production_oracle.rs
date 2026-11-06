use spirula_io::TempHarness;
use spirula_xtask::production_oracle::check_sources;
use spirula_xtask::workspace_root;
use std::fs;

fn source_copy() -> TempHarness {
    let temp = TempHarness::new().unwrap();
    for file in ["observer.cpp", "build.py", "repackage.py"] {
        let relative = format!("tools/native-production-stage-golden/{file}");
        fs::copy(
            workspace_root().join(&relative),
            temp.prepare_file(&relative).unwrap(),
        )
        .unwrap();
    }
    temp
}
fn fixtures_copy() -> TempHarness {
    let temp = TempHarness::new().unwrap();
    let relative = "oracle/production-stage-v1/manifest.json";
    fs::copy(
        spirula_io::fixtures::default_fixture_root().join(relative),
        temp.prepare_file(relative).unwrap(),
    )
    .unwrap();
    temp
}

#[test]
fn external_fixture_root_and_workspace_sources_are_bound_independently() {
    let ws = source_copy();
    let fixtures = fixtures_copy();
    check_sources(ws.path(), fixtures.path()).unwrap();
    assert!(check_sources(ws.path(), ws.path()).is_err());
}
#[test]
fn each_stale_source_is_refused() {
    for file in ["observer.cpp", "build.py", "repackage.py"] {
        let ws = source_copy();
        let fixtures = fixtures_copy();
        let path = ws
            .path()
            .join(format!("tools/native-production-stage-golden/{file}"));
        fs::write(path, b"stale offline tool").unwrap();
        let error = check_sources(ws.path(), fixtures.path()).unwrap_err();
        assert!(
            error.contains("source identity mismatch") && error.contains(file),
            "{error}"
        );
    }
}
#[cfg(unix)]
#[test]
fn linked_source_is_refused() {
    let ws = source_copy();
    let fixtures = fixtures_copy();
    let relative = "tools/native-production-stage-golden/observer.cpp";
    fs::remove_file(ws.path().join(relative)).unwrap();
    std::os::unix::fs::symlink(workspace_root().join(relative), ws.path().join(relative)).unwrap();
    assert!(
        check_sources(ws.path(), fixtures.path())
            .unwrap_err()
            .contains("linked production")
    );
}

fn rng_copy() -> (TempHarness, TempHarness) {
    let ws = TempHarness::new().unwrap();
    for relative in spirula_io::oracle_manifest::production_rng::SOURCES {
        fs::copy(
            workspace_root().join(relative),
            ws.prepare_file(relative).unwrap(),
        )
        .unwrap();
    }
    let fixtures = TempHarness::new().unwrap();
    let relative = "oracle/production-rng-v1.json";
    fs::copy(
        spirula_io::fixtures::default_fixture_root().join(relative),
        fixtures.prepare_file(relative).unwrap(),
    )
    .unwrap();
    (ws, fixtures)
}
#[test]
fn rng_source_binding_supports_external_fixture_root_and_checks_all_six_tools() {
    use spirula_xtask::production_oracle::check_rng_sources;
    let (ws, fixtures) = rng_copy();
    check_rng_sources(ws.path(), fixtures.path()).unwrap();
    assert!(check_rng_sources(ws.path(), ws.path()).is_err());
    for relative in spirula_io::oracle_manifest::production_rng::SOURCES {
        let bytes = fs::read(ws.path().join(relative)).unwrap();
        fs::write(ws.path().join(relative), b"stale source").unwrap();
        let error = check_rng_sources(ws.path(), fixtures.path()).unwrap_err();
        assert!(
            error.contains("production RNG source identity mismatch") && error.contains(relative),
            "{error}"
        );
        fs::write(ws.path().join(relative), bytes).unwrap();
    }
}
#[cfg(unix)]
#[test]
fn rng_linked_source_is_refused_before_hash_admission() {
    use spirula_xtask::production_oracle::check_rng_sources;
    let (ws, fixtures) = rng_copy();
    let relative = "tools/native-production-rng-golden/data_manager.cpp";
    fs::remove_file(ws.path().join(relative)).unwrap();
    std::os::unix::fs::symlink(workspace_root().join(relative), ws.path().join(relative)).unwrap();
    assert!(
        check_rng_sources(ws.path(), fixtures.path())
            .unwrap_err()
            .contains("linked production")
    );
}

#[test]
fn sampling_sources_are_independently_bound_for_external_fixtures() {
    use spirula_xtask::production_oracle::check_sampling_sources;
    let ws = TempHarness::new().unwrap();
    let fixtures = TempHarness::new().unwrap();
    for relative in spirula_io::oracle_manifest::refinement_sampling::SOURCES {
        fs::copy(
            workspace_root().join(relative),
            ws.prepare_file(relative).unwrap(),
        )
        .unwrap();
    }
    let relative = "oracle/refinement-sampling-v1.json";
    fs::copy(
        spirula_io::fixtures::default_fixture_root().join(relative),
        fixtures.prepare_file(relative).unwrap(),
    )
    .unwrap();
    check_sampling_sources(ws.path(), fixtures.path()).unwrap();
    assert!(check_sampling_sources(ws.path(), ws.path()).is_err());
    for relative in spirula_io::oracle_manifest::refinement_sampling::SOURCES {
        let path = ws.path().join(relative);
        let original = fs::read(&path).unwrap();
        fs::write(&path, b"stale sampler observer").unwrap();
        let e = check_sampling_sources(ws.path(), fixtures.path()).unwrap_err();
        assert!(
            e.contains("refinement sampling source identity mismatch") && e.contains(relative),
            "{e}"
        );
        fs::write(&path, &original).unwrap();
        #[cfg(unix)]
        {
            fs::remove_file(&path).unwrap();
            std::os::unix::fs::symlink(workspace_root().join(relative), &path).unwrap();
            assert!(
                check_sampling_sources(ws.path(), fixtures.path())
                    .unwrap_err()
                    .contains("linked production")
            );
            fs::remove_file(&path).unwrap();
            fs::write(&path, &original).unwrap();
        }
    }
}
