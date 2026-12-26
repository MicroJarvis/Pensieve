use super::*;
use serde_json::{Value, json};
use std::fmt::Write;

fn frontend(root: &Path) {
    fs::create_dir(root).unwrap();
    fs::write(
        root.join("fixture.json"),
        include_bytes!("../../../pensieve-reconstruction/src/fixture.json"),
    )
    .unwrap();
    for (name, w, h) in [
        ("a.png", 80, 60),
        ("b.png", 128, 96),
        ("c.png", 80, 60),
        ("mask.png", 80, 60),
    ] {
        image::GrayImage::new(w, h).save(root.join(name)).unwrap();
    }
}

fn reviewed(w: &mut Wizard, root: &Path) -> Revision {
    w.inspect(Source::ReviewedFrontend, root).unwrap();
    let id = w.current().unwrap().revision().clone();
    w.confirm(&id).unwrap();
    id
}

#[test]
fn identity_is_local_and_expiry_revokes_even_after_confirmation() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("frontend");
    frontend(&root);
    let mut w = Wizard::new(Duration::from_secs(60));
    let mut other = Wizard::new(Duration::from_secs(60));
    let old = reviewed(&mut w, &root);
    let id = reviewed(&mut other, &root);
    assert_eq!(old.digest(), id.digest());
    assert_eq!(old.generation(), id.generation());
    assert_eq!(old.source(), id.source());
    let mut received = 0;
    let confirmation = w.confirm(&id);
    let delivery = w.deliver(&id, Some(Purpose::LocalFixture), |_, _| received += 1);
    println!("foreign confirmation={confirmation:?} delivery={delivery:?} received={received}");
    assert_eq!(confirmation, Err(Error::Stale), "foreign confirmation");
    assert_eq!(delivery, Err(Error::Stale));
    assert_eq!(received, 0);
    assert!(w.current().is_none());
    // Also reject the foreign token directly on an already confirmed snapshot.
    let mut third = Wizard::new(Duration::from_secs(60));
    let local = reviewed(&mut third, &root);
    assert_eq!(local.generation(), id.generation());
    assert_eq!(
        third.deliver(&id, Some(Purpose::LocalFixture), |_, _| received += 1),
        Err(Error::Stale)
    );
    assert_eq!(received, 0);
    assert!(third.current().is_none());
    other.lifetime = Duration::ZERO;
    assert_eq!(
        other.deliver(&id, Some(Purpose::LocalFixture), |_, _| panic!()),
        Err(Error::Stale)
    );
    assert!(other.current().is_none());
}

#[cfg(unix)]
#[test]
fn job_failure_revokes_and_success_requires_new_confirmation() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("frontend");
    frontend(&root);
    let mut w = Wizard::new(Duration::from_secs(60));
    let old = reviewed(&mut w, &root);
    let cancel = Cancellation::default();
    assert!(matches!(
        w.run_frontend(&external::fixture_job("exit"), &cancel, &root),
        Err(Error::Process(external::Failure {
            stage: external::Stage::Run,
            problem: external::Problem::Exit { code: Some(23), .. }
        }))
    ));
    assert_eq!(
        w.deliver(&old, Some(Purpose::LocalFixture), |_, _| panic!()),
        Err(Error::Stale)
    );
    w.run_frontend(&external::fixture_job("ok"), &cancel, &root)
        .unwrap();
    let snapshot = w.current().unwrap();
    assert!(!snapshot.confirmed());
    assert_eq!(snapshot.revision().generation(), old.generation() + 1);
}

// A single recording endpoint for both adapters. The model address must
// survive validation, confirmation and consumption of the wizard state.
#[derive(Default)]
struct Capture {
    events: String,
    overlays: String,
    diagnostics: Vec<Value>,
    received: Vec<Value>,
}

fn identity(id: &Revision) -> Value {
    json!({"route":format!("{:?}",id.source()), "generation":id.generation(), "sha256":id.digest()})
}

impl Capture {
    fn event(&mut self, case: &str, action: &str, w: &Wizard, id: &Revision) {
        let entry = json!({"case":case, "action":action, "requested":identity(id),
            "active":w.current().map(|s| identity(s.revision())),
            "confirmed":w.current().is_some_and(Inspection::confirmed), "received":self.received.len()});
        writeln!(self.events, "{entry}").unwrap();
    }

    fn overlays(&mut self, subject: &Inspection) {
        let id = subject.revision();
        let mut warnings = vec![];
        for (i, view) in subject.views().iter().enumerate() {
            if view.warning() {
                warnings.push(view.image);
            }
            let axes = serde_json::to_string(&view.axes).unwrap();
            let center = serde_json::to_string(&view.center).unwrap();
            let rgb = format!("{:x}", Sha256::digest(subject.rgb(i)));
            let prefix = format!(
                "{},{:?},{},{},{},\"{center}\",\"{axes}\",{rgb}",
                id.generation(),
                id.source(),
                id.digest(),
                view.image,
                view.camera
            );
            if view.tracks.is_empty() {
                writeln!(self.overlays, "{prefix},,,,,,,,{}", view.warning()).unwrap();
            }
            for track in &view.tracks {
                let [x, y] = track.observed;
                let [u, v] = track.projected.unwrap();
                writeln!(
                    self.overlays,
                    "{prefix},{},{},{x},{y},{u},{v},{},{}",
                    track.point,
                    track.keypoint,
                    track.residual().unwrap(),
                    track.warning()
                )
                .unwrap();
            }
        }
        self.diagnostics
            .push(json!({"id":identity(id),"warning_images":warnings}));
    }

    fn deliver(
        &mut self,
        w: &mut Wizard,
        id: &Revision,
        purpose: Option<Purpose>,
    ) -> Result<(), Error> {
        let address = w.current().map(|s| std::ptr::from_ref(s.model()));
        w.deliver(id, purpose, |actual, model| {
            assert!(std::ptr::eq(address.unwrap(), model));
            assert!(Arc::ptr_eq(&actual.0, &id.0));
            self.received
                .push(json!({"id":identity(actual), "model":model.manifest()}));
        })
    }

    fn save(&self, root: &Path) {
        for (name, data) in [
            ("wizard.jsonl", self.events.as_str()),
            ("overlay-reference.csv", self.overlays.as_str()),
            ("diagnostics.json", &json!(self.diagnostics).to_string()),
            (
                "handoff.json",
                &json!({"count": self.received.len(),"receipts":self.received}).to_string(),
            ),
        ] {
            fs::write(root.join(name), data).unwrap();
        }
    }
}

#[cfg(unix)]
#[test]
#[ignore = "run with tools/recheck_handoff.py and its private fixture roots"]
fn handoff_capture() {
    let out = PathBuf::from(std::env::var_os("PENSIEVE_REPLAY_126").unwrap());
    let front = out.join("frontend");
    frontend(&front);
    let mut w = Wizard::new(Duration::from_secs(60));
    let mut trace = Capture::default();
    trace.overlays.push_str("generation,route,sha256,image,camera,center,axes,rgb_sha256,point,index,x,y,u,v,residual,warning\n");
    let local = Some(Purpose::LocalFixture);
    for (name, source) in [
        ("frontend", Source::ReviewedFrontend),
        ("masked", Source::Existing),
        ("outlier", Source::Existing),
    ] {
        w.inspect(source, &out.join(name)).unwrap();
        let data = w.current().unwrap();
        let model = std::ptr::from_ref(data.model());
        let id = data.revision().clone();
        trace.event(name, "inspect", &w, &id);
        trace.overlays(data);
        assert_eq!(trace.deliver(&mut w, &id, local), Err(Error::Unconfirmed));
        trace.event(name, "Unconfirmed", &w, &id);
        w.confirm(&id).unwrap();
        assert!(std::ptr::eq(model, w.current().unwrap().model()));
        trace.event(name, "confirm", &w, &id);
        trace.deliver(&mut w, &id, local).unwrap();
        trace.event(name, "deliver", &w, &id);
        assert_eq!(trace.deliver(&mut w, &id, local), Err(Error::Stale));
        trace.event(name, "Stale", &w, &id);
    }
    for case in [
        "back",
        "cancel",
        "switch",
        "reload",
        "expired",
        "process",
        "bad-mask",
        "bad-map",
        "edited",
        "no-permission",
        "training",
    ] {
        let id = reviewed(&mut w, &front);
        trace.event(case, "confirm", &w, &id);
        let mut purpose = local;
        let mut expected = Error::Stale;
        match case {
            "back" | "cancel" => w.reset(),
            "switch" => w.inspect(Source::Existing, &out.join("masked")).unwrap(),
            "reload" => w.inspect(Source::ReviewedFrontend, &front).unwrap(),
            "expired" => w.lifetime = Duration::ZERO,
            "process" => assert!(matches!(
                w.run_frontend(
                    &external::fixture_job("exit"),
                    &Cancellation::default(),
                    &front
                ),
                Err(Error::Process(external::Failure {
                    stage: external::Stage::Run,
                    problem: external::Problem::Exit { code: Some(23), .. }
                }))
            )),
            "bad-mask" | "bad-map" => {
                let root = out.join(case);
                assert_eq!(w.inspect(Source::Existing, &root), Err(Error::Unreviewed));
                let err = colmap::read(
                    &root.join("sparse/0"),
                    &root,
                    Masks::Required,
                    "synthetic-122",
                    Scale::Unknown,
                    ScalePolicy::AllowUnknown,
                )
                .unwrap_err();
                assert_eq!(
                    err.to_string(),
                    if case == "bad-mask" {
                        "masks/sub/a.png.png: MaskFormat"
                    } else {
                        "frames[0].camera_id: MissingCamera(CameraId(44))"
                    }
                );
            }
            "edited" => fs::write(front.join("a.png"), b"changed").unwrap(),
            "no-permission" => {
                purpose = None;
                expected = Error::Denied;
            }
            "training" => {
                purpose = Some(Purpose::Training);
                expected = Error::Denied;
            }
            _ => unreachable!(),
        }
        trace.event(case, case, &w, &id);
        let err = trace.deliver(&mut w, &id, purpose).unwrap_err();
        assert_eq!(err, expected);
        trace.event(case, &format!("{err:?}"), &w, &id);
        if case == "edited" {
            image::GrayImage::new(80, 60)
                .save(front.join("a.png"))
                .unwrap();
        }
        w.lifetime = Duration::from_secs(60);
        assert!(w.current().is_none());
        assert_eq!(trace.received.len(), 3);
    }
    // Even a change to another admitted table set must force inspection.
    let direct = out.join("masked");
    let tables = ["sparse/0/images.bin", "sparse/0/points3D.bin"];
    for files in [&["images/sub/a.png"][..], &["masks/sub/a.png.png"], &tables] {
        for after in [false, true] {
            w.inspect(Source::Existing, &direct).unwrap();
            let id = w.current().unwrap().revision().clone();
            if after {
                w.confirm(&id).unwrap();
            }
            let originals: Vec<_> = files
                .iter()
                .map(|file| fs::read(direct.join(file)).unwrap())
                .collect();
            for file in files {
                if file.ends_with(".bin") {
                    fs::copy(out.join("outlier").join(file), direct.join(file)).unwrap();
                } else {
                    fs::write(direct.join(file), b"changed").unwrap();
                }
            }
            let attempt = if after {
                trace.deliver(&mut w, &id, local)
            } else {
                w.confirm(&id)
            };
            assert_eq!(attempt, Err(Error::Stale));
            assert!(w.current().is_none());
            for (file, original) in files.iter().zip(originals) {
                fs::write(direct.join(file), original).unwrap();
            }
        }
    }
    trace.save(&out);
}
