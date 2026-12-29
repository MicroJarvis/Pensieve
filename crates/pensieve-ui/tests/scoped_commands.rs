use egui::{Key, Modifiers};
use pensieve_ui::commands::*;

#[test]
fn catalog_round_trips_identity_category_and_platform() {
    let registry = Registry::new(COMMANDS).unwrap();
    for category in [
        Category::View,
        Category::Camera,
        Category::Selection,
        Category::Diagnostics,
        Category::Editing,
        Category::Drawer,
    ] {
        assert!(registry.entries().iter().any(|d| d.category == category));
    }
    for d in registry.entries() {
        assert_eq!(registry.by_id(d.id).unwrap().command, d.command);
        assert!(!d.id.is_empty() && !d.title.is_empty());
        for &key in d.shortcuts {
            for platform in [Platform::Mac, Platform::Other] {
                let m = Modifiers {
                    shift: key.shift,
                    ctrl: key.primary && platform == Platform::Other,
                    mac_cmd: key.primary && platform == Platform::Mac,
                    ..Default::default()
                };
                let label = key.label(platform);
                assert_eq!(label.contains("⌘"), m.mac_cmd);
                assert_eq!(label.contains("Ctrl"), m.ctrl);
                assert_eq!(
                    Shortcut::from_event(platform, key.key, m, key.numpad),
                    Some(key)
                );
                println!(
                    "id={} category={:?} scope={:?} platform={platform:?} label={label} matched=1",
                    d.id, d.category, d.scope
                );
            }
        }
    }
    assert_eq!(
        Shortcut::from_event(Platform::Mac, Key::S, Modifiers::CTRL, false),
        None
    );
    assert_eq!(
        Shortcut::from_event(Platform::Other, Key::S, Modifiers::MAC_CMD, false),
        None
    );
    let c = Context::default();
    for (pad, cmd) in [(true, Command::Projection), (false, Command::Animate)] {
        assert_eq!(
            registry
                .lookup(
                    Shortcut {
                        numpad: pad,
                        ..Shortcut::bare(Key::Num5)
                    },
                    &c
                )
                .unwrap()
                .command,
            cmd
        );
    }
}

#[test]
fn rejected_overlapping_bindings_and_duplicate_ids() {
    let registry = Registry::new(COMMANDS).unwrap();
    let scale = *registry.by_id("edit.scale").unwrap();
    let rectangle = *registry.by_id("select.rectangle").unwrap();
    assert!(Registry::new(&[scale, rectangle]).is_ok());
    assert!(matches!(
        Registry::new(&[scale, scale]),
        Err(Conflict::Identity(_))
    ));
    for scope in [
        Scope::Global,
        Scope::Orbit,
        Scope::Tree,
        Scope::Timeline,
        Scope::Brush,
        Scope::NonEdit,
        Scope::InspectOrClean,
    ] {
        let conflict = [Descriptor { scope, ..scale }, rectangle];
        let error = Registry::new(&conflict).unwrap_err();
        println!("negative scope={scope:?} conflict={error:?}");
        assert!(matches!(
            error,
            Conflict::Binding(_, "edit.scale", "select.rectangle")
        ));
    }
}

#[test]
fn rejected_ambiguous_delete_and_disabled_targets_never_fall_back() {
    let r = Registry::new(COMMANDS).unwrap();
    let delete = |c: &Context| {
        r.by_id("edit.delete")
            .unwrap()
            .resolve(c)
            .map(|i| i.target.unwrap())
    };
    let mut c = Context {
        selected_nodes: 1,
        ..Default::default()
    };
    assert_eq!(delete(&c), Err(Disabled::NoSelection));
    c.focus = Focus::Tree;
    assert_eq!(delete(&c), Ok(Target::TreeNodes));
    c.selected_points = 1;
    assert_eq!(delete(&c), Ok(Target::Gaussians));
    c.focus = Focus::Keyframes;
    assert_eq!(delete(&c), Err(Disabled::NoSelection));
    c.selected_frames = 1;
    assert_eq!(delete(&c), Ok(Target::Keyframes));
    c.read_only = true;
    assert_eq!(delete(&c), Err(Disabled::ReadOnly));
    c.read_only = false;
    c.busy = true;
    assert_eq!(delete(&c), Err(Disabled::Busy));
    c.busy = false;
    c.ambiguous = Some("Oak, Maple".into());
    println!("negative context={c:?} delete={:?}", delete(&c));
    assert_eq!(delete(&c), Err(Disabled::Ambiguous("Oak, Maple".into())));
    assert_eq!(
        r.by_id("edit.delete_card")
            .unwrap()
            .resolve(&c)
            .unwrap()
            .target,
        Some(Target::Card)
    );
}

#[test]
fn mode_matrix_and_availability_match_replay() {
    let r = Registry::new(COMMANDS).unwrap();
    let mut c = Context::default();
    for id in [
        "mode.inspect",
        "mode.clean",
        "mode.edit",
        "mode.animate",
        "project.save",
        "view.zen",
    ] {
        assert!(r.by_id(id).unwrap().resolve(&c).is_err());
    }
    assert!(r.by_id("mode.train").unwrap().resolve(&c).is_ok());
    c.model = true;
    c.project = true;
    c.read_only = true;
    assert_eq!(
        r.by_id("project.save").unwrap().resolve(&c),
        Err(Disabled::ReadOnly)
    );
    assert!(r.by_id("project.save_as").unwrap().resolve(&c).is_ok());
    assert_eq!(
        r.by_id("edit.translate").unwrap().resolve(&c),
        Err(Disabled::NoVisibleTarget)
    );
    c.editable_target = true;
    for mode in [
        Mode::Inspect,
        Mode::Clean,
        Mode::Edit,
        Mode::Train,
        Mode::Animate,
    ] {
        c.mode = mode;
        for digit in [Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5] {
            let d = r.lookup(Shortcut::bare(digit), &c).unwrap();
            let intent = d.resolve(&c).unwrap();
            println!("mode={mode:?} digit={digit:?} intent={intent:?}");
            assert_eq!(r.by_id(d.id).unwrap().resolve(&c), Ok(intent));
        }
    }
}

#[test]
fn rejected_stale_all_points_confirmation_and_read_only_write() {
    use pensieve_scene::{AssetId, PointVersion};
    let delete = Registry::new(COMMANDS)
        .unwrap()
        .by_id("edit.delete")
        .unwrap();
    let set = PointSet {
        version: PointVersion {
            asset: AssetId(9),
            topology: 3,
            data: 8,
        },
        total: 42,
    };
    let mut c = Context {
        selected_points: 42,
        point_set: Some(set),
        ..Default::default()
    };
    let frozen = delete.resolve(&c).unwrap().confirm_all.unwrap();
    assert!(delete.confirm_delete_all(frozen, &c).is_ok());
    for changed in [
        PointSet { total: 43, ..set },
        PointSet {
            version: PointVersion {
                data: 9,
                ..set.version
            },
            ..set
        },
    ] {
        c.point_set = Some(changed);
        c.selected_points = changed.total;
        println!(
            "negative frozen={frozen:?} current={changed:?} result={:?}",
            delete.confirm_delete_all(frozen, &c)
        );
        assert_eq!(
            delete.confirm_delete_all(frozen, &c),
            Err(Disabled::StaleSelection)
        );
    }
    c.read_only = true;
    assert_eq!(
        delete.confirm_delete_all(frozen, &c),
        Err(Disabled::ReadOnly)
    );
    assert!(
        Registry::new(COMMANDS)
            .unwrap()
            .by_id("select.isolate")
            .unwrap()
            .resolve(&c)
            .is_ok()
    );
}

#[test]
fn rejected_question_alias_on_shift_slash() {
    let r = Registry::new(COMMANDS).unwrap();
    let help = *r.by_id("view.shortcuts").unwrap();
    const QUESTION: &[Shortcut] = &[Shortcut::bare(Key::Questionmark)];
    let alias = Descriptor {
        shortcuts: QUESTION,
        ..*r.by_id("overlay.grid").unwrap()
    };
    let entries = [help, alias];
    let rejected = Registry::new(&entries).unwrap_err();
    println!("negative alias={rejected:?}");
    assert!(matches!(
        rejected,
        Conflict::Binding(_, "view.shortcuts", "overlay.grid")
    ));
}
