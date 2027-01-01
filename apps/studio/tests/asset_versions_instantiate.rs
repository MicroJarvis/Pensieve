//! UI-P1-C6. One native Metal owner for the whole asset lifecycle.
use pensieve_ui::i18n::{self, Language};

#[test]
fn c6_asset_catalog_bilingual() {
    i18n::validate_catalog().unwrap();
    for entry in i18n::CATALOG
        .iter()
        .filter(|entry| entry.key.starts_with("asset."))
    {
        assert!(!entry.zh.is_empty() && !entry.en.is_empty() && entry.zh != entry.en);
    }
    assert_eq!(
        i18n::text("asset.empty", Language::Zh),
        Some("拖入模型或完成训练后资产将在此建立血缘库")
    );
    assert_eq!(
        i18n::text("asset.lock", Language::Zh),
        Some("请先暂停并锁定快照")
    );
}

#[cfg(target_os = "macos")]
#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

#[cfg(target_os = "macos")]
mod metal {
    use super::{Language, app, i18n};
    use app::{Desktop, Studio, scene_bridge::SceneBridgeError};
    use eframe::egui::{Event, Key, Modifiers, PointerButton, Pos2, pos2};
    use pensieve_application::viewer::{AssetId, IMPORTS_ROOT, SceneNodeId, SceneState, Target};
    use pensieve_brush::BrushViewer;
    use pensieve_studio::dialogs::Outcome;
    use std::{path::Path, time::Instant};

    type State = (
        SceneState,
        Option<Target>,
        usize,
        usize,
        bool,
        Vec<(AssetId, usize, usize)>,
    );
    fn state(s: &Studio) -> State {
        let v = &s.viewer;
        (
            v.scene_state().unwrap(),
            v.selected().and_then(|id| v.target(id).ok()),
            s.scene_bridge.cursor(),
            s.scene_bridge.redo_len(),
            s.exit_dirty(),
            v.versions()
                .keys()
                .filter_map(|&id| {
                    Some((
                        id,
                        v.gpu().asset_status(id).ok()?.references,
                        v.gpu().asset_holders(id).unwrap().histories,
                    ))
                })
                .collect(),
        )
    }
    fn refs(s: &Studio, expected: &[(u64, usize, usize)]) {
        let actual = state(s).5;
        assert_eq!(
            actual,
            expected
                .iter()
                .map(|&(asset, r, h)| (AssetId(asset), r, h))
                .collect::<Vec<_>>()
        );
        println!(
            "cursor={} redo={} dirty={} refs (asset,instances,history)={actual:?}",
            s.scene_bridge.cursor(),
            s.scene_bridge.redo_len(),
            s.exit_dirty()
        );
    }
    fn ply(path: &Path, n: usize, k: usize) {
        let mut header = format!("ply\nformat binary_little_endian 1.0\nelement vertex {n}\n");
        for field in
            "x y z rot_0 rot_1 rot_2 rot_3 scale_0 scale_1 scale_2 opacity f_dc_0 f_dc_1 f_dc_2"
                .split_whitespace()
        {
            header.push_str(&format!("property float {field}\n"));
        }
        for i in 0..3 * (k - 1) {
            header.push_str(&format!("property float f_rest_{i}\n"));
        }
        let mut data = (header + "end_header\n").into_bytes();
        for i in 0..n {
            for value in [
                0.05 * i as f32,
                0.,
                0.,
                1.,
                0.,
                0.,
                0.,
                -2.,
                -2.,
                -2.,
                2.,
                -1.,
                1.,
                0.,
            ] {
                data.extend(value.to_le_bytes());
            }
            data.resize(data.len() + 12 * (k - 1), 0);
        }
        std::fs::write(path, data).unwrap();
    }
    fn click(d: &mut Desktop, text: &str) {
        d.click(d.label(text));
        d.draw(vec![]);
        d.draw(vec![]);
    }
    fn card(d: &Desktop, text: &str, index: usize) -> Pos2 {
        d.labels
            .iter()
            .filter(|(s, p)| s == text && p.x < 320.)
            .nth(index)
            .unwrap_or_else(|| panic!("missing {text} index={index} {:?}", d.labels))
            .1
    }
    fn rendered(d: &mut Desktop, node: u64, asset: u64) -> Vec<u8> {
        for _ in 0..20 {
            d.draw(vec![]);
            if d.native.app.sampled_request.is_some() {
                break;
            }
        }
        let app = &d.native.app;
        let req = app.sampled_request.as_ref().unwrap();
        assert!(
            req.instances()
                .unwrap()
                .iter()
                .any(|i| i.node == SceneNodeId(node) && i.asset == AssetId(asset))
        );
        let center = app.sampled.unwrap().0.center();
        let bytes = d.composite_ppm();
        let start = bytes.len() - 3 * d.size.x as usize * d.size.y as usize;
        let mut pixels = Vec::new();
        for y in center.y as usize - 100..center.y as usize + 100 {
            let offset = start + (y * d.size.x as usize + center.x as usize - 100) * 3;
            pixels.extend_from_slice(&bytes[offset..offset + 600]);
        }
        pixels
    }
    fn history(d: &mut Desktop, redo: bool) {
        let modifiers = if redo {
            Modifiers::COMMAND | Modifiers::SHIFT
        } else {
            Modifiers::COMMAND
        };
        d.draw(
            [true, false]
                .map(|pressed| Event::Key {
                    key: Key::Z,
                    physical_key: Some(Key::Z),
                    pressed,
                    repeat: false,
                    modifiers,
                })
                .to_vec(),
        );
        d.draw(vec![]);
        d.draw(vec![]);
    }
    #[derive(Debug, PartialEq, Eq)]
    struct Sources {
        host_sets: u64,
        device_slices: u64,
        host: [usize; 4],
        gpu: Vec<(u64, u64, usize)>,
    }
    fn sources(s: &Studio, id: u64) -> Sources {
        let host = s.assets.get(AssetId(id)).unwrap();
        let p = host.points().parameters();
        let mut gpu = Vec::new();
        BrushViewer::inspect_parameters(s.viewer.gpu(), AssetId(id), |buf, offset, bytes| {
            gpu.push((buf, offset, bytes.len()))
        })
        .unwrap();
        assert_eq!(gpu.len(), 3);
        let result = Sources {
            host_sets: s.assets.source_allocations(),
            device_slices: BrushViewer::source_allocations(),
            host: [
                std::sync::Arc::as_ptr(&host) as usize,
                p.transforms().as_ptr() as usize,
                p.sh().as_ptr() as usize,
                p.opacity_logits().as_ptr() as usize,
            ],
            gpu,
        };
        println!("source #{id} (device bytes verified) {result:?}");
        result
    }
    fn hover(d: &mut Desktop, at: Pos2, reason: &str) {
        d.dwell(at);
        d.label(reason);
        let before = state(&d.native.app);
        d.click(at);
        d.draw(vec![]);
        assert_eq!(state(&d.native.app), before);
        println!("disabled at {at:?}, 9 stationary frames and rejected click · {reason}");
    }

    fn switch_language(d: &mut Desktop, lang: Language) {
        d.top_item(if lang == Language::En { "EN" } else { "ZH" });
        d.draw(vec![]);
    }
    fn wait(d: &mut Desktop, done: impl Fn(&Desktop) -> bool) {
        let start = Instant::now();
        while !done(d) {
            assert!(start.elapsed().as_secs() < 15, "timeout {:?}", d.labels);
            d.draw(vec![]);
        }
    }
    fn balance(s: &Studio) -> [u64; 4] {
        let h = s.assets.cpu_ledger().snapshot();
        let g = s.viewer.gpu().ledger().snapshot();
        [h.active, h.reserved, g.active, g.reserved]
    }
    fn rejected(d: &mut Desktop, attempt: impl FnOnce(&mut Desktop)) {
        d.draw(vec![]);
        d.draw(vec![]);
        let before = state(&d.native.app);
        let ledger = balance(&d.native.app);
        d.native.app.scene_bridge.fail_next_publish_for_tests();
        attempt(d);
        for _ in 0..8 {
            d.draw(vec![]);
            assert_eq!(state(&d.native.app), before);
        }
        d.label(i18n::text("asset.failed", Language::En).unwrap());
        assert_eq!(balance(&d.native.app), ledger);
        d.snapshot(&format!(
            "rejected-{}-{}",
            before.2,
            d.ctx.cumulative_frame_nr()
        ));
        click(d, "Close");
        println!(
            "GPU bind rejected, idle=8 cursor={} redo={} ledger={ledger:?}",
            before.2, before.3
        );
    }
    fn mounted_versions(d: &mut Desktop, root: &Path) {
        use pensieve_editor::document::{Document, Instance, Kind, Node, Scene};
        use pensieve_project::{AssetLineage, Project};
        use pensieve_scene::AssetPoints;
        use std::sync::Arc;
        let path = root.join("disk.pensieve");
        let mut disk = Project::create(&path, "c6", "Disk library").unwrap();
        let model = |id| {
            d.native
                .app
                .assets
                .get(AssetId(id))
                .unwrap()
                .points()
                .parameters()
                .clone()
        };
        let mut points = AssetPoints::fresh(AssetId(17), model(1)).unwrap();
        let v0 = points.version();
        disk.save_gaussian_asset(&points, Default::default(), 2)
            .unwrap();
        points.reimport(v0, model(2)).unwrap();
        let v1 = points.version();
        disk.save_gaussian_asset(
            &points,
            AssetLineage {
                parent_version: Some(v0),
                sources: vec![],
            },
            2,
        )
        .unwrap();
        let scene = Scene {
            id: 1,
            nodes: vec![Node::new(
                1,
                None,
                "Cedar",
                Kind::Instance(Instance::new(v1)),
            )],
            ..Default::default()
        };
        let doc = Document::new(scene, [Arc::new(points)]).unwrap();
        disk.save_scene(&doc, &Default::default()).unwrap();
        drop(disk);
        d.top_item("Open Project");
        d.draw(vec![]);
        d.draw(vec![]);
        click(d, "Discard and leave");
        d.label("Open");
        d.enter_path(&path, "Open");
        d.draw(vec![]);
        d.label("Disk library");
        click(d, "Assets");
        for text in [
            "#17 v0.0",
            "#17 v1.1",
            "#17  Cedar",
            "Instances 0",
            "Instances 1",
            "56 B",
            "184 B",
        ] {
            d.label(text);
        }
        assert!(!d.has("#1  shell.ply"));
        assert_eq!(d.native.app.viewer.versions().len(), 1);
        assert_eq!(d.native.app.scene_bridge.cursor(), 0);
        click(d, "#17  Cedar");
        assert_eq!(d.native.app.asset_panel.browsing(), Some(v1));
        assert!(!d.native.app.exit_dirty());
        d.dwell(card(d, "Reload to GPU", 1));
        d.label(i18n::text("asset.metadata_hint", Language::En).unwrap());
        d.snapshot("mounted-generations");
        println!("C6 disk library #17 v0.0 and v1.1, restored scene asset and verified lineage");
    }

    // Separate transaction-level invariants on the already registered GPU.
    fn transactions(s: &mut Studio, stale: Target, released: pensieve_scene::PointVersion) {
        use SceneBridgeError::{NoOp, ReadOnly, StaleTarget, Unavailable, Unlocked};
        let target = s.viewer.target(SceneNodeId(4)).unwrap();
        let alt = s.viewer.versions()[&AssetId(1)].version;
        let stable = state(s);
        assert_eq!(
            s.scene_bridge.replace(&mut s.viewer, stale, alt),
            Err(StaleTarget)
        );
        assert_eq!(
            s.scene_bridge
                .replace(&mut s.viewer, target, target.expected),
            Err(NoOp)
        );
        assert_eq!(
            s.scene_bridge.instantiate(&mut s.viewer, released),
            Err(Unavailable)
        );
        assert_eq!(
            s.scene_bridge.replace(&mut s.viewer, target, released),
            Err(Unavailable)
        );
        s.scene_bridge.set_read_only(true);
        assert_eq!(
            s.scene_bridge.replace(&mut s.viewer, target, alt),
            Err(ReadOnly)
        );
        assert_eq!(
            s.scene_bridge.instantiate(&mut s.viewer, alt),
            Err(ReadOnly)
        );
        s.scene_bridge.set_read_only(false);
        let lease = s.viewer.share_gpu();
        assert_eq!(
            s.scene_bridge.replace(&mut s.viewer, target, alt),
            Err(Unlocked)
        );
        assert_eq!(
            s.scene_bridge.instantiate(&mut s.viewer, alt),
            Err(Unlocked)
        );
        drop(lease);
        assert_eq!(state(s), stable);
        s.viewer.select(SceneNodeId(3)).unwrap();
        let moved = state(s);
        assert_eq!(
            s.scene_bridge.replace(&mut s.viewer, target, alt),
            Err(StaleTarget)
        );
        assert_eq!(state(s), moved);
        s.scene_bridge.delete(&mut s.viewer, target.node).unwrap();
        let deleted = state(s);
        assert_eq!(
            s.scene_bridge.replace(&mut s.viewer, target, alt),
            Err(StaleTarget)
        );
        assert_eq!(state(s), deleted);
        s.scene_bridge.undo(&mut s.viewer).unwrap();
        s.viewer.select(target.node).unwrap();
        let restored = state(s);
        assert_eq!(
            s.scene_bridge.replace(&mut s.viewer, target, alt),
            Err(StaleTarget)
        );
        assert_eq!(state(s), restored);
        println!(
            "C6 transaction unit checks: stale, moved, deleted, restored, same, metadata, training and permissions"
        );
    }

    #[test]
    fn c6_asset_versions_native_metal() {
        let mut ledgers = None;
        app::top_metal_frames(|d, root| {
            assert!(!d.native.app.viewer.all_effectively_hidden());
            ledgers = Some((
                d.native.app.assets.cpu_ledger().clone(),
                d.native.app.viewer.gpu().ledger().clone(),
            ));
            click(d, "Assets");
            for lang in [Language::Zh, Language::En] {
                switch_language(d, lang);
                d.label(i18n::text("asset.empty", lang).unwrap());
                d.snapshot(&format!("empty-{lang:?}"));
            }
            d.press(Key::Escape, false);
            d.scene_fixture(root);
            let second = root.join("orchard.ply");
            ply(&second, 2, 4);
            d.drop_model(second.clone());
            d.draw(vec![]);
            click(d, "Assets");
            d.native.app.mark_scene_saved();
            let clean = state(&d.native.app);
            refs(&d.native.app, &[(1, 1, 0), (2, 1, 0)]);
            let first = d.native.app.viewer.versions()[&AssetId(1)].version;
            let original = d.native.app.viewer.versions()[&AssetId(2)].version;
            let first_card = "#1  shell.ply";
            let second_card = "#2  orchard.ply";
            d.label("Points 2");
            d.label("SH degree 1");
            d.label("184 B");
            d.dwell(d.label(first_card));
            d.label("Instances using this version in the scene · 1");
            d.snapshot("asset-hover");
            click(d, first_card);
            assert_eq!(d.native.app.asset_panel.browsing(), Some(first));
            assert_eq!(state(&d.native.app), clean);
            click(d, second_card);
            assert_eq!(d.native.app.asset_panel.browsing(), Some(original));
            assert_eq!(state(&d.native.app), clean);
            println!(
                "C6 two cards, selected instance, bindings, clean save point and history unchanged"
            );
            let before = sources(&d.native.app, 1);
            click(d, "Instantiate");
            let toast = d.label("Instantiated shell.ply · shared GPU memory, 0 MB added");
            assert!(toast.x > d.size.x * 0.7 && toast.y > d.size.y * 0.8);
            d.snapshot("instantiated");
            let instance = SceneNodeId(5);
            assert_eq!(d.native.app.viewer.selected(), Some(instance));
            assert_eq!(
                d.native.app.viewer.project().unwrap().nodes()[&instance].parent,
                Some(IMPORTS_ROOT)
            );
            assert_eq!(d.native.app.scene_bridge.cursor(), clean.2 + 1);
            assert!(d.native.app.exit_dirty());
            refs(&d.native.app, &[(1, 2, 0), (2, 1, 0)]);
            assert_eq!(sources(&d.native.app, 1), before);
            switch_language(d, Language::Zh);
            d.label("已实例化 shell.ply（共享显存，0 MB 增量）");
            d.snapshot("instantiated-zh");
            switch_language(d, Language::En);
            click(d, "Scene");
            d.label("#5  shell.ply");
            rejected(d, |d| history(d, false));
            history(d, false);
            refs(&d.native.app, &[(1, 1, 0), (2, 1, 0)]);
            rejected(d, |d| history(d, true));
            assert_eq!(d.native.app.viewer.selected(), clean.0.selected);
            assert!(!d.native.app.exit_dirty());
            history(d, true);
            refs(&d.native.app, &[(1, 2, 0), (2, 1, 0)]);
            assert_eq!(d.native.app.viewer.selected(), Some(instance));
            assert_eq!(sources(&d.native.app, 1), before);
            history(d, false);
            click(d, "Assets");
            let pixels = rendered(d, 4, 2);
            let target = d.native.app.viewer.target(SceneNodeId(4)).unwrap();
            let before = state(&d.native.app);
            click(d, first_card);
            assert_eq!(state(&d.native.app), before);
            let old_source = sources(&d.native.app, 2);
            let new_source = sources(&d.native.app, 1);
            d.snapshot("before-replace");
            click(d, "Replace selected");
            click(
                d,
                i18n::text("asset.replace_confirm_accept", Language::En).unwrap(),
            );
            refs(&d.native.app, &[(1, 2, 0), (2, 0, 1)]);
            assert!(d.native.app.exit_dirty());
            assert_eq!(d.native.app.scene_bridge.cursor(), before.2 + 1);
            assert_eq!(d.native.app.scene_bridge.redo_len(), 0);
            assert_eq!(sources(&d.native.app, 1), new_source);
            assert_eq!(sources(&d.native.app, 2), old_source);
            let changed = rendered(d, 4, 1);
            let different = pixels.iter().zip(&changed).filter(|(a, b)| a != b).count();
            assert!(different > 100);
            println!("viewport #4 asset 2 -> 1 changed_channels={different}/120000");
            d.label("Asset #1");
            d.label("Source shell.ply");
            d.snapshot("after-replace");
            history(d, false);
            refs(&d.native.app, &[(1, 1, 0), (2, 1, 0)]);
            assert_eq!(rendered(d, 4, 2), pixels);
            d.label("Asset #2");
            d.label("Source orchard.ply");
            assert!(!d.native.app.exit_dirty());
            assert_ne!(d.native.app.viewer.target(target.node).unwrap(), target);
            history(d, true);
            assert_eq!(rendered(d, 4, 1), changed);
            refs(&d.native.app, &[(1, 2, 0), (2, 0, 1)]);
            history(d, false);
            d.snapshot("restored");
            // Real pointer-down and release span an undo/redo ABA. The same
            // selected node and version cannot revive the old captured Target.
            let p = d.label("Replace selected");
            let button = |pressed| Event::PointerButton {
                pos: p,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            d.draw(vec![Event::PointerMoved(p), button(true)]);
            let previous = state(&d.native.app);
            d.draw(
                [true, false]
                    .into_iter()
                    .flat_map(|redo| {
                        [true, false].map(|pressed| Event::Key {
                            key: Key::Z,
                            physical_key: Some(Key::Z),
                            pressed,
                            repeat: false,
                            modifiers: if redo {
                                Modifiers::COMMAND | Modifiers::SHIFT
                            } else {
                                Modifiers::COMMAND
                            },
                        })
                    })
                    .collect(),
            );
            let unchanged = state(&d.native.app);
            assert_ne!(previous.1, unchanged.1);
            assert_eq!(previous.0, unchanged.0);
            d.draw(vec![button(false)]);
            for _ in 0..8 {
                d.draw(vec![]);
                assert_eq!(state(&d.native.app), unchanged);
            }
            d.label(i18n::text("asset.stale", Language::En).unwrap());
            d.snapshot("stale-aba");
            click(d, "Close");
            println!("C6 pointer-down A B A release rejected after keyboard redo+undo");
            for lang in [Language::Zh, Language::En] {
                let tr = |key| i18n::text(key, lang).unwrap();
                switch_language(d, lang);
                hover(d, card(d, tr("asset.replace"), 1), tr("asset.same"));
                hover(d, card(d, tr("asset.lineage"), 0), tr("asset.lineage_hint"));
                d.native.app.input.as_mut().unwrap().context.read_only = true;
                d.draw(vec![]);
                for key in ["asset.instantiate", "asset.replace", "asset.reimport"] {
                    hover(d, card(d, tr(key), 0), tr("project.readonly_hint"));
                }
                d.dwell(card(d, tr("asset.replace"), 0));
                d.snapshot(&format!("read-only-{lang:?}"));
                d.native.app.input.as_mut().unwrap().context.read_only = false;
                let lease = d.native.app.viewer.share_gpu();
                d.draw(vec![]);
                d.label(tr("asset.training"));
                for key in ["asset.instantiate", "asset.replace"] {
                    hover(d, card(d, tr(key), 0), tr("asset.lock"));
                }
                d.dwell(card(d, tr("asset.instantiate"), 0));
                d.snapshot(&format!("unlocked-{lang:?}"));
                drop(lease);
                click(d, tr("dock.scene"));
                for node in [Some("#1  Models"), Some("#2  Imports"), None] {
                    if let Some(node) = node {
                        click(d, node);
                    } else {
                        d.click(pos2(20., 600.));
                        d.draw(vec![]);
                        assert_eq!(d.native.app.viewer.selected(), None);
                    }
                    click(d, tr("dock.assets"));
                    hover(
                        d,
                        card(d, tr("asset.replace"), 0),
                        tr("asset.need_instance"),
                    );
                    click(d, tr("dock.scene"));
                }
                click(d, "#4  orchard.ply");
                click(d, tr("dock.assets"));
            }
            let filter = d
                .ctx
                .read_response(eframe::egui::Id::new("studio.filter"))
                .unwrap()
                .rect
                .center();
            d.click(filter);
            d.draw(vec![Event::Text("ORCH".into())]);
            d.draw(vec![]);
            d.draw(vec![]);
            d.label(second_card);
            assert!(!d.has(first_card));
            assert!(
                d.colors(second_card)
                    .iter()
                    .any(|(part, color)| part == "orch" && *color == pensieve_ui::theme::FOCUS)
            );
            d.snapshot("search");
            click(d, "×");
            d.label(first_card);
            // Check every failure across idle frames, including a clean save point
            // with a pending redo. All four ledger values must be unchanged.
            for label in ["Instantiate", "Replace selected"] {
                rejected(d, |d| {
                    click(d, label);
                    if label == "Replace selected" {
                        click(
                            d,
                            i18n::text("asset.replace_confirm_accept", Language::En).unwrap(),
                        );
                    }
                });
            }
            rejected(d, |d| history(d, true));
            history(d, true);
            rejected(d, |d| history(d, false));
            // Reattach a version already held for Undo. Release the old pin while
            // live and keep exactly one pin when detached again.
            d.click(card(d, "Instantiate", 1));
            d.draw(vec![]);
            refs(&d.native.app, &[(1, 2, 0), (2, 1, 0)]);
            history(d, false);
            refs(&d.native.app, &[(1, 2, 0), (2, 0, 1)]);
            history(d, false);
            refs(&d.native.app, &[(1, 1, 0), (2, 1, 0)]);
            println!("C6 detached version reattached without duplicate history pin");
            let stable = state(&d.native.app);
            d.native.app.test_picker = Some((Outcome::Cancelled, vec![]));
            click(d, "Reimport");
            d.draw(vec![]);
            assert_eq!(state(&d.native.app), stable);
            assert_eq!(d.native.app.test_picker.as_ref().unwrap().1, ["ply", "sog"]);
            ply(&second, 3, 9);
            d.native.app.test_picker = Some((Outcome::Selected(second.clone()), vec![]));
            let ledger = balance(&d.native.app);
            for upload in [true, false] {
                let gpu = d.native.app.viewer.gpu().ledger().clone();
                let reserved = if upload {
                    Some(
                        gpu.reserve(
                            gpu.budget().bytes() - gpu.snapshot().active - gpu.snapshot().reserved,
                        )
                        .unwrap(),
                    )
                } else {
                    d.native.app.scene_bridge.fail_next_publish_for_tests();
                    None
                };
                click(d, "Reimport");
                wait(d, |d| {
                    if upload {
                        d.has("Import budget recovery")
                    } else {
                        d.has("Task failed")
                    }
                });
                if upload {
                    assert!(!d.has("View reason"), "budget failure belongs to DLG-07");
                }
                drop(reserved);
                d.snapshot(if upload {
                    "reimport-upload-failed"
                } else {
                    "reimport-bind-failed"
                });
                click(d, "Close");
                if d.has("Close") {
                    click(d, "Close");
                }
                for _ in 0..8 {
                    d.draw(vec![]);
                    assert_eq!(state(&d.native.app), stable);
                }
                assert_eq!(balance(&d.native.app), ledger);
                println!("C6 reimport failed upload={upload} idle=8 ledger={ledger:?}");
            }
            click(d, "Reimport");
            wait(d, |d| d.native.app.viewer.versions().len() == 3);
            d.draw(vec![]);
            let new_version = d.native.app.viewer.selected_asset().unwrap().version;
            let new_id = new_version.asset.0;
            assert_eq!(
                d.native.app.viewer.versions()[&new_version.asset].parent_version,
                Some(original)
            );
            let new_card = format!("#{new_id}  orchard.ply");
            d.label(&new_card);
            d.label(second_card);
            for label in ["Points 3", "SH degree 2", "456 B", "Instances 0"] {
                card(d, label, 0);
            }
            for label in ["Points 3", "SH degree 2", "Parameters 456 B", "Instances 1"] {
                assert!(d.labels.iter().any(|(s, p)| s == label && p.x > 1100.));
            }
            refs(&d.native.app, &[(1, 1, 0), (2, 0, 1), (new_id, 1, 0)]);
            assert_eq!(d.native.app.scene_bridge.cursor(), stable.2 + 1);
            rendered(d, 4, new_id);
            d.snapshot("reimported");
            rejected(d, |d| history(d, false));
            history(d, false);
            rejected(d, |d| history(d, true));
            refs(&d.native.app, &[(1, 1, 0), (2, 1, 0), (new_id, 0, 1)]);
            assert!(!d.native.app.exit_dirty());
            history(d, true);
            let allocations = sources(&d.native.app, new_id);
            d.click(card(d, "Instantiate", 2));
            d.draw(vec![]);
            assert_eq!(sources(&d.native.app, new_id), allocations);
            refs(&d.native.app, &[(1, 1, 0), (2, 0, 1), (new_id, 2, 0)]);
            history(d, false);
            history(d, false);
            d.click(card(d, "Replace selected", 2));
            d.draw(vec![]);
            click(
                d,
                i18n::text("asset.replace_confirm_accept", Language::En).unwrap(),
            );
            refs(&d.native.app, &[(1, 1, 0), (2, 0, 1), (new_id, 1, 0)]);
            rendered(d, 4, new_id);
            history(d, false);
            refs(&d.native.app, &[(1, 1, 0), (2, 1, 0), (new_id, 0, 1)]);
            // A new C4 group truncates the only history that still needed the upload.
            click(d, "Scene");
            click(d, "+ New group");
            d.press(Key::Escape, false);
            d.draw(vec![]);
            assert_eq!(d.native.app.scene_bridge.redo_len(), 0);
            assert!(d.native.app.viewer.resolve(new_version).is_err());
            click(d, "#4  orchard.ply");
            click(d, "Assets");
            for lang in [Language::Zh, Language::En] {
                switch_language(d, lang);
                let tr = |key| i18n::text(key, lang).unwrap();
                d.label(tr("asset.metadata"));
                d.label("456 B");
                for (key, index) in [
                    ("asset.instantiate", 2),
                    ("asset.replace", 2),
                    ("asset.reload", 0),
                ] {
                    hover(d, card(d, tr(key), index), tr("asset.metadata_hint"));
                }
                d.dwell(d.label(tr("asset.reload")));
                d.snapshot(&format!("metadata-{lang:?}"));
            }
            println!(
                "C6 reimport same path 2 -> 3 points, SH 1 -> 2, 184 -> 456 bytes, C4 branch evicted to metadata"
            );
            // Only the library scrolls. Switching tabs preserves both offsets.
            let saved = state(&d.native.app);
            d.size.y = 495.;
            d.draw(vec![]);
            d.draw(vec![]);
            assert!(!d.has("Reload to GPU"));
            let camera = d.native.app.input.as_ref().unwrap().camera();
            d.draw(vec![Event::PointerMoved(pos2(48., 220.))]);
            d.draw(vec![Event::MouseWheel {
                unit: eframe::egui::MouseWheelUnit::Point,
                delta: eframe::egui::vec2(0., -420.),
                phase: eframe::egui::TouchPhase::Move,
                modifiers: Modifiers::NONE,
            }]);
            for _ in 0..6 {
                d.draw(vec![]);
            }
            d.label("Reload to GPU");
            assert!(!d.has(first_card));
            d.snapshot("scrolled");
            click(d, "Scene");
            d.label("#1  Models");
            click(d, "Assets");
            d.label("Reload to GPU");
            assert_eq!(state(&d.native.app), saved);
            assert_eq!(d.native.app.input.as_ref().unwrap().camera(), camera);
            d.size.y = 900.;
            d.draw(vec![]);
            d.draw(vec![]);
            println!("C6 independent dock scroll, unchanged camera and scene");
            let saved_graph = d.native.app.viewer.scene_state().unwrap();
            let mut run = saved_graph.clone();
            use pensieve_scene::{DatasetId, TrainingRunId};
            run.project.add_dataset(DatasetId(1), "synthetic").unwrap();
            run.project
                .add_training_run(TrainingRunId(1), DatasetId(1), AssetId(1))
                .unwrap();
            d.native.app.viewer.apply_scene_state(&run).unwrap();
            d.draw(vec![]);
            d.label("Source run");
            assert_eq!(d.native.app.viewer.asset_cards()[0].instances, 1);
            assert_eq!(
                d.native
                    .app
                    .viewer
                    .gpu()
                    .asset_status(AssetId(1))
                    .unwrap()
                    .references,
                2
            );
            d.snapshot("run");
            d.native.app.viewer.apply_scene_state(&saved_graph).unwrap();
            transactions(&mut d.native.app, target, new_version);
            d.draw(vec![]);
            mounted_versions(d, root);
        });
        let (host, gpu) = ledgers.unwrap();
        let (host, gpu) = (host.snapshot(), gpu.snapshot());
        println!("C6 drained host={host:?} gpu={gpu:?}");
        assert!(host.peak_active > 0 && gpu.peak_active > 0);
        assert_eq!(
            (host.active, host.reserved, gpu.active, gpu.reserved),
            (0, 0, 0, 0)
        );
    }
}
