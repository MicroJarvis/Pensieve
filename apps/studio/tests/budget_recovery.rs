//! Exercise the production DLG-07 recovery card through Native<Studio> frames.
//! The first recovery path is a real Load/jobs.poll budget failure. The later
//! assertions use the real Studio raw-input hook, shell budget request, and egui card.
#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;
use eframe::egui::{self, Pos2};

#[test]
fn budget_recovery_dlg07_native_frames() {
    app::top_metal_frames(|d, root| {
        let real_source = root.join("real-budget.ply");
        write_one_point_ply(&real_source);
        d.native.app.test_arm_real_budget_load();
        d.draw(vec![]);
        assert_eq!(
            d.native.app.viewer.gpu().ledger().budget(),
            pensieve_gpu::Budget::Custom(pensieve_gpu::Budget::STARTUP_BYTES)
        );
        d.native
            .app
            .test_queue_real_budget_load(real_source.clone());
        let mut entered = false;
        for _ in 0..120 {
            d.draw(vec![]);
            if d.has("Import budget recovery") {
                entered = true;
                break;
            }
        }
        assert!(
            entered,
            "real Load/jobs.poll budget failure did not enter DLG-07"
        );
        assert!(d.has("Requested") && d.has("Available") && d.has("Limit"));
        assert!(!d.has("View reason"), "Budget must not open DLG-08");
        d.click(d.label("Pro 8G"));
        d.draw(vec![]);
        assert_eq!(
            d.native.app.viewer.gpu().ledger().budget(),
            pensieve_gpu::Budget::Pro
        );
        let real_camera = d.native.app.input.as_ref().unwrap().camera();
        d.click(d.label("Retry import"));
        d.click(d.label("Retry import"));
        for _ in 0..180 {
            d.draw(vec![]);
            if d.has("Import complete real-budget.ply · 1 points") {
                break;
            }
        }
        assert!(d.has("Import complete real-budget.ply · 1 points"));
        assert_eq!(d.native.app.input.as_ref().unwrap().camera(), real_camera);

        // Detach the completed asset and release the test-only history pin.
        // The asset is now a real guarded reclaim candidate held by the GPU
        // catalog, so the next Load failure can exercise positive-byte reclaim.
        let reclaimable = d.native.app.test_detach_selected_for_reclaim();
        assert!(reclaimable > 0, "detached real asset must be reclaimable");
        d.native
            .app
            .test_trigger_budget_recovery(real_source.clone(), false);
        d.draw(vec![]);
        d.draw(vec![]);
        assert!(d.has("Import budget recovery"));
        let release = d.label("Release reclaimable memory");
        d.click(release);
        d.draw(vec![]);
        let released = d.native.app.test_budget_recovery_snapshot().unwrap();
        assert!(released.4.is_some_and(|bytes| bytes > 0));
        assert!(released.5.as_deref().is_some_and(|text| text.contains("B")));

        d.scene_fixture(root);
        let source = root.join("shell.ply");

        // Close owns the click and the first terminal failure does not reopen
        // the card on the next frame.
        d.native
            .app
            .test_trigger_budget_recovery(source.clone(), true);
        d.draw(vec![]);
        d.draw(vec![]);
        assert!(d.has("Import budget recovery"));
        assert!(d.has("Requested") && d.has("Available") && d.has("Limit"));
        assert!(d.has("GPU") && d.has("Uploading"));
        d.click(d.label("Close"));
        d.draw(vec![]);
        let closed = d.native.app.test_budget_recovery_snapshot().unwrap();
        assert!(!closed.0, "close must persist until a new terminal failure");

        // Re-open at the wide layout and exercise the real reclaim action.
        // The imported scene is live, so the guarded reclaimable set is empty.
        // The receipt still comes from the atomic before/after production path
        // and must report the measured zero-byte release and new availability.
        d.native
            .app
            .test_trigger_budget_recovery(source.clone(), true);
        d.draw(vec![]);
        d.draw(vec![]);
        let camera = d.native.app.input.as_ref().unwrap().camera();
        d.native.app.test_budget_recovery_reclaim(&d.ctx);
        d.draw(vec![]);
        assert_eq!(
            d.native.app.input.as_ref().unwrap().camera(),
            camera,
            "recovery actions must not reach Orbit/Fly"
        );
        let reclaimed = d.native.app.test_budget_recovery_snapshot().unwrap();
        assert_eq!(reclaimed.4, Some(0));
        assert!(reclaimed.5.as_deref().is_some_and(|s| s.contains("0 B")));
        assert!(d.has("Actually released 0 B"));

        // Raise is a real shell budget request consumed by Studio's workspace
        // frame. The card remains the owner while the request is applied.
        d.click(d.label("Pro 8G"));
        d.draw(vec![]);
        assert_eq!(
            d.native.app.viewer.gpu().ledger().budget(),
            pensieve_gpu::Budget::Pro
        );
        assert_eq!(d.native.app.preferences.budget, pensieve_gpu::Budget::Pro);

        // Retry keeps the replacement source and target context, and the
        // input isolation makes a double click idempotent at the app boundary.
        d.native
            .app
            .test_trigger_budget_recovery(source.clone(), true);
        d.draw(vec![]);
        d.draw(vec![]);
        let before = d.native.app.input.as_ref().unwrap().camera();
        let retry = d.label("Retry import");
        d.click(retry);
        let first = d.native.app.test_budget_recovery_snapshot().unwrap();
        assert!(first.0 && first.1 && first.2 == 1 && first.3);
        assert_eq!(d.native.app.input.as_ref().unwrap().camera(), before);
        d.click(d.label("Retry import"));
        let second = d.native.app.test_budget_recovery_snapshot().unwrap();
        assert!(second.0 && second.1 && second.2 == 1 && second.3);

        // The same real card remains clickable in the narrow layout. A click
        // inside it is restored to egui after dispatch, never to navigation.
        d.size = egui::vec2(959., 640.);
        d.native
            .app
            .test_trigger_budget_recovery(source.clone(), true);
        d.draw(vec![]);
        d.draw(vec![]);
        let card_point = d.label("Close");
        assert!(Pos2::new(card_point.x, card_point.y).x < 959.);
        d.click(card_point);
        d.draw(vec![]);
        let narrow = d.native.app.test_budget_recovery_snapshot().unwrap();
        assert_eq!(narrow.2, 0);
        assert!(!narrow.0);
        assert_eq!(d.native.app.input.as_ref().unwrap().camera(), before);
    });
}

fn write_one_point_ply(path: &std::path::Path) {
    let mut header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n".to_owned();
    for field in
        "x y z rot_0 rot_1 rot_2 rot_3 scale_0 scale_1 scale_2 opacity f_dc_0 f_dc_1 f_dc_2"
            .split_whitespace()
    {
        header.push_str(&format!("property float {field}\n"));
    }
    let mut data = (header + "end_header\n").into_bytes();
    for value in [0f32, 0., 0., 1., 0., 0., 0., -2., -2., -2., 1., 1., 0., 0.] {
        data.extend(value.to_le_bytes());
    }
    std::fs::write(path, data).unwrap();
}
