//! Exercise the production DLG-07 recovery card through Native<Studio> frames.
//! The trigger is test-only state setup. Every assertion after that point uses
//! the real Studio raw-input hook, shell budget request, and egui card.
#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;
use eframe::egui::{self, Pos2};

#[test]
fn budget_recovery_dlg07_native_frames() {
    app::top_metal_frames(|d, root| {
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
