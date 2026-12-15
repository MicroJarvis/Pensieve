//! Optional Truck replay used to diagnose the first profiled pair-count divergence.
use super::ablation_tests::plan_for;
use super::*;
use crate::{GpuCapabilitySnapshot, gpu_appearance_forward::TestAppearanceFault};
use spirula_gpu::CapabilityRequest;
use spirula_io::ColmapLoadConfig;
use std::path::Path;

#[test]
fn owner_c06_truck_fixed_input_replay() {
    let Some(dataset) = std::env::var_os("SPIRULA_C06_TRUCK_DATASET") else {
        return;
    };
    let output = std::env::var_os("SPIRULA_C06_REPLAY_DIR").expect("replay output directory");
    let output = Path::new(&output);
    let cancel = CancelToken::new();
    let mut ctx = GpuContext::open(&CapabilityRequest::diagnose_default()).unwrap();
    let config = crate::expand_train_config(
        TrainConfig {
            quality: "medium".into(),
            num_iterations: 300,
            max_steps: Some(30000),
            eval_mode: "interval".into(),
            eval_interval: 8,
            disable_viewer: true,
            ..Default::default()
        },
        "3dgs",
        &[
            "quality",
            "num_iterations",
            "max_steps",
            "eval_mode",
            "eval_interval",
            "disable_viewer",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect(),
    )
    .unwrap();
    let load = ColmapLoadConfig::try_from_train_config(&config).unwrap();
    let parsed = spirula_io::load_dataset(Path::new(&dataset), &load, Some(&cancel)).unwrap();
    let prepared = PreparedDataset::prepare(parsed, &cancel).unwrap();
    let capability = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let make_owner = || {
        let mut owner = NativeModelOwnerStep::try_new(
            plan_for(&prepared, config.clone(), capability.clone()),
            config.clone(),
            prepared.clone(),
            BoundedLoaderConfig {
                seed: 42,
                ..Default::default()
            },
            NativeModelOwnerBudgets {
                max_host_bytes: 4 << 30,
                max_gpu_bytes: 4 << 30,
            },
            &cancel,
        )
        .unwrap();
        owner.enable_configured_refinement().unwrap();
        owner.enable_deferred_optimizer_publication();
        owner.q1_chain_override = Some(true);
        owner
    };
    let warm_up = |ctx: &mut GpuContext, batched| {
        let mut owner = make_owner();
        owner.batch_device_steps = batched;
        owner.prefer_device_only_scores = true;
        let mut resident = None;
        for frame in [239, 149] {
            owner.next_appearance_vjp =
                Some((AppearanceVjpPolicy::Save, TestAppearanceFault::Observe));
            let result = owner
                .execute_resident_gpu(&mut resident, ctx, &cancel)
                .unwrap();
            assert_eq!(result.frame_index, frame);
            owner.discard_resident_host_mirror();
            eprintln!(
                "warm-up batched={batched} frame={frame} loss={} splats={}",
                result.loss_value,
                owner.model.layout().count()
            );
        }
        (owner, resident.unwrap())
    };
    let (prior, resident) = warm_up(&mut ctx, false);
    let frozen = resident.test_device_state(&mut ctx);
    let frame = prior.load_issued_frame(233, &cancel).unwrap();
    let divisor = prior.resolution_divisor();
    assert_eq!(divisor, 1);
    let camera = camera_from_frame(prior.loader.dataset(), &frame, divisor).unwrap();
    let layout = prior.model.layout();
    let schedule = prior.peek_next_training_schedule(&cancel).unwrap();
    assert_eq!(schedule.step.logical_step, 2);
    let seed_draws = prior.native_sampler.rng_draws();
    let appearance = prior.appearance().unwrap();
    let camera_data = serde_json::json!({
        "frame": frame.frame_index, "width": camera.width(), "height": camera.height(),
        "intrinsics": camera.intrinsics(), "distortion": camera.distortion().coefficients(),
        "rotation": spirula_core::mat3_row_major(&camera.pose().rotation()),
        "translation": spirula_core::vec3_array(&camera.pose().translation()),
        "count": layout.count(), "capacity": layout.capacity(), "sh_degree": layout.basis().sh_degree(),
        "sb_lobes": layout.basis().sb_lobes(), "active_sh": schedule.step.active_sh,
        "tile_size": prior.budgets.render_options().forward.composite.tile.tile_size,
        "alpha_cutoff": prior.thresholds.alpha_cutoff, "early_out": prior.thresholds.early_out_transmittance,
        "rng_draws": seed_draws, "cursor": prior.sampler.cursor, "epoch": prior.sampler.epoch,
        "noise_enabled": schedule.noise.enabled, "noise_amplitude": schedule.noise.amplitude,
        "prepared_digest": prior.prepared_digest(),
        "target_rgb_sha256": format!("{:x}", Sha256::digest(&frame.rgb)),
        "model_sha256": format!("{:x}", Sha256::digest(&frozen.0)),
        "q1_sha256": format!("{:x}", Sha256::digest(&frozen.1)),
    });
    std::fs::write(
        output.join("truck-frame.json"),
        serde_json::to_vec_pretty(&camera_data).unwrap(),
    )
    .unwrap();
    std::fs::write(output.join("truck-model.bin"), &frozen.0).unwrap();
    std::fs::write(output.join("truck-q1.bin"), &frozen.1).unwrap();
    eprintln!("Truck fixed input {camera_data}");

    let mut results = Vec::new();
    let mut batch_work = None;
    for (mode, batched) in [
        ("serial", false),
        ("serial-repeat", false),
        ("batch", true),
        ("default", true),
        ("replay", true),
    ] {
        let policy = match mode {
            "default" => None,
            "replay" => Some((AppearanceVjpPolicy::Replay, TestAppearanceFault::Observe)),
            _ => Some((AppearanceVjpPolicy::Save, TestAppearanceFault::Observe)),
        };
        let mut owner = make_owner();
        owner.batch_device_steps = batched;
        owner.prefer_device_only_scores = true;
        if mode == "default" {
            owner.q1_chain_override = None;
        }
        owner.model = prior.model.stage_refinement(&cancel).unwrap();
        owner.lifecycle = prior.lifecycle.stage_refinement(&cancel).unwrap();
        (owner.native_sampler, owner.sampler, owner.trace) =
            prior.sampler_snapshot(u64::MAX, &cancel).unwrap().restore();
        owner.quant_storage = Some(
            Level1QuantStorage::from_device_packed(
                prior.quant_storage.as_ref().unwrap().layout(),
                &frozen.1,
                &cancel,
            )
            .unwrap(),
        );
        owner.refinement_score.clone_from(&prior.refinement_score);
        let destination = owner.appearance.as_mut().unwrap();
        destination
            .ppisp_params
            .clone_from(&appearance.ppisp_params);
        destination.ppisp_accum.clone_from(&appearance.ppisp_accum);
        destination.grid.clone_from(&appearance.grid);
        destination.grid_accum.clone_from(&appearance.grid_accum);
        owner.discard_resident_host_mirror();
        let mut slot = Some(resident.test_replay_slot());
        assert_eq!(slot.as_ref().unwrap().test_device_state(&mut ctx), frozen);
        assert_eq!(owner.native_sampler.rng_draws(), seed_draws);

        // Capture the projection/color VJP from the real loss path in a separate
        // diagnostic pass. The subsequent update keeps its normal submit boundary.
        owner.next_appearance_vjp = policy;
        let adjoints = owner
            .differentiate_native_frame(
                Some(&mut ctx),
                &frame,
                (4 << 30)
                    - owner.retained_step_owner_bytes().unwrap()
                    - owner.graph_stage_loader_live_bytes(&frame).unwrap(),
                false,
                slot.as_ref(),
                &cancel,
            )
            .unwrap();
        let projection = adjoints.queued_projection.as_ref().unwrap();
        let identity = owner.lifecycle.optimizer().model_identity();
        let (buffer, bytes) = projection.binding(&ctx, layout.count(), identity).unwrap();
        let projection = ctx.readback_buffer(buffer, 0, bytes).unwrap();
        let colors: Vec<_> = adjoints
            .queued_colors
            .as_ref()
            .unwrap()
            .iter()
            .map(|chunk| {
                ctx.readback_buffer(chunk.output(), 0, chunk.output_bytes())
                    .unwrap()
            })
            .collect();
        let submitted = ctx.submit().unwrap();
        ctx.wait(submitted, None).unwrap();
        let projection = ctx.map_readback(&projection).unwrap();
        let colors: Vec<_> = colors
            .iter()
            .flat_map(|ticket| ctx.map_readback(ticket).unwrap())
            .collect();
        drop(adjoints);
        owner.discard_aux_step_staging();

        owner.next_appearance_vjp = policy;
        ctx.start_stage_timing().unwrap();
        let before = ctx.work_counters();
        let step = owner
            .execute_resident_gpu(&mut slot, &mut ctx, &cancel)
            .unwrap();
        let work = ctx.work_counters().since(before);
        let timing = ctx.finish_stage_timing().unwrap();
        assert_eq!(step.frame_index, 233);
        assert_eq!(step.committed_trace_steps, 3);
        let (rows, packed) = slot.as_ref().unwrap().test_device_state(&mut ctx);
        for (name, data) in [
            ("projection-vjp", &projection),
            ("color-vjp", &colors),
            ("updated", &rows),
            ("q1", &packed),
        ] {
            eprintln!(
                "{mode} {name} bytes={} sha256={:x}",
                data.len(),
                Sha256::digest(data)
            );
            std::fs::write(output.join(format!("{mode}-{name}.bin")), data).unwrap();
        }
        let pairs = timing.work_counts["sort_pairs"];
        if batched {
            assert_eq!(timing.work_counts["q1_device_chain"], 1);
            assert_eq!(
                timing.work_counts[if mode == "replay" {
                    "appearance_grid_replay"
                } else {
                    "appearance_grid_save"
                }],
                1
            );
            let measured = (
                work.upload_bytes,
                work.readback_bytes,
                work.submissions,
                work.waits,
                work.readback_maps,
                timing.work_counts["raster_backward_tile_candidates"],
                timing.work_counts["raster_backward_tile_survivors"],
                timing.work_counts["raster_backward_contributing_layers"],
                timing.work_counts["raster_backward_source_writebacks"],
            );
            eprintln!("{mode} fixed work={measured:?}");
            assert_eq!(*batch_work.get_or_insert(measured), measured);
        }
        eprintln!(
            "{mode}: pairs={pairs} loss={} submissions={} waits={} maps={}",
            step.loss_value, work.submissions, work.waits, work.readback_maps
        );
        results.push((pairs, step.loss_value, owner.native_sampler.rng_draws()));
    }
    for result in &results[1..] {
        assert_eq!(results[0].0, result.0, "fixed input pair count");
        assert!((results[0].1 - result.1).abs() <= 1e-5);
        assert_eq!(results[0].2, result.2);
    }
    // Read the post-Adam publication, not the separate diagnostic VJP pass.
    // Only the geometry plane has 48-word rows. Words 45/46 are integer metadata.
    let mut bounds = vec![([f32::INFINITY; 11], [f32::NEG_INFINITY; 11]); layout.count()];
    let mut metadata = Vec::new();
    for mode in ["serial", "serial-repeat", "batch", "default", "replay"] {
        let bytes = std::fs::read(output.join(format!("{mode}-updated.bin"))).unwrap();
        let geometry = &bytes[..layout.count() * 48 * 4];
        for (index, row) in geometry.as_chunks::<{ 48 * 4 }>().0.iter().enumerate() {
            let counters = &row[45 * 4..47 * 4];
            if mode == "serial" {
                metadata.push(<[u8; 8]>::try_from(counters).unwrap());
            }
            assert_eq!(metadata[index], counters, "{mode} counters row {index}");
            let (min, max) = &mut bounds[index];
            for (j, word) in row[..44].as_chunks::<4>().0.iter().enumerate() {
                let x = f32::from_le_bytes(*word);
                assert!(x.is_finite(), "{mode} row {index} parameter {j}");
                min[j] = min[j].min(x);
                max[j] = max[j].max(x);
                let delta = f64::from(max[j]) - f64::from(min[j]);
                assert!(
                    delta <= 2e-5,
                    "{mode} row {index} parameter {j} delta={delta:e}"
                );
            }
        }
    }
    drop(resident);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let (alternative, alternative_resident) = warm_up(&mut ctx, true);
    assert_eq!(alternative.sampler, prior.sampler);
    assert_eq!(alternative.native_sampler.rng_draws(), seed_draws);
    let alternative_rows = alternative_resident.test_rows(&mut ctx);
    eprintln!(
        "Truck alternate batched warm-up model_sha256={:x}",
        Sha256::digest(&alternative_rows)
    );
    std::fs::write(output.join("truck-alternate-model.bin"), &alternative_rows).unwrap();
}
