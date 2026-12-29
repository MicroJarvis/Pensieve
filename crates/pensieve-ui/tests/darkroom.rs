//! Headless pass and mesh snapshots. Run with --nocapture --test-threads=1.
use egui::{
    Color32, Context, Event, FontId, Key, RawInput, Rect, Shape, Stroke, TextStyle,
    epaint::Primitive, pos2, vec2,
};
use pensieve_ui::{
    apply_darkroom_theme,
    icons::Icon,
    theme::{self, VramLevel},
};

fn input(dpi: f32) -> RawInput {
    let mut raw = RawInput {
        screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(640., 480.))),
        focused: true,
        ..Default::default()
    };
    raw.viewports
        .get_mut(&raw.viewport_id)
        .unwrap()
        .native_pixels_per_point = Some(dpi);
    raw
}

fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

#[test]
fn surfaces_and_numbers() {
    for dpi in [1., 2.] {
        let ctx = Context::default();
        ctx.set_theme(egui::Theme::Light);
        apply_darkroom_theme(&ctx);
        let paint_samples = |ui: &mut egui::Ui| {
            assert_eq!(ui.ctx().pixels_per_point(), dpi);
            let style = ui.style();
            let v = ui.visuals();
            assert!(v.dark_mode);
            assert_eq!(style.drag_value_text_style, TextStyle::Monospace);
            assert_eq!(
                style.text_styles[&TextStyle::Monospace],
                FontId::monospace(11.5)
            );
            assert_eq!(style.interaction.tooltip_delay, 0.35);
            assert_eq!(style.spacing.window_margin, egui::Margin::same(10));
            assert_eq!(style.spacing.item_spacing, vec2(8., 6.));
            assert_eq!(style.spacing.button_padding, vec2(8., 4.));
            assert_eq!(style.spacing.interact_size.y, 24.);
            assert_eq!(v.widgets.inactive.corner_radius, 4.into());
            assert_eq!(v.noninteractive().corner_radius, 6.into());
            assert_eq!(v.window_corner_radius, 8.into());
            assert_eq!(v.noninteractive().bg_stroke.width, 1.);
            assert_eq!(v.selection.stroke, Stroke::new(2., rgb(0x4c8dff)));
            assert_eq!(
                v.selection.bg_fill,
                Color32::from_rgba_unmultiplied(59, 130, 246, 71)
            );
            println!(
                "STYLE {dpi} spacing={:?} padding={:?} height={} radius={}/{}/{} tooltip={} selection={:?} mono={:?}",
                style.spacing.item_spacing,
                style.spacing.button_padding,
                style.spacing.interact_size.y,
                v.widgets.inactive.corner_radius.nw,
                v.noninteractive().corner_radius.nw,
                v.window_corner_radius.nw,
                style.interaction.tooltip_delay,
                v.selection.bg_fill,
                style.text_styles[&TextStyle::Monospace]
            );
            assert_eq!(
                theme::MODE_FILL,
                Color32::from_rgba_unmultiplied(59, 130, 246, 61)
            );
            assert_eq!(
                theme::MODE_BORDER,
                Color32::from_rgba_unmultiplied(59, 130, 246, 128)
            );
            assert_eq!(theme::MODE_TEXT, rgb(0x93c5fd));
            println!(
                "MODE {dpi} fill={:?} border={:?} text={:?}",
                theme::MODE_FILL,
                theme::MODE_BORDER,
                theme::MODE_TEXT
            );
            let samples = [
                ("canvas", theme::CANVAS, 0x121315),
                ("base", v.faint_bg_color, 0x18191c),
                ("panel", v.panel_fill, 0x1f2125),
                ("popup", v.window_fill, 0x272a30),
                ("menu_hover", v.widgets.hovered.weak_bg_fill, 0x272a30),
                ("input", v.text_edit_bg_color(), 0x151619),
                ("border", v.noninteractive().bg_stroke.color, 0x2e323a),
                ("primary", v.strong_text_color(), 0xe6e8ec),
                ("secondary", v.text_color(), 0x9ca3af),
                ("muted", v.weak_text_color(), 0x636a75),
                ("accent", v.hyperlink_color, 0x3b82f6),
                ("focus", v.widgets.active.bg_stroke.color, 0x4c8dff),
                ("selection_3d", theme::GOLD, 0xf5b731),
                ("guide", theme::GUIDE, 0x38bdf8),
                ("x", theme::AXES[0], 0xe05252),
                ("y", theme::AXES[1], 0x4ade80),
                ("z", theme::AXES[2], 0x5ca4ff),
                ("warning", v.warn_fg_color, 0xf59e0b),
                ("danger", v.error_fg_color, 0xef4444),
                ("success", theme::SUCCESS, 0x22c55e),
            ];
            for (i, (name, color, expected)) in samples.into_iter().enumerate() {
                let r = Rect::from_min_size(pos2(i as f32 * 24., 0.), vec2(20., 20.));
                ui.painter().rect_filled(r, 0, color);
                assert_eq!(color, rgb(expected), "{name}");
                println!("COLOR {dpi} {name} {color:?}");
            }
            ui.painter().rect_filled(
                Rect::from_min_size(pos2(0., 24.), vec2(100., 24.)),
                8,
                theme::FLOATING,
            );
            for (i, text) in ["0000", "1111", "8888", "42.50"].into_iter().enumerate() {
                let cell = Rect::from_min_size(pos2(20., 60. + 24. * i as f32), vec2(100., 24.));
                theme::paint_number(ui.painter(), cell, text, v.strong_text_color());
            }
        };
        let mut output = ctx.run_ui(input(dpi), paint_samples);
        output.textures_delta.clear();
        assert_eq!(output.pixels_per_point, dpi);
        let mut widths = vec![];
        let mut fills = vec![];
        for item in &output.shapes {
            match &item.shape {
                Shape::Rect(r) => fills.push(r.fill),
                Shape::Text(t) => {
                    let width = t.galley.size().x;
                    assert!(width > 0.);
                    assert_eq!(
                        t.galley.job.sections[0].format.font_id,
                        FontId::monospace(11.5)
                    );
                    assert_eq!(t.pos.x + width, 120.);
                    println!(
                        "TEXT {dpi} {} width={width} right={} px={}",
                        t.galley.text(),
                        t.pos.x + width,
                        width * dpi
                    );
                    widths.push(width);
                }
                _ => {}
            }
        }
        assert_eq!(fills.len(), 21);
        assert_eq!(fills[20], Color32::from_rgba_unmultiplied(39, 42, 48, 235));
        println!("FLOATING {dpi} {:?}", fills[20]);
        assert_eq!(widths.len(), 4);
        assert_eq!(widths[0..3], [widths[0]; 3]);
        assert_eq!(theme::format_number(Some(42.5), 2), "42.50");
        assert_eq!(theme::format_number(None, 1), "--");
        assert_eq!(theme::format_number(Some(f64::NAN), 2), "--");
    }
}

#[test]
fn keyboard_focus() {
    for dpi in [1., 2.] {
        let ctx = Context::default();
        apply_darkroom_theme(&ctx);
        // Button reads the previous response before allocating focus.
        for pass in 0..3 {
            let mut raw = input(dpi);
            if pass == 1 {
                raw.events.push(Event::Key {
                    key: Key::Tab,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Default::default(),
                });
            }
            let mut rect = Rect::NOTHING;
            let mut focused = false;
            let mut output = ctx.run_ui(raw, |ui| {
                let button = ui.button("Open");
                focused = button.has_focus();
                assert_eq!(focused, pass > 0);
                assert!(!button.hovered());
                rect = button.rect;
            });
            output.textures_delta.clear();
            assert_eq!(output.pixels_per_point, dpi);
            let frame = output
                .shapes
                .iter()
                .find_map(|item| match &item.shape {
                    Shape::Rect(r) if r.rect == rect => Some(r),
                    _ => None,
                })
                .expect("button frame");
            let stroke = if pass == 2 {
                Stroke::new(2., rgb(0x4c8dff))
            } else {
                Stroke::new(1., rgb(0x2e323a))
            };
            assert_eq!(frame.stroke, stroke);
            assert_eq!(frame.stroke_kind, egui::StrokeKind::Inside);
            assert_eq!(rect.height(), 24.);
            assert!(rect.is_positive());
            println!(
                "FOCUS {dpi} pass={pass} focused={} rect={rect:?} stroke={:?} px={} kind={:?}",
                focused,
                frame.stroke,
                frame.stroke.width * dpi,
                frame.stroke_kind
            );
        }
    }
}

#[test]
fn budget_boundaries() {
    use VramLevel::*;
    for dpi in [1., 2.] {
        let ctx = Context::default();
        apply_darkroom_theme(&ctx);
        for (used, expected, hex) in [
            (0, Healthy, 0x22c55e),
            (749, Healthy, 0x22c55e),
            (750, Warning, 0xf59e0b),
            (751, Warning, 0xf59e0b),
            (899, Warning, 0xf59e0b),
            (900, Warning, 0xf59e0b),
            (901, Danger, 0xef4444),
            (1000, Danger, 0xef4444),
        ] {
            assert_eq!(
                VramLevel::from_fraction(Some(used as f64 / 1000.)),
                expected
            );
            let capsule = Rect::from_min_size(pos2(10., 10.), vec2(116., 24.));
            let mut output = ctx.run_ui(input(dpi), |ui| {
                let level = theme::paint_vram_meter(ui.painter(), capsule, Some(used), 1000);
                assert_eq!(level, expected);
                assert_eq!(level.color(), rgb(hex));
            });
            output.textures_delta.clear();
            assert_eq!(output.pixels_per_point, dpi);
            let mut bar = 0.;
            let mut outline = false;
            for item in output.shapes {
                if let Shape::Rect(r) = item.shape {
                    if r.fill == rgb(hex) {
                        assert_eq!(r.rect.height() * dpi, 2.);
                        assert_eq!(r.rect.bottom(), capsule.bottom());
                        bar = r.rect.width();
                    }
                    if r.stroke.width > 0. {
                        assert_eq!(r.stroke, Stroke::new(1. / dpi, rgb(0xef4444)));
                        assert_eq!(r.rect, capsule);
                        outline = true;
                    }
                }
            }
            assert_eq!(outline, expected == Danger);
            assert!((bar - used as f32 / 10.).abs() < 0.001);
            println!(
                "VRAM {dpi} {used}/1000 {expected:?} {:?} bar={bar} outline={outline}",
                expected.color()
            );
        }
    }
    for (x, expected) in [
        (0.75_f64.next_down(), Healthy),
        (0.75_f64.next_up(), Warning),
        (0.9_f64.next_down(), Warning),
        (0.9_f64.next_up(), Danger),
    ] {
        let level = VramLevel::from_fraction(Some(x));
        assert_eq!(level, expected);
        println!("NEIGHBOR {x:?} {level:?}");
    }
    let budget = u64::MAX / 100 * 100;
    let n = budget / 100;
    for (used, level) in [
        (75 * n - 1, Healthy),
        (75 * n, Warning),
        (90 * n, Warning),
        (90 * n + 1, Danger),
    ] {
        assert_eq!(VramLevel::from_bytes(Some(used), budget), level);
        println!("BYTES {used}/{budget} {level:?}");
    }
}

#[test]
fn invalid_samples_never_show_a_health_color() {
    for bad in [
        None,
        Some(-0.01),
        Some(1.01),
        Some(f64::NAN),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
    ] {
        let level = VramLevel::from_fraction(bad);
        assert_eq!(level, VramLevel::Missing);
        assert_eq!(level.color(), rgb(0x636a75));
        println!("INVALID {bad:?} {level:?} {:?}", level.color());
    }
    for dpi in [1., 2.] {
        let ctx = Context::default();
        apply_darkroom_theme(&ctx);
        for (used, budget) in [(None, 1000), (Some(0), 0), (Some(1001), 1000)] {
            let mut output = ctx.run_ui(input(dpi), |ui| {
                let level = theme::paint_vram_meter(
                    ui.painter(),
                    Rect::from_min_size(pos2(10., 10.), vec2(116., 24.)),
                    used,
                    budget,
                );
                assert_eq!(level, VramLevel::Missing);
            });
            output.textures_delta.clear();
            assert_eq!(output.pixels_per_point, dpi);
            assert_eq!(output.shapes.len(), 1);
            let Shape::Rect(r) = &output.shapes[0].shape else {
                panic!("missing meter")
            };
            assert_eq!(r.fill, rgb(0x636a75));
            assert_eq!(r.stroke.width, 0.);
            assert_eq!(r.rect.height() * dpi, 2.);
            println!(
                "MISSING {dpi} {used:?}/{budget} {:?} rect={:?}",
                r.fill, r.rect
            );
        }
    }
}

#[test]
fn vector_catalog() {
    assert!(!Icon::ALL.is_empty());
    for dpi in [1., 2.] {
        let ctx = Context::default();
        apply_darkroom_theme(&ctx);
        for &icon in Icon::ALL {
            let mut extent = None;
            for (size, color) in [
                (16., rgb(0x9ca3af)),
                (14., rgb(0xf5b731)),
                (24., rgb(0x38bdf8)),
            ] {
                let center = pos2(32., 32.);
                let mut output = ctx.run_ui(input(dpi), |ui| {
                    icon.paint(ui.painter(), center, size, color)
                });
                output.textures_delta.clear();
                assert_eq!(output.pixels_per_point, dpi);
                let paths = output.shapes.len();
                let mut bounds = Rect::NOTHING;
                for item in &output.shapes {
                    let Shape::Path(p) = &item.shape else {
                        panic!("{icon:?}: non-path")
                    };
                    assert_eq!(
                        p.stroke,
                        Stroke::new(if size == 24. { 2.25 } else { 1.5 }, color).into()
                    );
                    assert!(p.points.len() >= 2 && p.points.windows(2).all(|w| w[0] != w[1]));
                    for &point in &p.points {
                        assert!(point.is_finite());
                        bounds.extend_with(point);
                    }
                }
                let square = Rect::from_center_size(center, vec2(size, size));
                assert!(paths > 0 && square.contains_rect(bounds));
                let ratio = bounds.size() / size;
                assert!(ratio.max_elem() >= 0.5);
                assert_eq!(*extent.get_or_insert(ratio), ratio);
                let mut vertices = 0;
                let mut triangles = 0;
                let mut min_area = f32::INFINITY;
                let mut mesh_bounds = Rect::NOTHING;
                for item in ctx.tessellate(output.shapes, dpi) {
                    let Primitive::Mesh(mesh) = item.primitive else {
                        panic!("unexpected callback")
                    };
                    assert!(mesh.is_valid() && !mesh.indices.is_empty());
                    assert!(mesh.vertices.iter().all(|v| v.pos.is_finite()
                        && v.uv.is_finite()
                        && (v.color == color || v.color == Color32::TRANSPARENT)));
                    assert!(mesh.vertices.iter().any(|v| v.color == color));
                    assert!(
                        mesh.vertices
                            .iter()
                            .filter(|v| v.color == color)
                            .all(|v| square.contains(v.pos)),
                        "{icon:?} {dpi} {size}"
                    );
                    mesh_bounds = mesh_bounds.union(mesh.calc_bounds());
                    vertices += mesh.vertices.len();
                    for tri in mesh.triangles() {
                        let [a, b, c] = tri.map(|i| mesh.vertices[i as usize].pos);
                        let u = b - a;
                        let v = c - a;
                        let area = (u.x * v.y - u.y * v.x).abs() * 0.5;
                        assert!(
                            area.is_finite() && area > 0.,
                            "{icon:?} dpi={dpi} size={size} {a:?} {b:?} {c:?}"
                        );
                        min_area = min_area.min(area);
                        triangles += 1;
                    }
                }
                assert!(triangles > 0 && mesh_bounds.is_positive());
                assert!(
                    square.expand(1. / dpi).contains_rect(mesh_bounds),
                    "{icon:?} {dpi} {size} {mesh_bounds:?}"
                );
                println!(
                    "ICON {dpi} {icon:?} {size} {color:?} paths={paths} vertices={vertices} triangles={triangles} min_area={min_area} bounds={bounds:?} mesh={mesh_bounds:?}"
                );
            }
        }
    }
}
