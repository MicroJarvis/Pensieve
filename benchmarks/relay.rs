//! Actual copies use a copy-capable chart attachment. Production slots stay copy-free.
use super::*;

fn roundtrip(h: &Handles, size: UVec2, src: &Texture) -> TextureView {
    let (buffer, layout) = staging(h, size, BufferUsages::COPY_DST | BufferUsages::MAP_READ);
    let mut encoder = h.device().create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        src.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &buffer,
            layout,
        },
        src.size(),
    );
    let index = h.queue().submit([encoder.finish()]);
    buffer.map_async(MapMode::Read, .., |result| result.unwrap());
    h.wait(Some(index)).unwrap();
    let pitch = layout.bytes_per_row.unwrap() as usize;
    let bytes: Vec<_> = buffer
        .slice(..)
        .get_mapped_range()
        .unwrap()
        .chunks_exact(pitch)
        .flat_map(|row| row[..size.x as usize * 4].iter().copied())
        .collect();
    buffer.unmap();
    eprintln!(
        "cpu relay buffer={buffer:?} pitch={pitch} bytes={}",
        bytes.len()
    );
    let dst = target(
        h,
        size,
        "relay",
        TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
    );
    h.queue().write_texture(
        dst.as_image_copy(),
        &bytes,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * size.x),
            rows_per_image: Some(size.y),
        },
        src.size(),
    );
    h.wait(Some(h.queue().submit([]))).unwrap();
    dst.create_view(&Default::default())
}

#[test]
#[ignore = "run through the local zero-copy capture"]
fn relay_frame() {
    let case = std::env::var("PENSIEVE_CASE").unwrap();
    let (h, ui, gpu) = setup();
    with_scalar(&gpu, |scalar| {
        let input = scalar.chart_input()?;
        let size = uvec2(65, 5);
        h.record(&format!(
            "ready case={case} dispatches={} submit={}",
            DISPATCHES.load(SeqCst),
            SUBMIT.load(SeqCst)
        ));
        eprintln!("produce frame=1");
        let screen = Screen::begin(&h, 1, &case, size, 1, false);
        let src = target(
            &h,
            size,
            "control source",
            TextureUsages::COPY_SRC | TextureUsages::RENDER_ATTACHMENT,
        );
        let view = src.create_view(&Default::default());
        draw(&h, &view, "chart", &[input])?;
        if case == "device" {
            let (other, queue) =
                pollster::block_on(ui.adapter.request_device(&Default::default()))?;
            assert_ne!(h.device(), &other);
            assert_ne!(h.queue(), &queue);
            assert_eq!(
                h.verify_pair(&other, &queue),
                Err(pensieve_gpu::Rejection::Device)
            );
            let foreign = other.create_texture(&TextureDescriptor {
                label: Some("foreign"),
                size: src.size(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: VIEWPORT_FORMAT,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            eprintln!(
                "foreign rejected frame=1 device={other:?} queue={queue:?} target={foreign:?}"
            );
        } else {
            let copy = if case == "cpu" {
                roundtrip(&h, size, &src)
            } else {
                relay(&h, size, &src, &case)
            };
            screen.sample(&h, &ui, Input::Relay(&copy), &chart(size));
            h.record(&format!("verified frame=1 submit={}", SUBMIT.load(SeqCst)));
        }
        Ok(())
    })
    .unwrap();
    finish(&h);
}
