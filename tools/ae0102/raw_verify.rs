//! Independent re-read at finish, after successful child exit, and on pair replay.
use super::{bytes, object, raw::*};
use serde_json::{Value, json};
use spirula_io::sha256_hex;
use std::path::Path;

fn float(b: &[u8], j: usize) -> f32 {
    let x = f32::from_bits(word(b, j));
    assert!(x.is_finite());
    x
}

fn check_row(
    s0: &[u8],
    model: &[u8],
    proj: &[u8],
    color_in: &[u8],
    color: &[u8],
    update: &[u8],
    rendered: u32,
) {
    // Parameter VJP pads mean to four words. Native Adam has no such padding.
    assert_eq!(&model[..12], &s0[..12]);
    assert_eq!(&model[16..60], &s0[12..56]);
    // The first update hydrates SH from the same Q1 cells as snapshot(0).
    assert_eq!(&update[..WIDTH * 4], s0);
    assert_eq!(word(proj, 15), 0);
    if float(color_in, 0) < 0.0 {
        assert_eq!(float(color_in, 0), -1.0);
        assert!(color_in[4..].iter().all(|&b| b == 0));
        assert!(color.iter().all(|&b| b == 0));
    } else {
        assert_eq!(color_in.len(), 57 * 4);
        assert_eq!(&color_in[24..36], &s0[44..56]);
        assert_eq!(&color_in[36..48], &model[64..76]);
    }
    let grad = &update[WIDTH * 4..2 * WIDTH * 4];
    for j in 0..3 {
        assert_eq!(
            float(grad, j).to_bits(),
            (float(proj, j) + float(color, 6 + j)).to_bits()
        );
    }
    assert_eq!(&grad[12..44], &proj[16..48]);
    assert_eq!(&grad[44..56], &color[12..24]);
    if color.len() == 36 {
        assert!(grad[56..].iter().all(|&b| b == 0));
    } else {
        assert_eq!(&grad[56..], &color[36..]);
    }
    assert_eq!(word(update, 237), 1);
    assert_eq!(rendered, 2 | u32::from(float(grad, 10) != 0.0));
}

pub fn verify(work: &Path, n: usize) -> Value {
    let dir = work.join("attempt/rust");
    let load = |ext: &str| {
        let path = dir.join(format!("rust.{ext}"));
        let limit = match ext {
            MANIFEST => 65536,
            FOCUS => 16 + 256 + 228 + 128 + UPDATE,
            "projection-input" => (n + 1) * 128,
            PROJECTION => n * 64,
            "color-input" => n * 228,
            COLOR => n * 216,
            "update-input" => 128 + n * UPDATE,
            "rendered-words" => n * 4,
            ACTIVE => n.div_ceil(8),
            "S0" => n * ROW,
            _ => unreachable!(),
        };
        let meta = path.symlink_metadata().unwrap();
        assert!(meta.is_file() && meta.len() <= limit as u64);
        bytes(&path)
    };
    let identity = binding(work, n);
    let raw = load(MANIFEST);
    let doc = object(&raw);
    let mut hashes = json!({});
    let [pi, pg, ci, cg, update, flags, bits, selected] = FILES.map(|ext| {
        let b = load(ext);
        hashes[ext] = json!(sha256_hex(&b));
        assert_eq!(hashes[ext], doc["sha256"][ext], "raw hash {ext}");
        b
    });
    assert_eq!(pi.len(), (n + 1) * 128);
    assert_eq!(word(&pi, 2) as usize, n);
    assert_eq!(pg.len(), n * 64);
    assert_eq!(update.len(), 128 + n * UPDATE);
    assert_eq!(word(&update, 0) as usize, n);
    assert!(word(&update, 1) as usize >= n);
    assert_eq!(word(&update, 2), 59);
    assert_eq!(word(&update, 3), 45);
    // Staged variant only, per-splat ages and observation enabled.
    assert_eq!(word(&update, 4) & !0x77, 65536 | 8);
    assert_eq!(word(&update, 5), 1);
    assert_eq!(word(&update, 6), 1);
    assert_eq!(flags.len(), n * 4);
    assert_eq!(bits.len(), n.div_ceil(8));
    if n % 8 != 0 {
        assert_eq!(bits[n / 8] >> (n % 8), 0);
    }
    let s0 = load("S0");
    let chunks = doc["layout"]["chunks_start_rows_k"].as_array().unwrap();
    assert_eq!(chunks.len(), n.div_ceil(CHUNK));
    let (mut a, mut b) = (0, 0);
    let mut expected_chunks = vec![];
    for (chunk, start) in chunks.iter().zip((0..n).step_by(CHUNK)) {
        let rows = CHUNK.min(n - start);
        let k = usize::try_from(chunk[2].as_u64().unwrap()).unwrap();
        assert!(matches!(k, 0 | 45));
        expected_chunks.push([start, rows, k]);
        for i in start..start + rows {
            let input = &ci[a..a + (12 + k) * 4];
            let output = &cg[b..b + (9 + k) * 4];
            a += input.len();
            b += output.len();
            let model = &pi[(i + 1) * 128..(i + 2) * 128];
            let row = &update[128 + i * UPDATE..128 + (i + 1) * UPDATE];
            let initial = &s0[i * ROW..(i + 1) * ROW];
            let rendered = word(&flags, i);
            assert_eq!((bits[i / 8] >> (i % 8)) & 1, (rendered & 1) as u8);
            check_row(
                &initial[8..],
                model,
                &pg[i * 64..(i + 1) * 64],
                input,
                output,
                row,
                rendered,
            );
            if i == focus(n) {
                let expected = [
                    &(i as u64).to_le_bytes()[..],
                    &initial[..8],
                    &pi[..128],
                    model,
                    input,
                    &update[..128],
                    row,
                ]
                .concat();
                assert_eq!(selected, expected, "producer input row or point mismatch");
            }
        }
    }
    assert_eq!((a, b), (ci.len(), cg.len()));
    let expected = manifest(identity, hashes, json!(expected_chunks));
    assert_eq!(
        raw,
        serde_json::to_vec(&expected).unwrap(),
        "wrong batch, layout or source index"
    );
    expected
}
