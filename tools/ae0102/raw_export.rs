//! Stream from the original borrowed buffers. No reconstructed gradients.
use crate::raw::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use spirula_train::staged_observation::{self, Sample};
use std::{
    cell::RefCell,
    fs::File,
    io::{self, Write},
    path::Path,
    rc::Rc,
};

struct Output(File, Sha256);
impl Output {
    fn append(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.0.write_all(bytes)?;
        self.1.update(bytes);
        Ok(())
    }
}

struct Export {
    files: [Output; FILES.len()],
    n: usize,
    chunks: Vec<[usize; 3]>,
    next: usize,
    phase: Phase,
}
#[derive(PartialEq)]
enum Phase {
    Projection,
    ColorInput,
    ColorOutput,
    Update,
    Rendered,
    Done,
}

impl Export {
    fn open(dir: &Path, ids: &[u64]) -> io::Result<Self> {
        let row = focus(ids.len());
        let mut files = FILES
            .iter()
            .map(|name| {
                File::create_new(dir.join(format!("rust.{name}")))
                    .map(|file| Output(file, Sha256::new()))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let selected = files.last_mut().unwrap();
        selected.append(&(row as u64).to_le_bytes())?;
        selected.append(&ids[row].to_le_bytes())?;
        Ok(Self {
            files: files.try_into().unwrap_or_else(|_| unreachable!()),
            n: ids.len(),
            chunks: vec![],
            next: 0,
            phase: Phase::Projection,
        })
    }

    fn sample(&mut self, s: Sample<'_>) -> io::Result<()> {
        let n = self.n;
        let row = focus(n);
        let invalid = || io::Error::other("wrong staged gradient layout or consumption order");
        let [
            projection_input,
            projection_gradient,
            color_input,
            color_gradient,
            update,
            rendered,
            bitmap,
            selected,
        ] = &mut self.files;
        match s {
            Sample::Projection { input, output } if self.phase == Phase::Projection => {
                if input.len() != 128 * (n + 1)
                    || output.len() != 64 * n
                    || word(input, 2) as usize != n
                {
                    return Err(invalid());
                }
                projection_input.append(input)?;
                projection_gradient.append(output)?;
                selected.append(&input[..128])?;
                selected.append(&input[128 * (row + 1)..128 * (row + 2)])?;
                self.phase = Phase::ColorInput;
            }
            Sample::ColorInput {
                start,
                rows,
                coefficients: k,
                input,
            } if self.phase == Phase::ColorInput => {
                if start != self.next
                    || rows != (n - start).min(CHUNK)
                    || !matches!(k, 0 | 45)
                    || input.len() != rows * (12 + k) * 4
                {
                    return Err(invalid());
                }
                self.chunks.push([start, rows, k]);
                color_input.append(input)?;
                if (start..start + rows).contains(&row) {
                    let stride = (12 + k) * 4;
                    let offset = (row - start) * stride;
                    selected.append(&input[offset..offset + stride])?;
                }
                self.phase = Phase::ColorOutput;
            }
            Sample::ColorOutput { start, output } if self.phase == Phase::ColorOutput => {
                let [first, rows, k] = *self.chunks.last().unwrap();
                if start != first || output.len() != rows * (9 + k) * 4 {
                    return Err(invalid());
                }
                color_gradient.append(output)?;
                self.next += rows;
                self.phase = if self.next == n {
                    Phase::Update
                } else {
                    Phase::ColorInput
                };
            }
            Sample::Update { params, input } if self.phase == Phase::Update => {
                if input.len() != n * UPDATE
                    || word(params, 0) as usize != n
                    || word(params, 2) != 59
                    || word(params, 4) & 65536 == 0
                {
                    return Err(invalid());
                }
                update.append(params)?;
                update.append(input)?;
                selected.append(params)?;
                selected.append(&input[row * UPDATE..(row + 1) * UPDATE])?;
                self.phase = Phase::Rendered;
            }
            Sample::Rendered(words) if self.phase == Phase::Rendered => {
                if words.len() != n * 4 {
                    return Err(invalid());
                }
                rendered.append(words)?;
                let mut bits = vec![0u8; n.div_ceil(8)];
                for i in 0..n {
                    match word(words, i) {
                        2 => (),
                        3 => bits[i / 8] |= 1 << (i % 8),
                        _ => return Err(invalid()),
                    }
                }
                bitmap.append(&bits)?;
                self.phase = Phase::Done;
            }
            _ => return Err(invalid()),
        }
        Ok(())
    }
}

pub fn capture<T, E: From<io::Error>>(
    work: &Path,
    ids: &[u64],
    step: impl FnOnce() -> Result<T, E>,
) -> Result<(T, String), E> {
    let dir = work.join("attempt/rust");
    let n = ids.len();
    let identity = binding(work, n);
    let row = focus(n);
    assert_eq!(identity["point_id"], ids[row]);
    let export = Rc::new(RefCell::new(Export::open(&dir, ids)?));
    let sink = Rc::clone(&export);
    let screen = dir.join("rust.projection");
    let result = staged_observation::observe(
        Box::new(move |s| match s {
            Sample::Screen(data) if data.len() == n * 17 * 4 => {
                File::create_new(&screen)?.write_all(data)
            }
            _ => sink.borrow_mut().sample(s),
        }),
        step,
    )?;
    let export = Rc::into_inner(export).unwrap().into_inner();
    if export.phase != Phase::Done {
        return Err(io::Error::other("missing staged originals").into());
    }
    let mut hashes = json!({});
    for (name, Output(file, hash)) in FILES.into_iter().zip(export.files) {
        file.sync_all()?;
        hashes[name] = Value::String(format!("{:x}", hash.finalize()));
    }
    let mut file = File::create_new(dir.join(format!("rust.{MANIFEST}")))?;
    let bytes = serde_json::to_vec(&manifest(identity, hashes, json!(export.chunks))).unwrap();
    file.write_all(&bytes)?;
    file.sync_all()?;
    Ok((result, spirula_io::sha256_hex(&bytes)))
}

#[test]
fn nonzero_focus_uses_chunk_local_offset_and_global_bitmap_bit() {
    let tmp = spirula_io::TempHarness::new().unwrap();
    let n = 136029;
    let row = focus(n);
    let mut ids = vec![0; n];
    ids[row] = 87597;
    let mut export = Export::open(tmp.path(), &ids).unwrap();
    assert!(Export::open(tmp.path(), &ids).is_err());
    assert!(export.sample(Sample::Rendered(&[])).is_err());
    // Exercise the fourth color chunk alone. Its source row 49779 is local 627.
    export.next = 3 * CHUNK;
    export.phase = Phase::ColorInput;
    let mut input = vec![0; CHUNK * 228];
    input[627 * 228..628 * 228].fill(7);
    let chunk = |start| Sample::ColorInput {
        start,
        rows: CHUNK,
        coefficients: 45,
        input: &input,
    };
    assert!(export.sample(chunk(0)).is_err());
    export.sample(chunk(3 * CHUNK)).unwrap();
    let selected = std::fs::read(tmp.path().join(format!("rust.{FOCUS}"))).unwrap();
    assert_eq!(&selected[..8], &49779u64.to_le_bytes());
    assert_eq!(&selected[8..16], &87597u64.to_le_bytes());
    assert_eq!(&selected[16..], &[7; 228]);
    export.phase = Phase::Rendered;
    let mut flags = 2u32.to_le_bytes().repeat(n);
    flags[4 * row] = 3;
    export.sample(Sample::Rendered(&flags)).unwrap();
    let bits = std::fs::read(tmp.path().join(format!("rust.{ACTIVE}"))).unwrap();
    assert_eq!(bits[6222], 8);
    assert_eq!(bits.iter().map(|b| b.count_ones()).sum::<u32>(), 1);
}
