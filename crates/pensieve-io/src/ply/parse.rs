use super::{BATCH_ROWS, DecodeError, PackedGaussians, PlyBatch, PlyDecoder, PlyError, Problem};
use std::io::Write;

const REQUIRED: [&str; 14] = [
    "x", "y", "z", "rot_0", "rot_1", "rot_2", "rot_3", "scale_0", "scale_1", "scale_2", "opacity",
    "f_dc_0", "f_dc_1", "f_dc_2",
];
const HEADER_LIMIT: usize = 65536;

#[derive(Clone, Copy)]
struct Location {
    byte: usize,
    line: Option<usize>,
    vertex: Option<usize>,
}

impl Location {
    fn error(self, field: &str, problem: Problem) -> PlyError {
        PlyError::Input {
            field: field.into(),
            byte: self.byte,
            line: self.line,
            vertex: self.vertex,
            problem,
        }
    }
}

#[derive(Clone, Copy)]
enum Encoding {
    Ascii,
    Binary,
}

struct Header<'a> {
    encoding: Encoding,
    count: usize,
    fields: Vec<&'a str>,
    k: usize,
    start: Location,
}

fn header(bytes: &[u8]) -> Result<Header<'_>, PlyError> {
    let mut encoding = None;
    let mut count = None;
    let mut fields = Vec::new();
    let mut rest = [false; 72];
    let mut byte = 0;
    let prefix = &bytes[..bytes.len().min(HEADER_LIMIT)];
    for line in 1.. {
        let at = Location {
            byte,
            line: Some(line),
            vertex: None,
        };
        let remaining = &prefix[byte..];
        let Some(len) = remaining.iter().position(|&b| b == b'\n') else {
            let reason = if bytes.len() > HEADER_LIMIT {
                Problem::Header
            } else {
                Problem::Truncated
            };
            return Err(at.error("end_header", reason));
        };
        byte += len + 1;
        let text = std::str::from_utf8(&remaining[..len])
            .ok()
            .filter(|s| s.is_ascii())
            .ok_or_else(|| at.error("header", Problem::Header))?;
        let words: Vec<_> = text.split_ascii_whitespace().collect();
        if line == 1 {
            if words != ["ply"] {
                return Err(at.error("ply", Problem::Header));
            }
            continue;
        }
        if line == 2 {
            encoding = Some(match words.as_slice() {
                ["format", "ascii", "1.0"] => Encoding::Ascii,
                ["format", "binary_little_endian", "1.0"] => Encoding::Binary,
                _ => return Err(at.error("format", Problem::UnsupportedEncoding)),
            });
            continue;
        }
        match words.as_slice() {
            ["comment" | "obj_info", ..] => (),
            ["element", "vertex", n] if count.is_none() => {
                count = Some(
                    n.parse::<u32>()
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| at.error("vertex", Problem::InvalidNumber))?
                        as usize,
                );
            }
            ["element", name, ..] => return Err(at.error(name, Problem::Header)),
            ["property", ty, name] if count.is_some() => {
                if !matches!(*ty, "float" | "float32") {
                    return Err(at.error(name, Problem::UnsupportedType));
                }
                if fields.contains(name) {
                    return Err(at.error(name, Problem::Duplicate));
                }
                if let Some(suffix) = name.strip_prefix("f_rest_") {
                    let index = suffix
                        .parse::<usize>()
                        .ok()
                        .filter(|&i| i < rest.len() && suffix == i.to_string())
                        .ok_or_else(|| at.error(name, Problem::UnsupportedProperty))?;
                    rest[index] = true;
                } else if !REQUIRED.contains(name) && !matches!(*name, "nx" | "ny" | "nz") {
                    return Err(at.error(name, Problem::UnsupportedProperty));
                }
                fields.push(*name);
            }
            ["property", "list", .., name] => return Err(at.error(name, Problem::UnsupportedType)),
            ["end_header"] => {
                let count = count.ok_or_else(|| at.error("vertex", Problem::Missing))?;
                for field in REQUIRED {
                    if !fields.contains(&field) {
                        return Err(at.error(field, Problem::Missing));
                    }
                }
                // A gap or partial band must not silently lower the degree.
                let width = rest.iter().rposition(|&set| set).map_or(0, |i| i + 1);
                let k = [1, 4, 9, 16, 25]
                    .into_iter()
                    .find(|k| (k - 1) * 3 >= width)
                    .unwrap();
                if let Some(i) = rest[..(k - 1) * 3].iter().position(|&set| !set) {
                    return Err(at.error(&format!("f_rest_{i}"), Problem::Missing));
                }
                let encoding = encoding.unwrap();
                let start = Location {
                    byte,
                    line: matches!(encoding, Encoding::Ascii).then_some(line + 1),
                    vertex: Some(0),
                };
                return Ok(Header {
                    encoding,
                    count,
                    fields,
                    k,
                    start,
                });
            }
            _ => return Err(at.error(words.first().unwrap_or(&"header"), Problem::Header)),
        }
    }
    unreachable!()
}

fn ascii_row(
    bytes: &[u8],
    at: Location,
    fields: &[&str],
    out: &mut Vec<u8>,
) -> Result<usize, PlyError> {
    let data = &bytes[at.byte..];
    let len = data.iter().position(|&b| b == b'\n').unwrap_or(data.len());
    let row = &data[..len];
    let mut pos = 0;
    for field in fields {
        while pos < len && row[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let start = pos;
        let token = Location {
            byte: at.byte + start,
            ..at
        };
        if start == len {
            return Err(token.error(field, Problem::Truncated));
        }
        while pos < len && !row[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let value = std::str::from_utf8(&row[start..pos])
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .ok_or_else(|| token.error(field, Problem::InvalidNumber))?;
        if !value.is_finite() {
            return Err(token.error(field, Problem::NonFinite));
        }
        out.extend_from_slice(&value.to_le_bytes());
    }
    if let Some(extra) = row[pos..].iter().position(|b| !b.is_ascii_whitespace()) {
        return Err(Location {
            byte: at.byte + pos + extra,
            ..at
        }
        .error("vertex", Problem::TrailingData));
    }
    Ok(at.byte + len + usize::from(len < data.len()))
}

fn binary_row(
    bytes: &[u8],
    at: Location,
    fields: &[&str],
    out: &mut Vec<u8>,
) -> Result<usize, PlyError> {
    let mut byte = at.byte;
    for field in fields {
        let start = Location { byte, ..at };
        let raw = bytes[byte..]
            .first_chunk::<4>()
            .ok_or_else(|| start.error(field, Problem::Truncated))?;
        if !f32::from_le_bytes(*raw).is_finite() {
            return Err(start.error(field, Problem::NonFinite));
        }
        byte += 4;
    }
    out.extend_from_slice(&bytes[at.byte..byte]);
    Ok(byte)
}

pub(super) fn read(bytes: &[u8], decoder: &impl PlyDecoder) -> Result<PackedGaussians, PlyError> {
    let header = header(bytes)?;
    let mut at = header.start;
    let mut batch = Vec::new();
    let mut staged: Option<PackedGaussians> = None;
    for first in (0..header.count).step_by(BATCH_ROWS) {
        let start = at;
        let count = BATCH_ROWS.min(header.count - first);
        // Rebuild a small, unambiguous header. Avoid forwarding comments,
        // unchecked counts or arbitrary metadata into a permissive reader.
        batch.clear();
        writeln!(
            batch,
            "ply\nformat binary_little_endian 1.0\nelement vertex {count}"
        )
        .unwrap();
        for field in &header.fields {
            writeln!(batch, "property float {field}").unwrap();
        }
        writeln!(batch, "end_header").unwrap();
        for row in first..first + count {
            at.byte = match header.encoding {
                Encoding::Ascii => ascii_row(bytes, at, &header.fields, &mut batch)?,
                Encoding::Binary => binary_row(bytes, at, &header.fields, &mut batch)?,
            };
            at.line = at.line.map(|line| line + 1);
            at.vertex = Some(row + 1);
        }
        let failed = |error| start.error("vertex", Problem::Decoder(error));
        let packed = decoder
            .decode(PlyBatch {
                bytes: &batch,
                sh_count: header.k,
            })
            .map_err(failed)?;
        if packed.len() != count || packed.sh_count() != header.k {
            return Err(failed(DecodeError::Shape));
        }
        if let Some(model) = &mut staged {
            model
                .append(&packed)
                .map_err(|e| failed(DecodeError::Layout(e)))?;
        } else {
            staged = Some(packed);
        }
    }
    let tail = &bytes[at.byte..];
    let extra = match header.encoding {
        Encoding::Ascii => tail.iter().position(|byte| !byte.is_ascii_whitespace()),
        Encoding::Binary => (!tail.is_empty()).then_some(0),
    };
    if let Some(n) = extra {
        at.byte += n;
        at.line = at
            .line
            .map(|line| line + tail[..n].iter().filter(|&&b| b == b'\n').count());
        return Err(at.error("end_of_file", Problem::TrailingData));
    }
    Ok(staged.expect("positive vertex count"))
}
