//! Self-contained PLY vertex and Gaussian splat readers (P3-F04/P3-F06).
//!
//! ASCII + `binary_little_endian` only. Fixed-size scalar properties; rejects
//! list properties, big-endian, truncated bodies, unknown types, and over-budget
//! files. Gaussian splats use the exact reference 17-property identity and
//! write binary little-endian float32. Pin: `NerfstudioParser.cpp`
//! `PlyVertexReader` / `read_ply_points`, `SplatPly.cpp`.

use std::borrow::Cow;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use spirula_core::{
    CancelToken, ColorBasis, ErrorCode, GaussianSplat, ReferenceModelTensors, SplatSet, quat_wxyz,
    try_quat_wxyz, try_vec3, vec3_array,
};

use crate::atomic::{PublishOptions, publish_bytes_validated, publish_writer};
use crate::colmap::budget::{
    MAX_COLMAP_FILE_BYTES, MAX_LOAD_MEMORY_BYTES, MAX_POINTS, ParseCancel, ParseMem, ensure_count,
    err, err_path, prepare_vec_push, try_reserve_elems,
};
use crate::colmap::{ColmapPoint3D, ColmapPoints3D};

/// Chunk size for cancel-responsive PLY reads (same order as COLMAP text/binary).
const PLY_READ_CHUNK: usize = 256 * 1024;

const SPLAT_PROPERTIES: [&str; 17] = [
    "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1",
    "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlyType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PlyType {
    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    fn from_name(s: &str) -> Result<Self, spirula_core::DomainError> {
        Ok(match s {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            _ => {
                return Err(err(
                    ErrorCode::MalformedRecord,
                    "ply_type",
                    format!("PLY: unknown property type {s}"),
                ));
            }
        })
    }

    fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    fn read_le(self, p: &[u8]) -> f64 {
        match self {
            Self::I8 => i8::from_le_bytes([p[0]]) as f64,
            Self::U8 => p[0] as f64,
            Self::I16 => i16::from_le_bytes([p[0], p[1]]) as f64,
            Self::U16 => u16::from_le_bytes([p[0], p[1]]) as f64,
            Self::I32 => i32::from_le_bytes(p[..4].try_into().unwrap()) as f64,
            Self::U32 => u32::from_le_bytes(p[..4].try_into().unwrap()) as f64,
            Self::F32 => f32::from_le_bytes(p[..4].try_into().unwrap()) as f64,
            Self::F64 => f64::from_le_bytes(p[..8].try_into().unwrap()),
        }
    }
}

#[derive(Clone, Debug)]
struct PlyProp {
    name: String,
    ty: PlyType,
}

#[derive(Clone, Debug)]
struct PlyElement {
    name: String,
    count: u64,
    props: Vec<PlyProp>,
    has_list: bool,
}

impl PlyElement {
    fn stride(&self) -> usize {
        self.props.iter().map(|p| p.ty.size()).sum()
    }
}

fn open_err(path: &Path, e: std::io::Error) -> spirula_core::DomainError {
    let code = if e.kind() == std::io::ErrorKind::NotFound {
        ErrorCode::NotFound
    } else if e.kind() == std::io::ErrorKind::PermissionDenied {
        ErrorCode::PermissionDenied
    } else {
        ErrorCode::ReadFailed
    };
    err_path(
        code,
        &path.display().to_string(),
        format!("PLY: cannot open: {e}"),
    )
}

fn read_capped(
    path: &Path,
    mem: &mut ParseMem,
    cancel: Option<&CancelToken>,
) -> Result<Vec<u8>, spirula_core::DomainError> {
    read_capped_with_file_cap(path, mem, cancel, MAX_COLMAP_FILE_BYTES)
}

/// Charge a **planned** capacity floor to `mem` before any allocator call.
/// Returns the new charged floor (may still be below actual `Vec::capacity`
/// after reserve — call [`charge_actual_capacity`] to catch round-up).
fn charge_planned_capacity(
    mem: &mut ParseMem,
    charged_cap: u64,
    planned_cap: u64,
) -> Result<u64, spirula_core::DomainError> {
    if planned_cap > charged_cap {
        mem.charge(planned_cap - charged_cap, "ply_file")?;
        Ok(planned_cap)
    } else {
        Ok(charged_cap)
    }
}

/// Charge any allocator round-up above the planned floor already charged.
fn charge_actual_capacity(
    data: &Vec<u8>,
    mem: &mut ParseMem,
    charged_cap: u64,
) -> Result<u64, spirula_core::DomainError> {
    let cap = data.capacity() as u64;
    if cap > charged_cap {
        mem.charge(cap - charged_cap, "ply_file")?;
        Ok(cap)
    } else {
        Ok(charged_cap)
    }
}

/// Bounded PLY file read: `file_cap` enforced with a hardcap+1 sentinel (growth
/// after stat cannot bypass). Bytes are streamed in [`PLY_READ_CHUNK`] slices
/// with cancel polls; planned capacity is charged **before** each reserve.
fn read_capped_with_file_cap(
    path: &Path,
    mem: &mut ParseMem,
    cancel: Option<&CancelToken>,
    file_cap: u64,
) -> Result<Vec<u8>, spirula_core::DomainError> {
    let meta = std::fs::metadata(path).map_err(|e| open_err(path, e))?;
    let len = meta.len();
    // Soft hint only; growth after stat is caught by file_cap+1 below.
    if len > file_cap {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "file_size",
            format!(
                "PLY file {} exceeds file cap {file_cap} bytes",
                path.display()
            ),
        ));
    }

    let mut file = File::open(path).map_err(|e| open_err(path, e))?;
    let mut cp = ParseCancel::new(cancel);
    // Observe cancel before the first capacity reservation.
    cp.poll_now()?;

    let mut data = Vec::new();
    // Exact reserve for the soft size (plus one for the growth sentinel byte).
    let reserve = (len as usize).saturating_add(1);
    let mut charged_cap = 0u64;
    if reserve > 0 {
        charged_cap = charge_planned_capacity(mem, charged_cap, reserve as u64)?;
        data.try_reserve_exact(reserve).map_err(|_| {
            err(
                ErrorCode::ValueOutOfRange,
                "ply_file",
                format!(
                    "PLY file {} reservation of {reserve} bytes failed",
                    path.display()
                ),
            )
        })?;
        charged_cap = charge_actual_capacity(&data, mem, charged_cap)?;
    }

    let mut buf = [0u8; PLY_READ_CHUNK];
    let mut read_total = 0u64;
    // hardcap+1 sentinel: one extra byte proves growth past file_cap.
    let take_limit = file_cap.saturating_add(1);
    loop {
        let remaining = take_limit.saturating_sub(read_total);
        if remaining == 0 {
            break;
        }
        let want = (PLY_READ_CHUNK as u64).min(remaining) as usize;
        let n = file.read(&mut buf[..want]).map_err(|e| {
            err_path(
                ErrorCode::ReadFailed,
                &path.display().to_string(),
                format!("PLY: cannot read: {e}"),
            )
        })?;
        if n == 0 {
            break;
        }
        read_total = read_total.saturating_add(n as u64);
        if read_total > file_cap {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "file_size",
                format!(
                    "PLY file {} exceeds file cap {file_cap} bytes",
                    path.display()
                ),
            ));
        }
        // Charge planned capacity, then reserve, then catch allocator round-up —
        // all before appending.
        let need = data.len().checked_add(n).ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "ply_file",
                "PLY read size overflow",
            )
        })?;
        if data.capacity() < need {
            charged_cap = charge_planned_capacity(mem, charged_cap, need as u64)?;
            data.try_reserve_exact(n).map_err(|_| {
                err(
                    ErrorCode::ValueOutOfRange,
                    "ply_file",
                    format!(
                        "PLY file {} growth reservation of {n} bytes failed",
                        path.display()
                    ),
                )
            })?;
            charged_cap = charge_actual_capacity(&data, mem, charged_cap)?;
        }
        data.extend_from_slice(&buf[..n]);
        cp.tick(n)?;
    }
    if read_total > file_cap || data.len() as u64 > file_cap {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "file_size",
            format!(
                "PLY file {} exceeds file cap {file_cap} bytes",
                path.display()
            ),
        ));
    }
    let _ = charged_cap;
    Ok(data)
}

fn header_line<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
    what: &str,
) -> Result<&'a str, spirula_core::DomainError> {
    let rest = &bytes[*pos..];
    let nl = rest.iter().position(|&b| b == b'\n').ok_or_else(|| {
        err(
            ErrorCode::MalformedRecord,
            "ply_header",
            format!("PLY: truncated header in {what}"),
        )
    })?;
    let mut line = &rest[..nl];
    if let Some(b'\r') = line.last().copied() {
        line = &line[..line.len() - 1];
    }
    *pos += nl + 1;
    std::str::from_utf8(line).map_err(|_| {
        err(
            ErrorCode::MalformedRecord,
            "ply_header",
            format!("PLY: non-UTF8 header in {what}"),
        )
    })
}

struct PlyVertexView<'a> {
    bytes: &'a [u8],
    data_off: usize,
    count: u64,
    binary: bool,
    names: Vec<String>,
    types: Vec<PlyType>,
}

impl<'a> PlyVertexView<'a> {
    fn parse(
        bytes: &'a [u8],
        what: &str,
        mem: &mut ParseMem,
        cancel: Option<&CancelToken>,
    ) -> Result<Self, spirula_core::DomainError> {
        let mut cp = ParseCancel::new(cancel);
        cp.poll_now()?;
        let mut pos = 0usize;
        if header_line(bytes, &mut pos, what)? != "ply" {
            return Err(err(
                ErrorCode::MalformedRecord,
                "ply_magic",
                format!("PLY: missing magic in {what}"),
            ));
        }
        let mut binary = false;
        let mut elements: Vec<PlyElement> = Vec::new();
        loop {
            cp.tick(1)?;
            let line = header_line(bytes, &mut pos, what)?;
            let mut tokens = line.split([' ', '\t']).filter(|token| !token.is_empty());
            let Some(kind) = tokens.next() else {
                continue;
            };
            match kind {
                "comment" | "obj_info" => continue,
                "format" => {
                    let format = tokens.next().ok_or_else(|| {
                        err(
                            ErrorCode::MalformedRecord,
                            "ply_format",
                            "PLY: bad format line",
                        )
                    })?;
                    match format {
                        "ascii" => binary = false,
                        "binary_little_endian" => binary = true,
                        other => {
                            return Err(err(
                                ErrorCode::UnsupportedFormat,
                                "ply_format",
                                format!(
                                    "PLY: unsupported format {other} (big-endian not supported)"
                                ),
                            ));
                        }
                    }
                }
                "element" => {
                    let (Some(name), Some(count)) = (tokens.next(), tokens.next()) else {
                        return Err(err(
                            ErrorCode::MalformedRecord,
                            "ply_element",
                            "PLY: bad element line",
                        ));
                    };
                    let count: u64 = count.parse().map_err(|_| {
                        err(
                            ErrorCode::MalformedRecord,
                            "ply_element",
                            format!("PLY: bad element count {count}"),
                        )
                    })?;
                    mem.charge_str_bytes(name.len(), "ply_element")?;
                    prepare_vec_push(&mut elements, mem, "ply_element")?;
                    elements.push(PlyElement {
                        name: name.to_owned(),
                        count,
                        props: Vec::new(),
                        has_list: false,
                    });
                }
                "property" => {
                    let el = elements.last_mut().ok_or_else(|| {
                        err(
                            ErrorCode::MalformedRecord,
                            "ply_property",
                            "PLY: property before element",
                        )
                    })?;
                    let ty = tokens.next().ok_or_else(|| {
                        err(
                            ErrorCode::MalformedRecord,
                            "ply_property",
                            "PLY: bad property line",
                        )
                    })?;
                    if ty == "list" {
                        el.has_list = true;
                        continue;
                    }
                    let name = tokens.next().ok_or_else(|| {
                        err(
                            ErrorCode::MalformedRecord,
                            "ply_property",
                            "PLY: bad property line",
                        )
                    })?;
                    mem.charge_str_bytes(name.len(), "ply_property")?;
                    prepare_vec_push(&mut el.props, mem, "ply_property")?;
                    el.props.push(PlyProp {
                        name: name.to_owned(),
                        ty: PlyType::from_name(ty)?,
                    });
                }
                "end_header" => break,
                _ => {}
            }
        }

        let mut cursor = pos;
        for el in &elements {
            if el.name != "vertex" {
                if el.has_list {
                    return Err(err(
                        ErrorCode::UnsupportedFormat,
                        "ply_list",
                        format!("PLY: list property before vertex element not supported in {what}"),
                    ));
                }
                if binary {
                    let stride = el.stride() as u64;
                    let need = el.count.checked_mul(stride).ok_or_else(|| {
                        err(
                            ErrorCode::ValueOutOfRange,
                            "ply_skip",
                            "PLY: element size overflow",
                        )
                    })?;
                    let rem = (bytes.len() - cursor) as u64;
                    if rem < need {
                        return Err(err(
                            ErrorCode::MalformedRecord,
                            "ply_body",
                            format!("PLY: truncated {what}"),
                        ));
                    }
                    cursor += need as usize;
                    cp.tick(need.min(usize::MAX as u64) as usize)?;
                } else {
                    for _ in 0..el.count {
                        cp.tick(1)?;
                        let rest = &bytes[cursor..];
                        let nl = rest.iter().position(|&b| b == b'\n').ok_or_else(|| {
                            err(
                                ErrorCode::MalformedRecord,
                                "ply_body",
                                format!("PLY: truncated {what}"),
                            )
                        })?;
                        cursor += nl + 1;
                    }
                }
                continue;
            }
            if el.has_list {
                return Err(err(
                    ErrorCode::UnsupportedFormat,
                    "ply_list",
                    format!("PLY: list property in vertex element of {what}"),
                ));
            }
            if binary {
                let stride = el.stride() as u64;
                let need = el.count.checked_mul(stride).ok_or_else(|| {
                    err(
                        ErrorCode::ValueOutOfRange,
                        "ply_vertex",
                        "PLY: vertex size overflow",
                    )
                })?;
                if ((bytes.len() - cursor) as u64) < need {
                    return Err(err(
                        ErrorCode::MalformedRecord,
                        "ply_body",
                        format!("PLY: truncated {what}"),
                    ));
                }
            }
            // Charge name/type column tables before cloning out of header props.
            for p in &el.props {
                mem.charge_str_bytes(p.name.len(), "ply_vertex_cols")?;
            }
            mem.charge_elems::<String>(el.props.len(), "ply_vertex_cols")?;
            mem.charge_elems::<PlyType>(el.props.len(), "ply_vertex_cols")?;
            return Ok(Self {
                bytes,
                data_off: cursor,
                count: el.count,
                binary,
                names: el.props.iter().map(|p| p.name.clone()).collect(),
                types: el.props.iter().map(|p| p.ty).collect(),
            });
        }
        Err(err(
            ErrorCode::MalformedRecord,
            "ply_vertex",
            format!("PLY: no vertex element in {what}"),
        ))
    }

    fn column(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    fn is_float_col(&self, col: usize) -> bool {
        self.types[col].is_float()
    }
}

fn parse_ascii_f64(p: &mut &[u8], what: &str) -> Result<f64, spirula_core::DomainError> {
    while let Some(&b) = p.first() {
        if b.is_ascii_whitespace() {
            *p = &p[1..];
        } else {
            break;
        }
    }
    if p.is_empty() {
        return Err(err(
            ErrorCode::MalformedRecord,
            "ply_ascii",
            format!("PLY: short ascii row in {what}"),
        ));
    }
    // Token-bounded: find whitespace (or EOF) on bytes first, then UTF-8/parse
    // only that slice — never `from_utf8` the entire remaining body (O(n²)).
    let end = p
        .iter()
        .position(|&b| b.is_ascii_whitespace())
        .unwrap_or(p.len());
    if end == 0 {
        return Err(err(
            ErrorCode::MalformedRecord,
            "ply_ascii",
            format!("PLY: short ascii row in {what}"),
        ));
    }
    let tok = std::str::from_utf8(&p[..end]).map_err(|_| {
        err(
            ErrorCode::MalformedRecord,
            "ply_ascii",
            format!("PLY: non-UTF8 ascii token in {what}"),
        )
    })?;
    let v: f64 = tok.parse().map_err(|_| {
        err(
            ErrorCode::MalformedRecord,
            "ply_ascii",
            format!("PLY: bad ascii number `{tok}` in {what}"),
        )
    })?;
    *p = &p[end..];
    Ok(v)
}

/// Read PLY vertices into [`ColmapPoints3D`].
///
/// Requires scalar `x`/`y`/`z`. RGB (`red`/`green`/`blue`) is optional; missing
/// channels default to `255`. Float RGB is treated as 0..1 and scaled ×255.
pub fn read_ply_points(
    path: &Path,
    cancel: Option<&CancelToken>,
) -> Result<ColmapPoints3D, spirula_core::DomainError> {
    read_ply_points_budgeted(path, cancel, MAX_LOAD_MEMORY_BYTES)
}

/// Same as [`read_ply_points`] with an explicit cumulative memory budget.
pub fn read_ply_points_budgeted(
    path: &Path,
    cancel: Option<&CancelToken>,
    memory_budget_bytes: u64,
) -> Result<ColmapPoints3D, spirula_core::DomainError> {
    let mut mem = ParseMem::with_cap(memory_budget_bytes);
    read_ply_points_mem(path, cancel, &mut mem)
}

/// Read PLY vertices charging a shared [`ParseMem`] (parent load keeps the bytes).
pub(crate) fn read_ply_points_mem(
    path: &Path,
    cancel: Option<&CancelToken>,
    mem: &mut ParseMem,
) -> Result<ColmapPoints3D, spirula_core::DomainError> {
    read_ply_points_with_rgb_policy(path, cancel, mem, false)
}

pub(crate) fn read_colmap_seed_ply_mem(
    path: &Path,
    cancel: Option<&CancelToken>,
    mem: &mut ParseMem,
) -> Result<ColmapPoints3D, spirula_core::DomainError> {
    read_ply_points_with_rgb_policy(path, cancel, mem, true)
}

fn read_ply_points_with_rgb_policy(
    path: &Path,
    cancel: Option<&CancelToken>,
    mem: &mut ParseMem,
    require_rgb: bool,
) -> Result<ColmapPoints3D, spirula_core::DomainError> {
    let mut cp = ParseCancel::new(cancel);
    cp.poll_now()?;
    let bytes = read_capped(path, mem, cancel)?;
    cp.poll_now()?;
    let what = path.display().to_string();
    let view = PlyVertexView::parse(&bytes, &what, mem, cancel)?;
    ensure_count(view.count, MAX_POINTS, "ply_points")?;
    cp.tick(1)?;

    let ix = view.column("x").ok_or_else(|| {
        err(
            ErrorCode::MalformedRecord,
            "ply_xyz",
            format!("PLY: vertex element missing x/y/z in {what}"),
        )
    })?;
    let iy = view.column("y").ok_or_else(|| {
        err(
            ErrorCode::MalformedRecord,
            "ply_xyz",
            format!("PLY: vertex element missing x/y/z in {what}"),
        )
    })?;
    let iz = view.column("z").ok_or_else(|| {
        err(
            ErrorCode::MalformedRecord,
            "ply_xyz",
            format!("PLY: vertex element missing x/y/z in {what}"),
        )
    })?;
    let ir = view.column("red");
    let ig = view.column("green");
    let ib = view.column("blue");
    if require_rgb && (ir.is_none() || ig.is_none() || ib.is_none()) {
        return Err(err(
            ErrorCode::MalformedRecord,
            "ply_rgb",
            format!("PLY: vertex element missing red/green/blue in {what}"),
        ));
    }

    let rgb_scale = [
        ir.map(|c| if view.is_float_col(c) { 255.0 } else { 1.0 })
            .unwrap_or(1.0),
        ig.map(|c| if view.is_float_col(c) { 255.0 } else { 1.0 })
            .unwrap_or(1.0),
        ib.map(|c| if view.is_float_col(c) { 255.0 } else { 1.0 })
            .unwrap_or(1.0),
    ];

    let n = view.count as usize;
    let mut points = Vec::new();
    try_reserve_elems(&mut points, n, mem, "ply_points")?;

    let nprops = view.types.len();
    let mut offsets = Vec::new();
    try_reserve_elems(&mut offsets, nprops, mem, "ply_offsets")?;
    let mut stride = 0usize;
    for ty in &view.types {
        offsets.push(stride);
        stride += ty.size();
    }

    // One ASCII row scratch buffer for the whole vertex loop (not per-row alloc).
    let mut ascii_vals = Vec::new();
    if !view.binary {
        try_reserve_elems(&mut ascii_vals, nprops, mem, "ply_ascii_vals")?;
        ascii_vals.resize(nprops, 0.0f64);
    }

    if view.binary {
        let body = &view.bytes[view.data_off..];
        for i in 0..n {
            cp.tick(1)?;
            let row = &body[i * stride..];
            let x = view.types[ix].read_le(&row[offsets[ix]..]);
            let y = view.types[iy].read_le(&row[offsets[iy]..]);
            let z = view.types[iz].read_le(&row[offsets[iz]..]);
            if ![x, y, z].iter().all(|v| v.is_finite()) {
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "xyz",
                    format!("PLY: non-finite xyz at vertex {i} in {what}"),
                ));
            }
            let mut rgb = [255u8; 3];
            if let (Some(r), Some(g), Some(b)) = (ir, ig, ib) {
                let rv = view.types[r].read_le(&row[offsets[r]..]) * rgb_scale[0];
                let gv = view.types[g].read_le(&row[offsets[g]..]) * rgb_scale[1];
                let bv = view.types[b].read_le(&row[offsets[b]..]) * rgb_scale[2];
                rgb = [
                    rv.clamp(0.0, 255.0) as u8,
                    gv.clamp(0.0, 255.0) as u8,
                    bv.clamp(0.0, 255.0) as u8,
                ];
            }
            points.push(ColmapPoint3D {
                point3d_id: i as u64,
                xyz: [x, y, z],
                rgb,
                error: 0.0,
                track: Vec::new(),
            });
        }
    } else {
        let mut p = &view.bytes[view.data_off..];
        for i in 0..n {
            cp.tick(1)?;
            for slot in ascii_vals.iter_mut() {
                *slot = parse_ascii_f64(&mut p, &what)?;
            }
            let vals = &ascii_vals;
            let x = vals[ix];
            let y = vals[iy];
            let z = vals[iz];
            if ![x, y, z].iter().all(|v| v.is_finite()) {
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "xyz",
                    format!("PLY: non-finite xyz at vertex {i} in {what}"),
                ));
            }
            let mut rgb = [255u8; 3];
            if let (Some(r), Some(g), Some(b)) = (ir, ig, ib) {
                let rv = vals[r] * rgb_scale[0];
                let gv = vals[g] * rgb_scale[1];
                let bv = vals[b] * rgb_scale[2];
                rgb = [
                    rv.clamp(0.0, 255.0) as u8,
                    gv.clamp(0.0, 255.0) as u8,
                    bv.clamp(0.0, 255.0) as u8,
                ];
            }
            points.push(ColmapPoint3D {
                point3d_id: i as u64,
                xyz: [x, y, z],
                rgb,
                error: 0.0,
                track: Vec::new(),
            });
        }
    }

    Ok(ColmapPoints3D { points })
}

fn splat_error(field: &str, message: impl Into<String>) -> spirula_core::DomainError {
    err(ErrorCode::MalformedRecord, field, message)
}

fn parse_splat_bytes(
    bytes: &[u8],
    what: &str,
    mem: &mut ParseMem,
    cancel: Option<&CancelToken>,
) -> Result<SplatSet, spirula_core::DomainError> {
    let mut cp = ParseCancel::new(cancel);
    cp.poll_now()?;
    let view = PlyVertexView::parse(bytes, what, mem, cancel)?;
    ensure_count(view.count, MAX_POINTS, "ply_splats")?;
    if view.names.len() != SPLAT_PROPERTIES.len()
        || view
            .names
            .iter()
            .zip(SPLAT_PROPERTIES)
            .any(|(actual, expected)| actual != expected)
    {
        return Err(splat_error(
            "splat_properties",
            format!(
                "PLY: vertex properties must be exactly {:?} in {what}",
                SPLAT_PROPERTIES
            ),
        ));
    }
    if view.types.iter().any(|ty| !ty.is_float()) {
        return Err(splat_error(
            "splat_properties",
            format!("PLY: splat properties must be scalar floating point values in {what}"),
        ));
    }

    let n = view.count as usize;
    let mut splats = Vec::new();
    try_reserve_elems(&mut splats, n, mem, "ply_splats")?;
    let mut offsets = Vec::new();
    try_reserve_elems(&mut offsets, view.types.len(), mem, "ply_splat_offsets")?;
    let mut stride = 0usize;
    for ty in &view.types {
        offsets.push(stride);
        stride = stride.checked_add(ty.size()).ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "ply_splat_stride",
                "PLY: splat stride overflow",
            )
        })?;
    }

    let mut rows = Vec::new();
    if view.binary {
        let body = &view.bytes[view.data_off..];
        let expected = n.checked_mul(stride).ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "ply_splat_body",
                "PLY: splat body size overflow",
            )
        })?;
        if body.len() != expected {
            return Err(splat_error(
                "ply_splat_body",
                format!("PLY: trailing or truncated splat body in {what}"),
            ));
        }
        for i in 0..n {
            cp.tick(1)?;
            let row = &body[i * stride..];
            rows.push(std::array::from_fn(|j| {
                view.types[j].read_le(&row[offsets[j]..])
            }));
        }
    } else {
        let mut p = &view.bytes[view.data_off..];
        for _ in 0..n {
            cp.tick(1)?;
            let mut row = [0.0; 17];
            for value in &mut row {
                *value = parse_ascii_f64(&mut p, what)?;
            }
            rows.push(row);
        }
        if p.iter().any(|byte| !byte.is_ascii_whitespace()) {
            return Err(splat_error(
                "ply_ascii",
                format!("PLY: extra ascii tokens after splat rows in {what}"),
            ));
        }
    }

    for (i, row) in rows.into_iter().enumerate() {
        if row.iter().any(|value| !value.is_finite()) {
            return Err(spirula_core::DomainError::try_new(
                ErrorCode::ValueOutOfRange,
                format!("PLY: non-finite splat value at vertex {i} in {what}"),
            )
            .expect("message"));
        }
        let splat = GaussianSplat::try_new(
            try_vec3(row[0], row[1], row[2])?,
            try_quat_wxyz(row[13], row[14], row[15], row[16])?,
            try_vec3(row[10], row[11], row[12])?,
            row[9],
            try_vec3(row[6], row[7], row[8])?,
        )?;
        splats.push(splat);
    }
    SplatSet::try_from_splats(splats)
}

/// Read a Gaussian splat PLY in the reference property order.
pub fn read_ply_splats(
    path: &Path,
    cancel: Option<&CancelToken>,
) -> Result<SplatSet, spirula_core::DomainError> {
    read_ply_splats_budgeted(path, cancel, MAX_LOAD_MEMORY_BYTES)
}

/// Read a Gaussian splat PLY with a cumulative memory budget.
pub fn read_ply_splats_budgeted(
    path: &Path,
    cancel: Option<&CancelToken>,
    memory_budget_bytes: u64,
) -> Result<SplatSet, spirula_core::DomainError> {
    read_ply_splats_budgeted_with_file_cap(path, cancel, memory_budget_bytes, MAX_COLMAP_FILE_BYTES)
}

/// Like [`read_ply_splats_budgeted`], with an explicit on-disk file cap
/// separate from the host parse memory budget (growth after stat included).
///
/// Caller `file_cap_bytes` cannot raise the read above [`MAX_COLMAP_FILE_BYTES`].
pub fn read_ply_splats_budgeted_with_file_cap(
    path: &Path,
    cancel: Option<&CancelToken>,
    memory_budget_bytes: u64,
    file_cap_bytes: u64,
) -> Result<SplatSet, spirula_core::DomainError> {
    let file_cap = file_cap_bytes.min(MAX_COLMAP_FILE_BYTES);
    let mut mem = ParseMem::with_cap(memory_budget_bytes);
    let bytes = read_capped_with_file_cap(path, &mut mem, cancel, file_cap)?;
    parse_splat_bytes(&bytes, &path.display().to_string(), &mut mem, cancel)
}

/// Raw model tensors from a native binary float32 splat PLY.
#[derive(Debug)]
pub struct NativeSplatPly {
    pub basis: ColorBasis,
    pub means: Vec<[f32; 3]>,
    pub quats_wxyz: Vec<[f32; 4]>,
    pub scales_log: Vec<[f32; 3]>,
    pub opacities_logit: Vec<f32>,
    pub features_dc: Vec<[f32; 3]>,
    /// Row-major, with coefficient-major RGB inside each row.
    pub features_sh: Vec<f32>,
}

/// Read the binary float32 SH0–SH4 layout emitted by [`write_native_splat_ply`].
/// Only model tensors are returned. Vertex normals have no native tensor.
pub fn read_native_splat_ply(
    path: &Path,
    cancel: Option<&CancelToken>,
) -> Result<NativeSplatPly, spirula_core::DomainError> {
    read_native_splat_ply_budgeted(path, cancel, MAX_LOAD_MEMORY_BYTES)
}

/// Read a native PLY with a cumulative budget for input and decoded storage.
pub fn read_native_splat_ply_budgeted(
    path: &Path,
    cancel: Option<&CancelToken>,
    memory_budget_bytes: u64,
) -> Result<NativeSplatPly, spirula_core::DomainError> {
    let mut mem = ParseMem::with_cap(memory_budget_bytes);
    let bytes = read_capped(path, &mut mem, cancel)?;
    decode_native_splat_ply(&bytes, path, MAX_POINTS, &mut mem, cancel)
}

fn reserve_init_ply_path(
    root: &Path,
    extra_bytes: usize,
    mem: &mut ParseMem,
) -> Result<PathBuf, spirula_core::DomainError> {
    let capacity = root
        .as_os_str()
        .len()
        .checked_add(extra_bytes)
        .ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "init_ply",
                "PLY path capacity overflow",
            )
        })?;
    mem.charge_str_bytes(capacity, "init_ply")?;
    let mut path = PathBuf::new();
    path.try_reserve_exact(capacity).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "init_ply",
            "PLY path reservation failed",
        )
    })?;
    if path.capacity() != capacity {
        return Err(err(
            ErrorCode::AllocationFailed,
            "init_ply",
            "PLY path capacity differs from the admitted size",
        ));
    }
    path.push(root);
    Ok(path)
}

fn checkpoint_name_cmp(left: &OsStr, right: &OsStr) -> std::cmp::Ordering {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        left.encode_wide().cmp(right.encode_wide())
    }
    #[cfg(not(windows))]
    left.cmp(right)
}

/// `SplatPly.cpp::find_splat_ply` sorts native paths and visits them in reverse.
/// A one-pass maximum over usable entries needs only the current and best name.
fn find_init_ply_in_run(
    root: &Path,
    mem: &mut ParseMem,
    cancel: &CancelToken,
) -> Result<PathBuf, spirula_core::DomainError> {
    const MAX_ENTRY_NAME_BYTES: usize = 4096;
    let scratch_bytes = (3 * MAX_ENTRY_NAME_BYTES) as u64 + root.as_os_str().len() as u64;
    mem.charge(scratch_bytes, "init_ply_discovery")?;
    let mut candidate =
        reserve_init_ply_path(root, 1 + MAX_ENTRY_NAME_BYTES + "/splat.ply".len(), mem)?;
    {
        let mut best = None;
        cancel.check()?;
        let entries = std::fs::read_dir(root).map_err(|error| open_err(root, error))?;
        for entry in entries {
            cancel.check()?;
            let name = entry.map_err(|error| open_err(root, error))?.file_name();
            if name.capacity() > MAX_ENTRY_NAME_BYTES {
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "init_ply_discovery",
                    "checkpoint directory name exceeds the discovery bound",
                ));
            }
            let bytes = name.as_encoded_bytes();
            if !bytes.starts_with(b"step-") && !bytes.windows(5).any(|part| part == b".ckpt") {
                continue;
            }
            if best.as_ref().is_some_and(|current: &std::ffi::OsString| {
                !checkpoint_name_cmp(&name, current).is_gt()
            }) {
                continue;
            }
            candidate.clear();
            candidate.push(root);
            candidate.push(&name);
            candidate.push("splat.ply");
            if std::fs::metadata(&candidate).is_ok_and(|metadata| metadata.is_file()) {
                best = Some(name);
            }
        }
        cancel.check()?;
        let name = best.ok_or_else(|| {
            err_path(
                ErrorCode::NotFound,
                &root.display().to_string(),
                "no splat.ply found under the run directory",
            )
        })?;
        candidate.clear();
        candidate.push(root);
        candidate.push(name);
        candidate.push("splat.ply");
    }
    mem.release(scratch_bytes);
    Ok(candidate)
}

/// Snapshot the PLY selected by `SplatPly.cpp::find_splat_ply` and hash the
/// exact bytes used for decoding.
pub(crate) fn read_init_ply_snapshot(
    path: &Path,
    max_rows: usize,
    memory_budget_bytes: u64,
    cancel: &CancelToken,
) -> Result<(NativeSplatPly, [u8; 32]), spirula_core::DomainError> {
    cancel.check()?;
    let mut mem = ParseMem::with_cap(memory_budget_bytes);
    let metadata = std::fs::metadata(path).map_err(|error| open_err(path, error))?;
    let resolved = if metadata.is_file() && path.extension().is_some_and(|ext| ext == "ply") {
        Cow::Borrowed(path)
    } else if metadata.is_dir() {
        let mut direct = reserve_init_ply_path(path, "/splat.ply".len(), &mut mem)?;
        direct.push("splat.ply");
        if std::fs::metadata(&direct).is_ok_and(|metadata| metadata.is_file()) {
            Cow::Owned(direct)
        } else {
            let capacity = direct.capacity() as u64;
            drop(direct);
            mem.release(capacity);
            Cow::Owned(find_init_ply_in_run(path, &mut mem, cancel)?)
        }
    } else {
        return Err(err(
            ErrorCode::UnsupportedFormat,
            "init_ply",
            "expected a .ply file or a directory containing splat.ply",
        ));
    };
    let mut file = File::open(resolved.as_ref()).map_err(|error| open_err(&resolved, error))?;
    let metadata = file
        .metadata()
        .map_err(|error| open_err(&resolved, error))?;
    if !metadata.is_file() {
        return Err(err(
            ErrorCode::UnsupportedFormat,
            "init_ply",
            "init PLY must be a regular file",
        ));
    }
    let len = metadata.len();
    if len > MAX_COLMAP_FILE_BYTES {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "file_size",
            "init PLY exceeds the file size cap",
        ));
    }
    let len = len as usize;
    mem.charge_elems::<u8>(len, "ply_file")?;
    cancel.check()?;
    let mut bytes = reserve_native_ply_values(len)?;
    bytes.resize(len, 0);
    let mut hash = Sha256::new();
    for chunk in bytes.chunks_mut(PLY_READ_CHUNK) {
        cancel.check()?;
        file.read_exact(chunk).map_err(|error| {
            if error.kind() == std::io::ErrorKind::UnexpectedEof {
                err(
                    ErrorCode::IntegrityMismatch,
                    "init_ply",
                    "PLY shortened during read",
                )
            } else {
                open_err(&resolved, error)
            }
        })?;
        hash.update(chunk);
    }
    cancel.check()?;
    if file
        .read(&mut [0])
        .map_err(|error| open_err(&resolved, error))?
        != 0
    {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "init_ply",
            "PLY grew during read",
        ));
    }
    let model =
        decode_native_splat_ply(&bytes, &resolved, max_rows as u64, &mut mem, Some(cancel))?;
    Ok((model, hash.finalize().into()))
}

fn decode_native_splat_ply(
    bytes: &[u8],
    path: &Path,
    max_rows: u64,
    mem: &mut ParseMem,
    cancel: Option<&CancelToken>,
) -> Result<NativeSplatPly, spirula_core::DomainError> {
    let path_label = path.to_str().unwrap_or("native splat PLY");
    let view = PlyVertexView::parse(bytes, path_label, mem, cancel)?;
    ensure_count(view.count, MAX_POINTS, "ply_splats")?;
    ensure_count(view.count, max_rows, "init_ply_rows")?;
    if !view.binary || view.types.iter().any(|ty| !matches!(ty, PlyType::F32)) {
        return Err(err(
            ErrorCode::UnsupportedFormat,
            "ply_format",
            "native splat PLY requires binary little-endian float32 properties",
        ));
    }
    let rest_count = view.names.len().saturating_sub(SPLAT_PROPERTIES.len());
    let basis = (0..=4)
        .map(|degree| ColorBasis::try_new(degree, 0).expect("supported SH degree"))
        .find(|basis| basis.row_floats() == rest_count)
        .filter(|_| {
            view.names.len() >= SPLAT_PROPERTIES.len()
                && view.names[..9].iter().eq(SPLAT_PROPERTIES[..9].iter())
                && view.names[9 + rest_count..]
                    .iter()
                    .eq(SPLAT_PROPERTIES[9..].iter())
                && view.names[9..9 + rest_count]
                    .iter()
                    .enumerate()
                    .all(|(index, property)| {
                        property.strip_prefix("f_rest_").is_some_and(|suffix| {
                            suffix.bytes().all(|byte| byte.is_ascii_digit())
                                && (suffix.len() == 1 || !suffix.starts_with('0'))
                                && suffix.parse::<usize>().ok() == Some(index)
                        })
                    })
        })
        .ok_or_else(|| {
            splat_error(
                "splat_properties",
                "native splat PLY requires the reference SH property order",
            )
        })?;
    let stride = (SPLAT_PROPERTIES.len() + rest_count) * size_of::<f32>();
    let body = &bytes[view.data_off..];
    let count = view.count as usize;
    if count == 0 || count.checked_mul(stride) != Some(body.len()) {
        return Err(splat_error(
            "ply_splat_body",
            "native splat PLY requires a nonempty and exact vertex payload",
        ));
    }

    mem.charge_elems::<f32>(count * (14 + rest_count), "native_ply_model")?;
    let mut cp = ParseCancel::new(cancel);
    cp.poll_now()?;
    let mut model = NativeSplatPly {
        basis,
        means: reserve_native_ply_values(count)?,
        quats_wxyz: reserve_native_ply_values(count)?,
        scales_log: reserve_native_ply_values(count)?,
        opacities_logit: reserve_native_ply_values(count)?,
        features_dc: reserve_native_ply_values(count)?,
        features_sh: reserve_native_ply_values(count * rest_count)?,
    };
    let coeffs = basis.sh_cells();
    let mut values = [0.0; SPLAT_PROPERTIES.len() + 3 * 24];
    for row in body.chunks_exact(stride) {
        cp.tick(1)?;
        for (value, chunk) in values.iter_mut().zip(row.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*chunk);
            if !value.is_finite() {
                return Err(err(
                    ErrorCode::ValueOutOfRange,
                    "ply_splat",
                    "native splat PLY requires finite float32 values",
                ));
            }
        }
        let opacity = 9 + rest_count;
        model.means.push(values[..3].try_into().expect("mean"));
        model.features_dc.push(values[6..9].try_into().expect("DC"));
        for coeff in 0..coeffs {
            for channel in 0..3 {
                model.features_sh.push(values[9 + channel * coeffs + coeff]);
            }
        }
        model.opacities_logit.push(values[opacity]);
        model
            .scales_log
            .push(values[opacity + 1..opacity + 4].try_into().expect("scale"));
        model.quats_wxyz.push(
            values[opacity + 4..opacity + 8]
                .try_into()
                .expect("quaternion"),
        );
    }
    cp.poll_now()?;
    Ok(model)
}

fn reserve_native_ply_values<T>(count: usize) -> Result<Vec<T>, spirula_core::DomainError> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| {
        err(
            ErrorCode::ValueOutOfRange,
            "native_ply_model",
            "native PLY tensor allocation failed",
        )
    })?;
    if values.capacity() != count {
        return Err(err(
            ErrorCode::AllocationFailed,
            "native_ply_model",
            "native PLY capacity differs from the admitted size",
        ));
    }
    Ok(values)
}

fn write_f32(out: &mut Vec<u8>, value: f64) {
    out.extend_from_slice(&(value as f32).to_le_bytes());
}

fn splat_bytes(
    set: &SplatSet,
    cancel: Option<&CancelToken>,
    max_bytes: u64,
) -> Result<Vec<u8>, spirula_core::DomainError> {
    let mut cp = ParseCancel::new(cancel);
    cp.poll_now()?;
    let mut out = Vec::new();
    out.extend_from_slice(
        b"ply\nformat binary_little_endian 1.0\ncomment spirula Gaussian splat PLY\nelement vertex ",
    );
    out.extend_from_slice(set.len().to_string().as_bytes());
    out.extend_from_slice(b"\n");
    for property in SPLAT_PROPERTIES {
        out.extend_from_slice(b"property float ");
        out.extend_from_slice(property.as_bytes());
        out.push(b'\n');
    }
    out.extend_from_slice(b"end_header\n");
    let body_bytes = set
        .len()
        .checked_mul(SPLAT_PROPERTIES.len() * 4)
        .ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "ply_splat_size",
                "splat output size overflow",
            )
        })?;
    let total_bytes = out.len().checked_add(body_bytes).ok_or_else(|| {
        err(
            ErrorCode::ValueOutOfRange,
            "ply_splat_size",
            "splat output size overflow",
        )
    })?;
    if total_bytes as u64 > max_bytes {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "ply_splat_size",
            format!("splat output requires {total_bytes} bytes, budget is {max_bytes}"),
        ));
    }
    out.try_reserve(body_bytes).map_err(|_| {
        err(
            ErrorCode::ValueOutOfRange,
            "ply_splat_size",
            "splat output reservation failed",
        )
    })?;
    for splat in set.splats() {
        cp.tick(1)?;
        let mean = vec3_array(&splat.mean());
        let mut raw = Vec::with_capacity(17);
        raw.extend_from_slice(&mean);
        raw.extend_from_slice(&[0.0; 3]);
        raw.extend_from_slice(&vec3_array(&splat.dc()));
        raw.push(splat.opacity_logit());
        raw.extend_from_slice(&vec3_array(&splat.scale_log()));
        raw.extend_from_slice(&quat_wxyz(&splat.rotation()));
        if raw.iter().any(|value| !(*value as f32).is_finite()) {
            return Err(spirula_core::DomainError::try_new(
                ErrorCode::ValueOutOfRange,
                "splat value cannot be represented as finite float32",
            )
            .expect("message"));
        }
        for value in mean {
            write_f32(&mut out, value);
        }
        for _ in 0..3 {
            write_f32(&mut out, 0.0);
        }
        for value in vec3_array(&splat.dc()) {
            write_f32(&mut out, value);
        }
        write_f32(&mut out, splat.opacity_logit());
        for value in vec3_array(&splat.scale_log()) {
            write_f32(&mut out, value);
        }
        for value in quat_wxyz(&splat.rotation()) {
            write_f32(&mut out, value);
        }
    }
    Ok(out)
}

/// Atomically write a reference-compatible binary little-endian splat PLY.
pub fn write_ply_splats(
    path: &Path,
    set: &SplatSet,
    cancel: Option<&CancelToken>,
) -> Result<(), spirula_core::DomainError> {
    write_ply_splats_budgeted(path, set, cancel, MAX_COLMAP_FILE_BYTES)
}

/// Atomically write a splat PLY with an explicit output byte budget.
pub fn write_ply_splats_budgeted(
    path: &Path,
    set: &SplatSet,
    cancel: Option<&CancelToken>,
    max_bytes: u64,
) -> Result<(), spirula_core::DomainError> {
    let bytes = splat_bytes(set, cancel, max_bytes)?;
    let mut options = PublishOptions::default();
    if let Some(token) = cancel {
        options = options.with_cancel(token);
    }
    publish_bytes_validated(path, &bytes, options, |payload| {
        let mut mem = ParseMem::with_cap(MAX_LOAD_MEMORY_BYTES);
        parse_splat_bytes(payload, "published splat PLY", &mut mem, None).map(|_| ())
    })?;
    Ok(())
}

fn native_splat_ply_header(
    count: usize,
    basis: ColorBasis,
) -> Result<(String, u64), spirula_core::DomainError> {
    use std::fmt::Write as _;

    let stride = basis.row_floats();
    if basis.sb_lobes() != 0 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "ply_color_basis",
            "native PLY export supports SH without spherical beta lobes",
        ));
    }
    if count == 0 {
        return Err(err(
            ErrorCode::InvalidArgument,
            "ply_splat_size",
            "native PLY export requires at least one active row",
        ));
    }
    let mut header = format!("ply\nformat binary_little_endian 1.0\nelement vertex {count}\n");
    for property in &SPLAT_PROPERTIES[..9] {
        writeln!(header, "property float {property}").expect("string write");
    }
    for index in 0..stride {
        writeln!(header, "property float f_rest_{index}").expect("string write");
    }
    for property in &SPLAT_PROPERTIES[9..] {
        writeln!(header, "property float {property}").expect("string write");
    }
    header.push_str("end_header\n");
    let bytes = (count as u64)
        .checked_mul(((SPLAT_PROPERTIES.len() + stride) * 4) as u64)
        .and_then(|body| body.checked_add(header.len() as u64))
        .ok_or_else(|| {
            err(
                ErrorCode::ValueOutOfRange,
                "ply_splat_size",
                "native PLY file size overflow",
            )
        })?;
    if bytes > MAX_COLMAP_FILE_BYTES {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "ply_splat_size",
            format!("native PLY requires {bytes} bytes, file cap is {MAX_COLMAP_FILE_BYTES}"),
        ));
    }
    Ok((header, bytes))
}

/// Calculate the exact output size subject to the native PLY format and file cap.
pub fn native_splat_ply_file_bytes(
    count: usize,
    basis: ColorBasis,
) -> Result<u64, spirula_core::DomainError> {
    native_splat_ply_header(count, basis).map(|(_, bytes)| bytes)
}

/// Publish the active native rows using the reference full-SH PLY layout.
pub fn write_native_splat_ply(
    path: &Path,
    tensors: ReferenceModelTensors<'_>,
    count: usize,
    basis: ColorBasis,
    cancel: &CancelToken,
) -> Result<(), spirula_core::DomainError> {
    cancel.check()?;
    let (header, bytes) = native_splat_ply_header(count, basis)?;
    let stride = basis.row_floats();
    if [
        tensors.means.len(),
        tensors.quats_wxyz.len(),
        tensors.scales_log.len(),
        tensors.opacities_logit.len(),
        tensors.features_dc.len(),
    ]
    .into_iter()
    .any(|len| len < count)
        || count
            .checked_mul(stride)
            .is_none_or(|len| len > tensors.features_sh.len())
    {
        return Err(err(
            ErrorCode::InvalidArgument,
            "ply_splat_size",
            "invalid native PLY tensor shape",
        ));
    }
    let path_label = path.to_string_lossy();
    let map_write = |source| {
        err_path(
            ErrorCode::WriteFailed,
            &path_label,
            format!("native PLY write: {source}"),
        )
    };
    publish_writer(
        path,
        PublishOptions::default().with_cancel(cancel),
        |file| {
            let mut writer = BufWriter::new(file);
            writer.write_all(header.as_bytes()).map_err(map_write)?;
            let mut poll = ParseCancel::new(Some(cancel));
            for row in 0..count {
                poll.tick(1)?;
                let rest = &tensors.features_sh[row * stride..(row + 1) * stride];
                let channel_major = (0..3).flat_map(|channel| rest.iter().skip(channel).step_by(3));
                let values = tensors.means[row]
                    .iter()
                    .chain(&[0.0; 3])
                    .chain(tensors.features_dc[row].iter())
                    .chain(channel_major)
                    .chain(std::iter::once(&tensors.opacities_logit[row]))
                    .chain(tensors.scales_log[row].iter())
                    .chain(&tensors.quats_wxyz[row]);
                for &value in values {
                    if !value.is_finite() {
                        return Err(err(
                            ErrorCode::ValueOutOfRange,
                            "ply_splat",
                            "native PLY requires finite float32 values",
                        ));
                    }
                    writer.write_all(&value.to_le_bytes()).map_err(map_write)?;
                }
            }
            writer.flush().map_err(map_write)?;
            Ok(bytes)
        },
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::temp_harness::TempHarness;
    use spirula_core::ErrorCode;

    #[test]
    fn ascii_number_does_not_validate_the_remaining_body() {
        let mut body: &[u8] = b" 1.25 \xff";
        assert_eq!(parse_ascii_f64(&mut body, "test").unwrap(), 1.25);
        assert_eq!(body, b" \xff");
        let error = parse_ascii_f64(&mut body, "test").unwrap_err();
        assert_eq!(error.code(), ErrorCode::MalformedRecord);
    }

    #[test]
    fn ft7_native_ply_preserves_full_sh_layout_and_active_rows() {
        let temp = TempHarness::new().unwrap();
        let path = temp.child("model.ply").unwrap();
        let vectors = [
            try_vec3(1.0, 2.0, 3.0).unwrap().cast::<f32>(),
            try_vec3(0.0, 0.0, 0.0).unwrap().cast::<f32>(),
        ];
        let rest = [
            10.0, 20.0, 30.0, 11.0, 21.0, 31.0, 12.0, 22.0, 32.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ];
        let mut tensors = ReferenceModelTensors {
            means: &vectors,
            quats_wxyz: &[[1.0, 0.0, 0.0, 0.0], [0.0; 4]],
            scales_log: &vectors,
            opacities_logit: &[-1.0, 0.0],
            features_dc: &vectors,
            features_sh: &rest,
        };
        let basis = ColorBasis::try_new(1, 0).unwrap();
        let cancel = CancelToken::new();
        write_native_splat_ply(&path, tensors, 1, basis, &cancel).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(
            native_splat_ply_file_bytes(1, basis).unwrap(),
            bytes.len() as u64
        );
        let header_end = bytes
            .windows(11)
            .position(|bytes| bytes == b"end_header\n")
            .unwrap()
            + 11;
        let header = std::str::from_utf8(&bytes[..header_end]).unwrap();
        assert!(header.contains("element vertex 1\n"));
        assert!(header.contains("property float f_rest_8\nproperty float opacity\n"));
        let row: Vec<_> = bytes[header_end..]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        assert_eq!(
            row,
            [
                1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 20.0, 21.0, 22.0,
                30.0, 31.0, 32.0, -1.0, 1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0,
            ]
        );
        tensors.opacities_logit = &[f32::NAN, 0.0];
        assert_eq!(
            write_native_splat_ply(&path, tensors, 1, basis, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::ValueOutOfRange,
        );
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
    }

    #[test]
    fn native_ply_file_cap_rejects_before_tensor_allocation() {
        let basis = ColorBasis::try_new(3, 0).unwrap();
        let row_bytes = (SPLAT_PROPERTIES.len() + basis.row_floats()) * 4;
        let count = MAX_COLMAP_FILE_BYTES as usize / row_bytes;
        assert_eq!(
            native_splat_ply_file_bytes(0, basis).unwrap_err().code(),
            ErrorCode::InvalidArgument
        );
        assert!(native_splat_ply_file_bytes(1_000_000, basis).is_ok());
        let error = native_splat_ply_file_bytes(count, basis).unwrap_err();
        assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(
            error.context_value(spirula_core::ContextKey::Field),
            Some("ply_splat_size")
        );
    }

    #[test]
    fn ascii_xyz_rgb() {
        let h = TempHarness::new().unwrap();
        let p = h.path().join("a.ply");
        std::fs::write(
            &p,
            b"ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n1 2 3 10 20 30\n4 5 6 40 50 60\n",
        )
        .unwrap();
        let pts = read_ply_points(&p, None).unwrap();
        assert_eq!(pts.num(), 2);
        assert_eq!(pts.points[0].xyz, [1.0, 2.0, 3.0]);
        assert_eq!(pts.points[0].rgb, [10, 20, 30]);
        assert_eq!(pts.points[1].rgb, [40, 50, 60]);
    }

    #[test]
    fn binary_le_xyz_optional_rgb_defaults() {
        let h = TempHarness::new().unwrap();
        let p = h.path().join("b.ply");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(
            b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        );
        bytes.extend_from_slice(&1.5f32.to_le_bytes());
        bytes.extend_from_slice(&(-2.5f32).to_le_bytes());
        bytes.extend_from_slice(&3.25f32.to_le_bytes());
        std::fs::write(&p, &bytes).unwrap();
        let pts = read_ply_points(&p, None).unwrap();
        assert_eq!(pts.num(), 1);
        assert!((pts.points[0].xyz[0] - 1.5).abs() < 1e-6);
        assert_eq!(pts.points[0].rgb, [255, 255, 255]);
    }

    #[test]
    fn rejects_big_endian_list_truncated() {
        let h = TempHarness::new().unwrap();
        let be = h.path().join("be.ply");
        std::fs::write(
            &be,
            b"ply\nformat binary_big_endian 1.0\nelement vertex 0\nend_header\n",
        )
        .unwrap();
        assert_eq!(
            read_ply_points(&be, None).unwrap_err().code(),
            ErrorCode::UnsupportedFormat
        );

        let list = h.path().join("list.ply");
        std::fs::write(
            &list,
            b"ply\nformat ascii 1.0\nelement vertex 1\nproperty list uchar int vertex_indices\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 1 2 3\n",
        )
        .unwrap();
        assert_eq!(
            read_ply_points(&list, None).unwrap_err().code(),
            ErrorCode::UnsupportedFormat
        );

        let trunc = h.path().join("trunc.ply");
        std::fs::write(
            &trunc,
            b"ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        )
        .unwrap();
        // only header — body truncated
        assert_eq!(
            read_ply_points(&trunc, None).unwrap_err().code(),
            ErrorCode::MalformedRecord
        );
    }

    #[test]
    fn budget_rejects_before_alloc() {
        let h = TempHarness::new().unwrap();
        let p = h.path().join("big.ply");
        let mut body = String::from(
            "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        );
        for i in 0..3 {
            body.push_str(&format!("{i}.0 {i}.0 {i}.0\n"));
        }
        std::fs::write(&p, body).unwrap();
        let err = read_ply_points_budgeted(&p, None, 8).unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    }
}
