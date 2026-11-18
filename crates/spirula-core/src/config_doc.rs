//! Load and save a flat training-config document.
//!
//! The rules are recorded in `docs/phase-1/config.md`. This module does not
//! touch the filesystem.

use std::collections::BTreeSet;
use std::io::Write;
use std::mem::size_of;

use crate::CancelToken;
use crate::config::{
    FieldSpec, FieldType, TRAIN_CONFIG_FIELD_COUNT, TRAIN_CONFIG_FIELDS, TrainConfig, field_spec,
};
use crate::config_bind::{assign_field, canonical_field};
use crate::config_payload::{
    F32_CANONICAL_DISPLAY_MAX_BYTES, TRAIN_CONFIG_DEFAULT_STRINGS, quote_json_upper_bound_bytes,
    train_config_owned_payload_bytes,
};
use crate::config_value::{LexemeInteger, lexeme_integer};
use crate::json_doc::{
    JsonKind, JsonNumber, JsonValue, json_parse_payload_bound_bytes, parse_json_budgeted,
    quote_json, shape_error, version_error,
};
use crate::{ChoiceKind, ContextKey, DomainError, ErrorCode};

/// Current `schema_version` written by documents this crate originates.
pub const TRAIN_CONFIG_SCHEMA_VERSION: u64 = 1;

/// A config document loaded from text, plus the unknown values it carried.
#[derive(Clone, Debug)]
pub struct LoadedTrainConfig {
    /// Interpreted flags. Missing keys keep their defaults.
    pub config: TrainConfig,
    source: String,
    baseline: TrainConfig,
    version: Option<u64>,
    entries: Vec<RootSlot>,
}

#[derive(Clone, Debug)]
enum RootSlot {
    Version { raw: String },
    Known(&'static str),
    Unknown { name: String, raw: String },
}

/// One unknown root key and the JSON text of its value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownField {
    pub name: String,
    pub raw: String,
}

impl TrainConfig {
    /// Reject nonempty closed choices the reader would reject.
    ///
    /// An empty string is the canonical JSON `null` encoding and is writable
    /// for every string field. The explicit empty-string read restriction
    /// applies only to closed choices: `""` is rejected unless that choice's
    /// reference default is empty. Free, free-form and path fields accept an
    /// empty string even when their reference default is nonempty. `None`
    /// optionals stay valid.
    pub fn validate(&self) -> Result<(), DomainError> {
        crate::config_bind::validate_fields(self)
    }

    /// Current document: `schema_version` 1 and every field in table order.
    ///
    /// Returns the same error the reader would return for an invalid closed choice.
    pub fn to_current_json(&self) -> Result<String, DomainError> {
        self.validate()?;
        write_current(self, std::iter::empty())
    }

    /// Restore explicit values through the existing field codec under a typed
    /// peak budget. Both configs remain live; each field's scratch is released
    /// before restoring the next one.
    pub fn restore_explicit_fields_budgeted(
        &mut self,
        original: &Self,
        explicit: &BTreeSet<String>,
        budget: u64,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        for name in explicit {
            cancel.check()?;
            let Some(spec) = field_spec(name) else {
                continue;
            };
            let live = doc_add(
                self.retained_owned_payload_bytes(cancel)?,
                original.retained_owned_payload_bytes(cancel)?,
            )?;
            let raw_bound = canonical_field_upper_bound_bytes(original, spec)?;
            let need = doc_add(live, raw_bound)?;
            if need > budget {
                return Err(doc_budget_error(need, budget));
            }
            let raw = canonical_field(original, name).expect("known field");
            if raw.capacity() as u64 > raw_bound {
                return Err(doc_budget_error(raw.capacity() as u64, raw_bound));
            }
            let parse_bound = json_parse_payload_bound_bytes(&raw, cancel)?;
            let need = doc_add(
                doc_add(doc_add(live, raw.capacity() as u64)?, parse_bound)?,
                raw.len() as u64,
            )?;
            if need > budget {
                return Err(doc_budget_error(need, budget));
            }
            let value = parse_json_budgeted(&raw, parse_bound, cancel)?;
            assign_field(self, name, &value)?;
        }
        cancel.check()
    }
}

/// Serialized byte length of [`TrainConfig::to_current_json`] without building the output.
pub fn train_config_current_json_byte_len(
    config: &TrainConfig,
    unknown: &[UnknownField],
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    config.validate()?;
    current_json_byte_len(
        config,
        unknown.iter().map(|f| (f.name.as_str(), f.raw.as_str())),
        cancel,
    )
}

/// Conservative peak typed bytes for [`TrainConfig::to_current_json`] and
/// [`train_config_current_json_byte_len`]: final UTF-8 output plus the largest
/// per-field canonical fragment bound (no live `String` or `Vec` allocation).
///
/// Opaque allocator / BTree node storage is excluded.
pub fn train_config_current_json_peak_bound_bytes(
    config: &TrainConfig,
    unknown: &[UnknownField],
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    config.validate()?;
    cancel.check()?;
    let mut output = b"{\"schema_version\":1".len() as u64;
    let mut scratch_peak = 0u64;
    for (index, spec) in TRAIN_CONFIG_FIELDS.iter().enumerate() {
        if index.is_multiple_of(16) {
            cancel.check()?;
        }
        output = doc_add(
            output,
            1 + quote_json_upper_bound_bytes(spec.name)?
                + 1
                + canonical_field_upper_bound_bytes(config, spec)?,
        )?;
        scratch_peak = scratch_peak.max(doc_add(
            canonical_field_upper_bound_bytes(config, spec)?,
            quote_json_upper_bound_bytes(spec.name)?,
        )?);
    }
    for (index, field) in unknown.iter().enumerate() {
        if index.is_multiple_of(8) {
            cancel.check()?;
        }
        output = doc_add(
            output,
            1 + quote_json_upper_bound_bytes(&field.name)? + 1 + field.raw.len() as u64,
        )?;
        scratch_peak = scratch_peak.max(quote_json_upper_bound_bytes(&field.name)?);
    }
    output = doc_add(output, 2)?;
    cancel.check()?;
    doc_add(output, scratch_peak)
}

impl LoadedTrainConfig {
    /// Parse a config document. Legacy files omit `schema_version`.
    pub fn parse(text: &str) -> Result<Self, DomainError> {
        Self::parse_budgeted(text, u64::MAX, &CancelToken::new())
    }

    /// Parse under a typed budget covering the JSON tree and config binding
    /// copies ([`train_config_document_parse_bound_bytes`]). `text` is borrowed;
    /// callers charge its backing separately.
    pub fn parse_budgeted(
        text: &str,
        budget: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        let need = train_config_document_parse_bound_bytes(text, cancel)?;
        if need > budget {
            return Err(doc_budget_error(need, budget));
        }
        let root = parse_json_budgeted(text, budget, cancel)?;
        let JsonKind::Object(pairs) = root.kind else {
            return Err(shape_error("document", "object", root.actual()));
        };
        let mut seen = BTreeSet::new();
        for (name, _) in &pairs {
            if !seen.insert(name.clone()) {
                return Err(shape_error(name, "unique key", "duplicate key"));
            }
        }

        let mut config = TrainConfig::default();
        let mut version = None;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(pairs.len())
            .map_err(|_| doc_budget_error(need, budget))?;
        if entries.capacity() != pairs.len() {
            return Err(doc_budget_error(u64::MAX, budget));
        }
        for (name, value) in &pairs {
            if name == "schema_version" {
                version = Some(read_version(value)?);
                entries.push(RootSlot::Version {
                    raw: value.raw().to_owned(),
                });
                continue;
            }
            if assign_field(&mut config, name, value)? {
                let spec_name = crate::field_spec(name)
                    .map(|spec| spec.name)
                    .expect("assigned field");
                entries.push(RootSlot::Known(spec_name));
            } else {
                entries.push(RootSlot::Unknown {
                    name: name.clone(),
                    raw: value.raw().to_owned(),
                });
            }
        }

        Ok(Self {
            baseline: config.clone(),
            config,
            source: text.to_owned(),
            version,
            entries,
        })
    }

    /// Move out training config parts without cloning unknown or explicit sets.
    ///
    /// Budget covers retained `TrainConfig`, moved `UnknownField` backing, and
    /// explicit catalog name `String`s. Drops `source` and `baseline` before
    /// building outputs.
    pub fn into_training_parts_budgeted(
        self,
        budget: u64,
        cancel: &CancelToken,
    ) -> Result<(TrainConfig, Vec<UnknownField>, BTreeSet<String>), DomainError> {
        cancel.check()?;
        let LoadedTrainConfig {
            config,
            source,
            baseline,
            version: _,
            entries,
        } = self;
        drop(source);
        drop(baseline);
        let need = training_parts_peak_bytes(&config, &entries, cancel)?;
        if need > budget {
            return Err(doc_budget_error(need, budget));
        }
        let unknown_count = entries
            .iter()
            .filter(|slot| matches!(slot, RootSlot::Unknown { .. }))
            .count();
        let mut unknown = Vec::new();
        if unknown_count > 0 {
            unknown
                .try_reserve_exact(unknown_count)
                .map_err(|_| doc_budget_error(need, budget))?;
        }
        if unknown.capacity() != unknown_count {
            return Err(doc_budget_error(u64::MAX, budget));
        }
        let mut explicit = BTreeSet::new();
        for slot in entries {
            match slot {
                RootSlot::Unknown { name, raw } => unknown.push(UnknownField { name, raw }),
                RootSlot::Known(name) => {
                    explicit.insert((*name).to_owned());
                }
                RootSlot::Version { .. } => {}
            }
        }
        cancel.check()?;
        Ok((config, unknown, explicit))
    }

    /// `Some(1)` for a current document. `None` means an unversioned legacy file.
    pub const fn schema_version(&self) -> Option<u64> {
        self.version
    }

    /// Exact text this document was parsed from.
    ///
    /// Filesystem migrators compare this to the live file so a stale in-memory
    /// snapshot cannot rewrite a document another writer already changed.
    pub fn source_text(&self) -> &str {
        &self.source
    }

    /// Unknown root keys, in document order. Nested values stay in [`UnknownField::raw`].
    pub fn unknown_fields(&self) -> Vec<UnknownField> {
        self.entries
            .iter()
            .filter_map(|slot| match slot {
                RootSlot::Unknown { name, raw } => Some(UnknownField {
                    name: name.clone(),
                    raw: raw.clone(),
                }),
                _ => None,
            })
            .collect()
    }

    /// Known catalog fields present in the source document (explicit overrides).
    ///
    /// Used by train plan macro expansion so named quality/preset macros do not
    /// overwrite values the user already set.
    pub fn explicit_field_names(&self) -> BTreeSet<String> {
        self.entries
            .iter()
            .filter_map(|slot| match slot {
                RootSlot::Known(name) => Some((*name).to_owned()),
                _ => None,
            })
            .collect()
    }

    /// Save without inserting untouched defaults or a missing `schema_version`.
    ///
    /// An unchanged valid config returns the original text. Edited fields that
    /// were absent are appended in table order. Unknown values are copied from
    /// the source text. An invalid closed choice is not written.
    pub fn to_preserved_json(&self) -> Result<String, DomainError> {
        self.config.validate()?;
        if self.config.same_values(&self.baseline) {
            return Ok(self.source.clone());
        }
        let mut out = String::from("{");
        let mut first = true;
        let mut seen = BTreeSet::new();
        for slot in &self.entries {
            match slot {
                RootSlot::Version { raw } => {
                    push_entry(&mut out, &mut first, "schema_version", raw);
                    seen.insert("schema_version");
                }
                RootSlot::Known(name) => {
                    let raw = canonical_field(&self.config, name).expect("known field");
                    push_entry(&mut out, &mut first, name, &raw);
                    seen.insert(name);
                }
                RootSlot::Unknown { name, raw } => {
                    push_entry(&mut out, &mut first, name, raw);
                }
            }
        }
        for spec in TRAIN_CONFIG_FIELDS {
            if seen.contains(spec.name) {
                continue;
            }
            let now = canonical_field(&self.config, spec.name).expect("known field");
            let before = canonical_field(&self.baseline, spec.name).expect("known field");
            if now != before {
                push_entry(&mut out, &mut first, spec.name, &now);
            }
        }
        out.push('}');
        out.push('\n');
        Ok(out)
    }

    /// Explicit migration text. Does not write a file.
    pub fn to_current_json(&self) -> Result<String, DomainError> {
        let unknown = self.entries.iter().filter_map(|slot| match slot {
            RootSlot::Unknown { name, raw } => Some((name.as_str(), raw.as_str())),
            _ => None,
        });
        self.config.validate()?;
        write_current(&self.config, unknown)
    }
}

/// Golden catalog of every field, its metadata and the canonical default spelling.
pub fn field_catalog_json() -> String {
    let mut out = format!(
        "{{\"schema\":\"spirula-train-config-catalog\",\"version\":1,\"field_count\":{TRAIN_CONFIG_FIELD_COUNT},\"fields\":["
    );
    let defaults = TrainConfig::default();
    for (index, spec) in TRAIN_CONFIG_FIELDS.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        let default_json = canonical_field(&defaults, spec.name).expect("known field");
        let value_type = match spec.value_type {
            FieldType::String => "string",
            FieldType::Int => "int",
            FieldType::Bool => "bool",
            FieldType::Float => "float",
            FieldType::OptionalBool => "optional_bool",
            FieldType::OptionalFloat => "optional_float",
            FieldType::OptionalInt => "optional_int",
            FieldType::Vec3Int => "vec3_int",
            FieldType::Vec3Float => "vec3_float",
        };
        let choice_kind = match spec.choice_kind {
            ChoiceKind::Free => "free",
            ChoiceKind::FreeForm => "free_form",
            ChoiceKind::Path => "path",
            ChoiceKind::Closed(_) => "closed",
        };
        out.push_str(&format!(
            "{{\"name\":{},\"type\":{},\"section\":{},\"tier\":{},\"choices\":{},\"choice_kind\":{},\"empty_is_unset\":{},\"default_json\":{}}}",
            quote_json(spec.name),
            quote_json(value_type),
            quote_json(spec.section),
            quote_json(spec.tier),
            quote_json(spec.choices),
            quote_json(choice_kind),
            if spec.empty_is_unset { "true" } else { "false" },
            quote_json(&default_json),
        ));
    }
    out.push_str("]}\n");
    out
}

fn training_parts_peak_bytes(
    config: &TrainConfig,
    entries: &Vec<RootSlot>,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    let mut total = train_config_owned_payload_bytes(config, cancel)?;
    total = doc_add(
        total,
        doc_mul(entries.capacity() as u64, size_of::<RootSlot>() as u64)?,
    )?;
    for slot in entries {
        cancel.check()?;
        total = doc_add(
            total,
            match slot {
                RootSlot::Unknown { name, raw } => doc_add(
                    doc_add(name.capacity() as u64, raw.capacity() as u64)?,
                    size_of::<UnknownField>() as u64,
                )?,
                RootSlot::Known(name) => doc_add(name.len() as u64, size_of::<String>() as u64)?,
                RootSlot::Version { raw } => raw.capacity() as u64,
            },
        )?;
    }
    Ok(total)
}

fn write_current<'a>(
    config: &TrainConfig,
    unknown: impl Iterator<Item = (&'a str, &'a str)> + Clone,
) -> Result<String, DomainError> {
    let cancel = CancelToken::new();
    let length = current_json_byte_len(config, unknown.clone(), &cancel)?;
    let length =
        usize::try_from(length).map_err(|_| doc_budget_error(length, usize::MAX as u64))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(length)
        .map_err(|_| doc_budget_error(length as u64, 0))?;
    if buf.capacity() != length {
        return Err(doc_budget_error(buf.capacity() as u64, length as u64));
    }
    write_current_into(&mut buf, config, unknown, &cancel)?;
    Ok(String::from_utf8(buf).expect("utf8 config json"))
}

fn current_json_byte_len<'a>(
    config: &TrainConfig,
    unknown: impl Iterator<Item = (&'a str, &'a str)>,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    struct Counter(u64);
    impl Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_add(bytes.len() as u64)
                .ok_or_else(|| std::io::Error::other("config byte count overflow"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter(0);
    write_current_into(&mut counter, config, unknown, cancel)?;
    Ok(counter.0)
}

fn write_current_into<'a, W: Write>(
    sink: &mut W,
    config: &TrainConfig,
    unknown: impl Iterator<Item = (&'a str, &'a str)>,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    write!(sink, "{{\"schema_version\":{TRAIN_CONFIG_SCHEMA_VERSION}").map_err(|_| {
        DomainError::try_new(crate::ErrorCode::Internal, "config json write failed").expect("msg")
    })?;
    for (index, spec) in TRAIN_CONFIG_FIELDS.iter().enumerate() {
        if index.is_multiple_of(16) {
            cancel.check()?;
        }
        let raw = canonical_field(config, spec.name).expect("known field");
        sink.write_all(b",").map_err(|_| {
            DomainError::try_new(crate::ErrorCode::Internal, "config json write failed")
                .expect("msg")
        })?;
        sink.write_all(quote_json(spec.name).as_bytes())
            .map_err(|_| {
                DomainError::try_new(crate::ErrorCode::Internal, "config json write failed")
                    .expect("msg")
            })?;
        sink.write_all(b":").map_err(|_| {
            DomainError::try_new(crate::ErrorCode::Internal, "config json write failed")
                .expect("msg")
        })?;
        sink.write_all(raw.as_bytes()).map_err(|_| {
            DomainError::try_new(crate::ErrorCode::Internal, "config json write failed")
                .expect("msg")
        })?;
    }
    for (index, (name, raw)) in unknown.enumerate() {
        if index.is_multiple_of(8) {
            cancel.check()?;
        }
        sink.write_all(b",").map_err(|_| {
            DomainError::try_new(crate::ErrorCode::Internal, "config json write failed")
                .expect("msg")
        })?;
        sink.write_all(quote_json(name).as_bytes()).map_err(|_| {
            DomainError::try_new(crate::ErrorCode::Internal, "config json write failed")
                .expect("msg")
        })?;
        sink.write_all(b":").map_err(|_| {
            DomainError::try_new(crate::ErrorCode::Internal, "config json write failed")
                .expect("msg")
        })?;
        sink.write_all(raw.as_bytes()).map_err(|_| {
            DomainError::try_new(crate::ErrorCode::Internal, "config json write failed")
                .expect("msg")
        })?;
    }
    sink.write_all(b"}\n").map_err(|_| {
        DomainError::try_new(crate::ErrorCode::Internal, "config json write failed").expect("msg")
    })?;
    cancel.check()?;
    Ok(())
}

fn doc_add(acc: u64, n: u64) -> Result<u64, DomainError> {
    acc.checked_add(n).ok_or_else(|| {
        DomainError::try_new(
            ErrorCode::AllocationFailed,
            "train config document bound overflow".to_owned(),
        )
        .expect("message")
        .with_context(ContextKey::Field, "config")
        .expect("field")
    })
}

fn doc_mul(count: u64, bytes: u64) -> Result<u64, DomainError> {
    count
        .checked_mul(bytes)
        .ok_or_else(|| doc_budget_error(u64::MAX, 0))
}

fn doc_budget_error(need: u64, budget: u64) -> DomainError {
    DomainError::try_new(
        ErrorCode::AllocationFailed,
        format!("train config document {need} bytes exceeds budget {budget}"),
    )
    .expect("message")
    .with_context(ContextKey::Field, "config")
    .expect("field")
}

/// Typed parse bound for [`LoadedTrainConfig::parse_budgeted`].
pub fn train_config_document_parse_bound_bytes(
    text: &str,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let json = json_parse_payload_bound_bytes(text, cancel)?;
    let bind = loaded_config_binding_bound_bytes(text, cancel)?;
    doc_add(json, bind)
}

fn loaded_config_binding_bound_bytes(text: &str, cancel: &CancelToken) -> Result<u64, DomainError> {
    let mut total = text.len() as u64;
    total = doc_add(total, 2 * size_of::<TrainConfig>() as u64)?;
    for literal in TRAIN_CONFIG_DEFAULT_STRINGS {
        total = doc_add(total, doc_mul(2, literal.len() as u64)?)?;
    }
    let root = match scan_root_slots_bound(text.strip_prefix('\u{feff}').unwrap_or(text), cancel) {
        Ok(root) => root,
        Err(error) if error.code() == ErrorCode::MalformedRecord => {
            let per_byte = size_of::<RootSlot>() + size_of::<String>() + 3;
            return doc_add(total, doc_mul(text.len() as u64, per_byte as u64)?);
        }
        Err(error) => return Err(error),
    };
    total = doc_add(total, root.slots_backing)?;
    total = doc_add(total, root.seen_keys)?;
    total = doc_add(total, root.unknown_extra)?;
    cancel.check()?;
    Ok(total)
}

struct RootScanBound {
    slots_backing: u64,
    seen_keys: u64,
    unknown_extra: u64,
}

fn scan_root_slots_bound(text: &str, cancel: &CancelToken) -> Result<RootScanBound, DomainError> {
    let mut scanner = RootBoundScanner {
        text,
        index: 0,
        cancel,
        steps: 0,
        last_key_start: 0,
        last_key_body: 0,
    };
    scanner.skip_ws()?;
    if scanner.done() || scanner.peek()? != b'{' {
        return Ok(RootScanBound {
            slots_backing: 0,
            seen_keys: 0,
            unknown_extra: 0,
        });
    }
    scanner.bump()?;
    scanner.skip_ws()?;
    let mut key_count = 0u64;
    let mut seen_keys = 0u64;
    let mut unknown_extra = 0u64;
    if scanner.peek()? != b'}' {
        loop {
            scanner.checkpoint()?;
            key_count = doc_add(key_count, 1)?;
            scanner.skip_ws()?;
            let key_body = scanner.string_body_len()?;
            seen_keys = doc_add(
                seen_keys,
                doc_add(key_body as u64, size_of::<String>() as u64)?,
            )?;
            scanner.skip_ws()?;
            if scanner.bump()? != b':' {
                break;
            }
            let value_start = scanner.index;
            scanner.skip_value(0)?;
            let raw_span = scanner
                .index
                .checked_sub(value_start)
                .ok_or_else(|| doc_budget_error(u64::MAX, 0))? as u64;
            unknown_extra = doc_add(unknown_extra, key_body as u64)?;
            unknown_extra = doc_add(unknown_extra, doc_mul(2, raw_span)?)?;
            scanner.skip_ws()?;
            match scanner.peek()? {
                b'}' => {
                    scanner.bump()?;
                    break;
                }
                b',' => {
                    scanner.bump()?;
                }
                _ => break,
            }
        }
    } else {
        scanner.bump()?;
    }
    let slots_backing = doc_mul(key_count, size_of::<RootSlot>() as u64)?;
    Ok(RootScanBound {
        slots_backing,
        seen_keys,
        unknown_extra,
    })
}

struct RootBoundScanner<'a> {
    text: &'a str,
    index: usize,
    cancel: &'a CancelToken,
    steps: usize,
    last_key_start: usize,
    last_key_body: usize,
}

impl<'a> RootBoundScanner<'a> {
    fn done(&self) -> bool {
        self.index >= self.text.len()
    }

    fn peek(&self) -> Result<u8, DomainError> {
        self.text
            .as_bytes()
            .get(self.index)
            .copied()
            .ok_or_else(|| crate::json_doc::parse_error(self.index, "unexpected end of input"))
    }

    fn bump(&mut self) -> Result<u8, DomainError> {
        self.checkpoint()?;
        let byte = self.peek()?;
        self.index += 1;
        Ok(byte)
    }

    fn skip_ws(&mut self) -> Result<(), DomainError> {
        while !self.done() {
            match self.peek()? {
                b' ' | b'\t' | b'\n' | b'\r' => self.index += 1,
                _ => break,
            }
        }
        Ok(())
    }

    fn checkpoint(&mut self) -> Result<(), DomainError> {
        self.steps = self.steps.wrapping_add(1);
        if self.steps.is_multiple_of(32) {
            self.cancel.check()?;
        }
        Ok(())
    }

    fn string_body_len(&mut self) -> Result<usize, DomainError> {
        self.last_key_start = self.index;
        if self.bump()? != b'"' {
            return Ok(0);
        }
        let start = self.index;
        loop {
            if self.done() {
                return Ok(self.index.saturating_sub(start));
            }
            let byte = self.bump()?;
            if byte == b'"' {
                self.last_key_body = self.index.saturating_sub(1).saturating_sub(start);
                return Ok(self.last_key_body);
            }
            if byte == b'\\' && !self.done() {
                self.bump()?;
            }
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), DomainError> {
        if depth > 256 {
            return Ok(());
        }
        self.skip_ws()?;
        match self.peek()? {
            b'{' => {
                let _ = self.bump()?;
                self.skip_ws()?;
                if self.peek()? != b'}' {
                    loop {
                        self.skip_ws()?;
                        let _ = self.string_body_len()?;
                        self.skip_ws()?;
                        if self.bump()? != b':' {
                            break;
                        }
                        self.skip_value(depth + 1)?;
                        self.skip_ws()?;
                        match self.peek()? {
                            b'}' => {
                                self.bump()?;
                                break;
                            }
                            b',' => {
                                let _ = self.bump()?;
                            }
                            _ => break,
                        }
                    }
                } else {
                    self.bump()?;
                }
            }
            b'[' => {
                let _ = self.bump()?;
                self.skip_ws()?;
                if self.peek()? != b']' {
                    loop {
                        self.skip_value(depth + 1)?;
                        self.skip_ws()?;
                        match self.peek()? {
                            b']' => {
                                self.bump()?;
                                break;
                            }
                            b',' => {
                                let _ = self.bump()?;
                            }
                            _ => break,
                        }
                    }
                } else {
                    self.bump()?;
                }
            }
            b'"' => {
                let _ = self.string_body_len()?;
            }
            _ => {
                while !self.done()
                    && !matches!(
                        self.peek()?,
                        b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}' | b']'
                    )
                {
                    self.bump()?;
                }
            }
        }
        Ok(())
    }
}

fn canonical_field_upper_bound_bytes(
    config: &TrainConfig,
    spec: &FieldSpec,
) -> Result<u64, DomainError> {
    use crate::config::FieldType;
    let bound = match spec.value_type {
        FieldType::String => match train_config_string_ref(config, spec.name) {
            None | Some("") => 4u64,
            Some(value) => quote_json_upper_bound_bytes(value)?,
        },
        FieldType::Int => 11u64,
        FieldType::Bool => 5u64,
        FieldType::Float => F32_CANONICAL_DISPLAY_MAX_BYTES as u64,
        FieldType::OptionalBool => 5u64,
        FieldType::OptionalInt => 11u64,
        FieldType::OptionalFloat => F32_CANONICAL_DISPLAY_MAX_BYTES as u64,
        FieldType::Vec3Int => 3 * 11 + 4,
        FieldType::Vec3Float => 3 * F32_CANONICAL_DISPLAY_MAX_BYTES as u64 + 4,
    };
    Ok(bound)
}

fn train_config_string_ref<'a>(config: &'a TrainConfig, name: &str) -> Option<&'a str> {
    match name {
        "data" => Some(&config.data),
        "resume" => Some(&config.resume),
        "output_dir_prefix" => Some(&config.output_dir_prefix),
        "output_dir_name" => Some(&config.output_dir_name),
        "lpips_checkpoints" => Some(&config.lpips_checkpoints),
        "data_format" => Some(&config.data_format),
        "image_dir" => Some(&config.image_dir),
        "mask_dir" => Some(&config.mask_dir),
        "depth_dir" => Some(&config.depth_dir),
        "normal_dir" => Some(&config.normal_dir),
        "colmap_recon_dir" => Some(&config.colmap_recon_dir),
        "metashape_xml" => Some(&config.metashape_xml),
        "metashape_ply" => Some(&config.metashape_ply),
        "metashape_psx" => Some(&config.metashape_psx),
        "seed_pointcloud" => Some(&config.seed_pointcloud),
        "init_ply" => Some(&config.init_ply),
        "partition" => Some(&config.partition),
        "roi_region" => Some(&config.roi_region),
        "downscale_rounding_mode" => Some(&config.downscale_rounding_mode),
        "progressive_resolution_schedule" => Some(&config.progressive_resolution_schedule),
        "progressive_splat_budget_schedule" => Some(&config.progressive_splat_budget_schedule),
        "eval_mode" => Some(&config.eval_mode),
        "warp_face_fit" => Some(&config.warp_face_fit),
        "exif_orientation" => Some(&config.exif_orientation),
        "orientation_method" => Some(&config.orientation_method),
        "center_method" => Some(&config.center_method),
        "scene_center" => Some(&config.scene_center),
        "train_frame" => Some(&config.train_frame),
        "primitive" => Some(&config.primitive),
        "background_mode" => Some(&config.background_mode),
        "random_init" => Some(&config.random_init),
        "random_init_distribution" => Some(&config.random_init_distribution),
        "random_init_center" => Some(&config.random_init_center),
        "random_init_spread" => Some(&config.random_init_spread),
        "quality" => Some(&config.quality),
        "distraction_robustness" => Some(&config.distraction_robustness),
        "dead_criterion" => Some(&config.dead_criterion),
        "densify_score_mode" => Some(&config.densify_score_mode),
        "densify_loss_map_mode" => Some(&config.densify_loss_map_mode),
        "densify_accum_mode" => Some(&config.densify_accum_mode),
        "perceptual_loss" => Some(&config.perceptual_loss),
        "view_sampling" => Some(&config.view_sampling),
        "floater_suppression" => Some(&config.floater_suppression),
        "bilagrid_type" => Some(&config.bilagrid_type),
        "ppisp_param_type" => Some(&config.ppisp_param_type),
        "image_color_transfer" => Some(&config.image_color_transfer),
        "image_color_gamut" => Some(&config.image_color_gamut),
        "splat_color_transfer" => Some(&config.splat_color_transfer),
        "splat_color_gamut" => Some(&config.splat_color_gamut),
        "point_color_transfer" => Some(&config.point_color_transfer),
        "point_color_gamut" => Some(&config.point_color_gamut),
        "cache_images" => Some(&config.cache_images),
        "optimizer_offload" => Some(&config.optimizer_offload),
        _ => None,
    }
}

fn push_entry(out: &mut String, first: &mut bool, key: &str, raw: &str) {
    if !*first {
        out.push(',');
    }
    *first = false;
    out.push_str(&quote_json(key));
    out.push(':');
    out.push_str(raw);
}

fn read_version(value: &JsonValue) -> Result<u64, DomainError> {
    let JsonKind::Number(JsonNumber::Finite(_)) = value.kind else {
        return Err(shape_error("schema_version", "integer", value.actual()));
    };
    match lexeme_integer(value.raw()) {
        LexemeInteger::Fits(1) => Ok(1),
        LexemeInteger::Fits(_) | LexemeInteger::TooWide => Err(version_error(value.raw())),
        LexemeInteger::NotInteger => Err(shape_error("schema_version", "integer", value.raw())),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        LoadedTrainConfig, train_config_current_json_byte_len,
        train_config_current_json_peak_bound_bytes, train_config_document_parse_bound_bytes,
    };
    use crate::CancelReason;
    use crate::CancelToken;
    use crate::ErrorCode;
    use crate::config::{TRAIN_CONFIG_FIELDS, TrainConfig};
    use crate::config_bind::{canonical_field, fill_probe};

    #[test]
    fn parse_budgeted_exact_bound_succeeds_budget_minus_one_fails() {
        let cancel = CancelToken::new();
        let text = TrainConfig::default().to_current_json().unwrap();
        let need = train_config_document_parse_bound_bytes(&text, &cancel).unwrap();
        assert!(LoadedTrainConfig::parse_budgeted(&text, need, &cancel).is_ok());
        assert_eq!(
            LoadedTrainConfig::parse_budgeted(&text, need.saturating_sub(1), &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
    }

    #[test]
    fn root_binding_bound_covers_strings_after_fractional_and_nested_values() {
        let cancel = CancelToken::new();
        let data = "训练🦀".repeat(8192);
        let text = format!(
            r#"{{"means_lr":1.6e-4,"custom":{{ "a":1, "b":[0.5,{{"c":"x"}}] }},"d\u0061ta":"{data}"}}"#
        );
        let need = train_config_document_parse_bound_bytes(&text, &cancel).unwrap();
        let loaded = LoadedTrainConfig::parse_budgeted(&text, need, &cancel).unwrap();
        assert_eq!(loaded.config.data, data);
        let config_copies = loaded.config.retained_owned_payload_bytes(&cancel).unwrap()
            + loaded
                .baseline
                .retained_owned_payload_bytes(&cancel)
                .unwrap();
        assert!(need >= config_copies + loaded.source.capacity() as u64);
        assert_eq!(
            LoadedTrainConfig::parse_budgeted(&text, need - 1, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
    }

    #[test]
    fn peak_json_bound_covers_actual_to_current_json() {
        let cancel = CancelToken::new();
        let text = TrainConfig::default().to_current_json().unwrap();
        let peak =
            train_config_current_json_peak_bound_bytes(&TrainConfig::default(), &[], &cancel)
                .unwrap();
        let actual = text.len() as u64;
        assert!(peak >= actual, "peak {peak} actual {actual}");
        assert_eq!(
            train_config_current_json_byte_len(&TrainConfig::default(), &[], &cancel).unwrap(),
            actual
        );
    }

    #[test]
    fn into_training_parts_matches_helpers() {
        let cancel = CancelToken::new();
        let original = include_str!("../../../fixtures/checkpoints/tiny-run/config.json");
        let loaded = LoadedTrainConfig::parse(original).unwrap();
        let need =
            super::training_parts_peak_bytes(&loaded.config, &loaded.entries, &cancel).unwrap();
        let too_small = LoadedTrainConfig::parse(original)
            .unwrap()
            .into_training_parts_budgeted(need - 1, &cancel)
            .unwrap_err();
        assert_eq!(too_small.code(), ErrorCode::AllocationFailed);
        let (config, unknown, explicit) =
            loaded.into_training_parts_budgeted(need, &cancel).unwrap();
        let again = LoadedTrainConfig::parse(original).unwrap();
        assert!(config.same_values(&again.config));
        assert_eq!(unknown, again.unknown_fields());
        assert_eq!(explicit, again.explicit_field_names());
    }

    #[test]
    fn canonical_fragment_bounds_cover_extreme_fields() {
        for value in [f32::from_bits(1), -f32::from_bits(1), f32::MIN, f32::MAX] {
            for spec in TRAIN_CONFIG_FIELDS {
                if spec.value_type == crate::FieldType::OptionalFloat {
                    let parsed =
                        LoadedTrainConfig::parse(&format!("{{\"{}\":{value}}}", spec.name))
                            .unwrap();
                    let fragment = canonical_field(&parsed.config, spec.name).unwrap();
                    assert!(
                        super::canonical_field_upper_bound_bytes(&parsed.config, spec).unwrap()
                            >= fragment.capacity() as u64
                    );
                } else if spec.value_type == crate::FieldType::Vec3Int {
                    let parsed = LoadedTrainConfig::parse(&format!(
                        "{{\"{}\":[{},{},{}]}}",
                        spec.name,
                        i32::MIN,
                        i32::MIN,
                        i32::MIN
                    ))
                    .unwrap();
                    let fragment = canonical_field(&parsed.config, spec.name).unwrap();
                    assert!(
                        super::canonical_field_upper_bound_bytes(&parsed.config, spec).unwrap()
                            >= fragment.capacity() as u64
                    );
                }
            }
        }
    }

    #[test]
    fn document_bound_cancel() {
        let cancel = CancelToken::new();
        assert!(cancel.request(CancelReason::User));
        assert_eq!(
            train_config_document_parse_bound_bytes("{}", &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::Canceled
        );
    }

    #[test]
    fn nondefault_assignments_cover_every_field() {
        let defaults = TrainConfig::default();
        defaults.validate().unwrap();
        let mut config = TrainConfig::default();
        fill_probe(&mut config);
        config.validate().unwrap();
        assert_eq!(TRAIN_CONFIG_FIELDS.len(), 251);
        for spec in TRAIN_CONFIG_FIELDS {
            let now = canonical_field(&config, spec.name).expect(spec.name);
            let before = canonical_field(&defaults, spec.name).expect(spec.name);
            assert_ne!(now, before, "{}", spec.name);
        }
        let text = config.to_current_json().unwrap();
        let loaded = LoadedTrainConfig::parse(&text).unwrap();
        assert!(loaded.config.same_values(&config));
        assert_eq!(loaded.to_preserved_json().unwrap(), text);
        assert_eq!(loaded.to_current_json().unwrap(), text);
    }
}
