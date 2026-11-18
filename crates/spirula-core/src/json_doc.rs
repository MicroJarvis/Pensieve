//! JSON documents for `config.json`, including Python `Infinity` / `NaN`.
//!
//! Objects keep insertion order. Each value remembers its source text so an
//! unknown nested value can be written back unchanged.

use std::mem::size_of;

use crate::CancelToken;
use crate::{ContextKey, DomainError, ErrorCode};

const MAX_JSON_DEPTH: usize = 256;

/// Parsed JSON value.
#[derive(Clone, Debug)]
pub struct JsonValue {
    pub kind: JsonKind,
    raw: String,
}

/// JSON value kinds. Numbers retain the parsed numeric value.
#[derive(Clone, Debug)]
pub enum JsonKind {
    Null,
    Bool(bool),
    Number(JsonNumber),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

/// Numeric value. Non-finite tokens match the reference parser.
#[derive(Clone, Copy, Debug)]
pub enum JsonNumber {
    Finite(f64),
    Infinity,
    NegInfinity,
    NaN,
}

impl JsonValue {
    pub fn raw(&self) -> &str {
        &self.raw
    }

    pub(crate) fn actual(&self) -> &'static str {
        match self.kind {
            JsonKind::Null => "null",
            JsonKind::Bool(_) => "bool",
            JsonKind::Number(_) => "number",
            JsonKind::String(_) => "string",
            JsonKind::Array(_) => "array",
            JsonKind::Object(_) => "object",
        }
    }
}

/// Parse one JSON value. A leading UTF-8 BOM is ignored.
pub fn parse_json(text: &str) -> Result<JsonValue, DomainError> {
    parse_json_budgeted(text, u64::MAX, &CancelToken::new())
}

/// Conservative typed heap upper bound for [`parse_json_budgeted`] on `text`.
///
/// Counts `JsonValue` shells, each value's `raw` span, decoded JSON strings,
/// and direct-child `Vec` backing for objects and arrays. Encoded JSON string
/// body length is a conservative decoded UTF-8 capacity (escapes only shrink
/// except `\\u` pairs, bounded by the encoded span). Does not charge the input
/// `&str`, allocator control blocks, or opaque container nodes.
pub fn json_parse_payload_bound_bytes(
    text: &str,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    cancel.check()?;
    let mut scanner = BoundScanner {
        text,
        index: 0,
        cancel,
        steps: 0,
    };
    scanner.skip_ws()?;
    if scanner.done() {
        return Ok(0);
    }
    let scanned = scanner.value_bound(0);
    let total = match scanned {
        Ok(total) => {
            scanner.skip_ws()?;
            if scanner.done() {
                total
            } else {
                malformed_payload_bound(text.len())?
            }
        }
        Err(error)
            if error.code() == ErrorCode::MalformedRecord
                && !error.message().ends_with(": nesting too deep") =>
        {
            malformed_payload_bound(text.len())?
        }
        Err(error) => return Err(error),
    };
    cancel.check()?;
    Ok(total)
}

/// A partial malformed scan cannot size its later containers. Each input byte
/// can introduce at most one typed entry, one decoded byte, and one raw byte
/// per admitted nesting level. The parser still supplies the syntax error.
fn malformed_payload_bound(length: usize) -> Result<u64, DomainError> {
    let per_byte =
        2 * size_of::<(String, JsonValue)>() + 2 * size_of::<JsonValue>() + MAX_JSON_DEPTH + 3;
    usize_to_u64(length)?
        .checked_mul(per_byte as u64)
        .ok_or_else(bound_overflow)
}

/// Parse JSON with a preadmission budget for the typed tree from
/// [`json_parse_payload_bound_bytes`]. The source `text` is not charged.
pub(crate) fn parse_json_budgeted(
    text: &str,
    budget: u64,
    cancel: &CancelToken,
) -> Result<JsonValue, DomainError> {
    let need = json_parse_payload_bound_bytes(text, cancel)?;
    if need > budget {
        return Err(payload_budget_error(need, budget));
    }
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut parser = Parser {
        text,
        index: 0,
        cancel,
        steps: 0,
    };
    parser.skip_ws()?;
    if parser.done() {
        return Err(parse_error(0, "unexpected end of input"));
    }
    let value = parser.parse_value(0)?;
    parser.skip_ws()?;
    if !parser.done() {
        return Err(parse_error(parser.index, "trailing content"));
    }
    cancel.check()?;
    Ok(value)
}

pub(crate) fn parse_error(offset: usize, why: &str) -> DomainError {
    domain(
        ErrorCode::MalformedRecord,
        format!("config JSON parse error at byte {offset}: {why}"),
    )
    .with_context(ContextKey::Format, "config.json")
    .expect("format")
}

pub(crate) fn shape_error(field: &str, expected: &str, actual: &str) -> DomainError {
    domain(
        ErrorCode::MalformedRecord,
        format!("config field {field} must be {expected}, got {actual}"),
    )
    .with_context(ContextKey::Field, field)
    .expect("field")
    .with_context(ContextKey::Expected, expected)
    .expect("expected")
    .with_context(ContextKey::Actual, actual)
    .expect("actual")
    .with_context(ContextKey::Format, "config.json")
    .expect("format")
}

pub(crate) fn range_error(field: &str, actual: &str) -> DomainError {
    domain(
        ErrorCode::ValueOutOfRange,
        format!("config field {field} is outside i32"),
    )
    .with_context(ContextKey::Field, field)
    .expect("field")
    .with_context(ContextKey::Expected, "i32")
    .expect("expected")
    .with_context(ContextKey::Actual, actual)
    .expect("actual")
    .with_context(ContextKey::Format, "config.json")
    .expect("format")
}

pub(crate) fn choice_error(field: &str, actual: &str, choices: &str) -> DomainError {
    domain(
        ErrorCode::UnsupportedVersion,
        format!("config field {field} has unknown value {actual}"),
    )
    .with_context(ContextKey::Field, field)
    .expect("field")
    .with_context(ContextKey::Expected, choices)
    .expect("expected")
    .with_context(ContextKey::Actual, actual)
    .expect("actual")
    .with_context(ContextKey::Format, "config.json")
    .expect("format")
}

pub(crate) fn version_error(actual: &str) -> DomainError {
    domain(
        ErrorCode::UnsupportedVersion,
        format!("unsupported config schema_version {actual}"),
    )
    .with_context(ContextKey::Field, "schema_version")
    .expect("field")
    .with_context(ContextKey::Expected, "1")
    .expect("expected")
    .with_context(ContextKey::Actual, actual)
    .expect("actual")
    .with_context(ContextKey::Format, "config.json")
    .expect("format")
}

fn domain(code: ErrorCode, message: String) -> DomainError {
    DomainError::try_new(code, message).expect("config error message is not empty")
}

pub(crate) fn quote_json(text: &str) -> String {
    use std::fmt::Write;
    let length = crate::config_payload::quote_json_upper_bound_bytes(text).expect("quote size");
    let mut out = String::with_capacity(usize::try_from(length).expect("quote size"));
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if control.is_control() => {
                write!(&mut out, "\\u{value:04x}", value = u32::from(control)).expect("quote");
            }
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

pub(crate) fn format_f32(value: f32) -> String {
    format_numeric(format_args!("{}", CanonicalFloat(value)))
}

pub(crate) struct CanonicalFloat(pub f32);

impl std::fmt::Display for CanonicalFloat {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_nan() {
            formatter.write_str("NaN")
        } else if self.0.is_infinite() {
            formatter.write_str(if self.0.is_sign_positive() {
                "Infinity"
            } else {
                "-Infinity"
            })
        } else {
            std::fmt::Display::fmt(&self.0, formatter)
        }
    }
}

pub(crate) fn format_numeric(arguments: std::fmt::Arguments<'_>) -> String {
    use std::fmt::Write;
    struct Fragment {
        bytes: [u8; 3 * crate::config_payload::F32_CANONICAL_DISPLAY_MAX_BYTES + 4],
        len: usize,
    }
    impl Write for Fragment {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            let end = self.len.checked_add(text.len()).ok_or(std::fmt::Error)?;
            self.bytes
                .get_mut(self.len..end)
                .ok_or(std::fmt::Error)?
                .copy_from_slice(text.as_bytes());
            self.len = end;
            Ok(())
        }
    }
    let mut fragment = Fragment {
        bytes: [0; 3 * crate::config_payload::F32_CANONICAL_DISPLAY_MAX_BYTES + 4],
        len: 0,
    };
    fragment
        .write_fmt(arguments)
        .expect("bounded numeric fragment");
    std::str::from_utf8(&fragment.bytes[..fragment.len])
        .expect("numeric UTF-8")
        .to_owned()
}

fn payload_budget_error(need: u64, budget: u64) -> DomainError {
    domain(
        ErrorCode::AllocationFailed,
        format!("json parse payload {need} bytes exceeds budget {budget}"),
    )
    .with_context(ContextKey::Field, "config")
    .expect("field")
}

fn bound_overflow() -> DomainError {
    domain(
        ErrorCode::AllocationFailed,
        "json payload bound byte overflow".to_owned(),
    )
    .with_context(ContextKey::Field, "config")
    .expect("field")
}

fn bound_add(acc: u64, n: u64) -> Result<u64, DomainError> {
    acc.checked_add(n).ok_or_else(bound_overflow)
}

fn usize_to_u64(n: usize) -> Result<u64, DomainError> {
    u64::try_from(n).map_err(|_| bound_overflow())
}

fn json_value_shell_bytes() -> u64 {
    size_of::<JsonValue>() as u64
}

fn json_pair_shell_bytes() -> u64 {
    size_of::<(String, JsonValue)>() as u64
}

fn string_cap_bytes(len: usize) -> Result<u64, DomainError> {
    usize_to_u64(len)
}

fn vec_elems_bytes<T>(count: usize) -> Result<u64, DomainError> {
    usize_to_u64(count).and_then(|n| {
        n.checked_mul(size_of::<T>() as u64)
            .ok_or_else(bound_overflow)
    })
}

fn encoded_string_body_upper(encoded_without_quotes: usize) -> usize {
    encoded_without_quotes
}

struct Parser<'a> {
    text: &'a str,
    index: usize,
    cancel: &'a CancelToken,
    steps: usize,
}

impl<'a> Parser<'a> {
    fn done(&self) -> bool {
        self.index >= self.text.len()
    }

    fn checkpoint_cancel(&mut self) -> Result<(), DomainError> {
        self.steps = self.steps.wrapping_add(1);
        if self.steps.is_multiple_of(64) {
            self.cancel.check()?;
        }
        Ok(())
    }

    fn measure_string_encoded_body(&mut self) -> Result<usize, DomainError> {
        if self.bump()? != b'"' {
            return Err(parse_error(self.index - 1, "expected string"));
        }
        let start = self.index;
        loop {
            if self.done() {
                return Err(parse_error(self.index, "unterminated string"));
            }
            let byte = self.bump()?;
            if byte == b'"' {
                return Ok(self.index.saturating_sub(1).saturating_sub(start));
            }
            if byte != b'\\' {
                if byte <= 0x1F {
                    return Err(parse_error(self.index - 1, "unescaped control character"));
                }
                continue;
            }
            if self.done() {
                return Err(parse_error(self.index, "truncated escape"));
            }
            match self.bump()? {
                b'u' => {
                    let code = self.parse_hex4()?;
                    if (0xD800..=0xDBFF).contains(&code) {
                        if !self.starts_with("\\u") {
                            return Err(parse_error(self.index, "unpaired surrogate"));
                        }
                        self.index += 2;
                        let low = self.parse_hex4()?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return Err(parse_error(self.index, "bad low surrogate"));
                        }
                    }
                }
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                _ => return Err(parse_error(self.index - 1, "unknown escape")),
            }
        }
    }

    fn peek(&self) -> Result<u8, DomainError> {
        self.text
            .as_bytes()
            .get(self.index)
            .copied()
            .ok_or_else(|| parse_error(self.index, "unexpected end of input"))
    }

    fn bump(&mut self) -> Result<u8, DomainError> {
        self.checkpoint_cancel()?;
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

    fn count_container_items(&self, close: u8) -> Result<usize, DomainError> {
        let mut nested = 0usize;
        let mut quoted = false;
        let mut escaped = false;
        let mut count = 0usize;
        let mut occupied = false;
        for (offset, byte) in self.text.as_bytes()[self.index..]
            .iter()
            .copied()
            .enumerate()
        {
            if offset.is_multiple_of(64) {
                self.cancel.check()?;
            }
            if quoted {
                if escaped {
                    escaped = false;
                } else if byte == b'\\' {
                    escaped = true;
                } else if byte == b'"' {
                    quoted = false;
                }
                continue;
            }
            if byte == close && nested == 0 {
                return count
                    .checked_add(usize::from(occupied))
                    .ok_or_else(bound_overflow);
            }
            match byte {
                b'"' => {
                    quoted = true;
                    occupied = true;
                }
                b'{' | b'[' => {
                    nested += 1;
                    occupied = true;
                }
                b'}' | b']' => nested = nested.saturating_sub(1),
                b',' if nested == 0 => {
                    count = count.checked_add(1).ok_or_else(bound_overflow)?;
                    occupied = false;
                }
                b' ' | b'\t' | b'\n' | b'\r' => {}
                _ => occupied = true,
            }
        }
        count
            .checked_add(usize::from(occupied))
            .ok_or_else(bound_overflow)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, DomainError> {
        self.checkpoint_cancel()?;
        if depth > MAX_JSON_DEPTH {
            return Err(parse_error(self.index, "nesting too deep"));
        }
        self.skip_ws()?;
        let start = self.index;
        let byte = self.peek()?;
        let kind = match byte {
            b'{' => self.parse_object(depth)?,
            b'[' => self.parse_array(depth)?,
            b'"' => JsonKind::String(self.parse_string()?),
            b't' => {
                self.consume("true")?;
                JsonKind::Bool(true)
            }
            b'f' => {
                self.consume("false")?;
                JsonKind::Bool(false)
            }
            b'n' if self.starts_with("null") => {
                self.consume("null")?;
                JsonKind::Null
            }
            b'I' => {
                self.consume("Infinity")?;
                self.reject_ident_tail()?;
                JsonKind::Number(JsonNumber::Infinity)
            }
            b'N' => {
                self.consume("NaN")?;
                self.reject_ident_tail()?;
                JsonKind::Number(JsonNumber::NaN)
            }
            b'-' if self.starts_with("-Infinity") => {
                self.consume("-Infinity")?;
                self.reject_ident_tail()?;
                JsonKind::Number(JsonNumber::NegInfinity)
            }
            b'-' | b'0'..=b'9' => JsonKind::Number(self.parse_number()?),
            _ => return Err(parse_error(self.index, "unexpected character")),
        };
        Ok(JsonValue {
            kind,
            raw: self.text[start..self.index].to_owned(),
        })
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonKind, DomainError> {
        self.bump()?;
        let child_count = self.count_container_items(b'}')?;
        let mut fields = Vec::new();
        if child_count > 0 {
            fields.try_reserve_exact(child_count).map_err(|_| {
                payload_budget_error(
                    vec_elems_bytes::<(String, JsonValue)>(child_count).unwrap_or(0),
                    0,
                )
            })?;
        }
        if fields.capacity() != child_count {
            return Err(bound_overflow());
        }
        self.skip_ws()?;
        if self.peek()? == b'}' {
            self.bump()?;
            return Ok(JsonKind::Object(fields));
        }
        loop {
            self.skip_ws()?;
            if self.peek()? != b'"' {
                return Err(parse_error(self.index, "expected string"));
            }
            let key = self.parse_string()?;
            self.skip_ws()?;
            if self.bump()? != b':' {
                return Err(parse_error(self.index - 1, "expected ':'"));
            }
            fields.push((key, self.parse_value(depth + 1)?));
            self.skip_ws()?;
            match self.bump()? {
                b',' => continue,
                b'}' => return Ok(JsonKind::Object(fields)),
                _ => return Err(parse_error(self.index - 1, "expected ',' or '}'")),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonKind, DomainError> {
        self.bump()?;
        let child_count = self.count_container_items(b']')?;
        let mut items = Vec::new();
        if child_count > 0 {
            items.try_reserve_exact(child_count).map_err(|_| {
                payload_budget_error(vec_elems_bytes::<JsonValue>(child_count).unwrap_or(0), 0)
            })?;
        }
        if items.capacity() != child_count {
            return Err(bound_overflow());
        }
        self.skip_ws()?;
        if self.peek()? == b']' {
            self.bump()?;
            return Ok(JsonKind::Array(items));
        }
        loop {
            items.push(self.parse_value(depth + 1)?);
            self.skip_ws()?;
            match self.bump()? {
                b',' => continue,
                b']' => return Ok(JsonKind::Array(items)),
                _ => return Err(parse_error(self.index - 1, "expected ',' or ']'")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, DomainError> {
        let saved = self.index;
        let encoded_body = self.measure_string_encoded_body()?;
        self.index = saved;
        let upper = encoded_string_body_upper(encoded_body);
        let mut out = Vec::new();
        out.try_reserve_exact(upper)
            .map_err(|_| payload_budget_error(string_cap_bytes(upper).unwrap_or(0), 0))?;
        if out.capacity() != upper {
            return Err(bound_overflow());
        }
        if self.bump()? != b'"' {
            return Err(parse_error(self.index - 1, "expected string"));
        }
        loop {
            if self.done() {
                return Err(parse_error(self.index, "unterminated string"));
            }
            let byte = self.bump()?;
            if byte == b'"' {
                return String::from_utf8(out)
                    .map_err(|_| parse_error(self.index, "invalid UTF-8 in string"));
            }
            if byte != b'\\' {
                if byte <= 0x1F {
                    return Err(parse_error(self.index - 1, "unescaped control character"));
                }
                out.push(byte);
                continue;
            }
            if self.done() {
                return Err(parse_error(self.index, "truncated escape"));
            }
            match self.bump()? {
                b'"' => out.push(b'"'),
                b'\\' => out.push(b'\\'),
                b'/' => out.push(b'/'),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0c),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'u' => {
                    let mut code = self.parse_hex4()?;
                    if (0xD800..=0xDBFF).contains(&code) {
                        if !self.starts_with("\\u") {
                            return Err(parse_error(self.index, "unpaired surrogate"));
                        }
                        self.index += 2;
                        let low = self.parse_hex4()?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return Err(parse_error(self.index, "bad low surrogate"));
                        }
                        code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                    }
                    let character = char::from_u32(code)
                        .ok_or_else(|| parse_error(self.index, "invalid unicode scalar"))?;
                    let mut buf = [0; 4];
                    out.extend_from_slice(character.encode_utf8(&mut buf).as_bytes());
                }
                _ => return Err(parse_error(self.index - 1, "unknown escape")),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, DomainError> {
        if self.text.len() - self.index < 4 {
            return Err(parse_error(self.index, "truncated \\u escape"));
        }
        let mut value = 0u32;
        for _ in 0..4 {
            let byte = self.bump()?;
            value <<= 4;
            value |= match byte {
                b'0'..=b'9' => u32::from(byte - b'0'),
                b'a'..=b'f' => u32::from(byte - b'a' + 10),
                b'A'..=b'F' => u32::from(byte - b'A' + 10),
                _ => return Err(parse_error(self.index - 1, "bad \\u escape")),
            };
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<JsonNumber, DomainError> {
        let start = self.index;
        if self.peek()? == b'-' {
            self.index += 1;
        }
        let digits = self.peek()?;
        if digits == b'0' {
            self.index += 1;
        } else if digits.is_ascii_digit() {
            while !self.done() && self.peek()?.is_ascii_digit() {
                self.index += 1;
            }
        } else {
            return Err(parse_error(self.index, "bad number"));
        }
        if !self.done() && self.peek()? == b'.' {
            self.index += 1;
            if self.done() || !self.peek()?.is_ascii_digit() {
                return Err(parse_error(self.index, "bad number"));
            }
            while !self.done() && self.peek()?.is_ascii_digit() {
                self.index += 1;
            }
        }
        if !self.done() && matches!(self.peek()?, b'e' | b'E') {
            self.index += 1;
            if !self.done() && matches!(self.peek()?, b'+' | b'-') {
                self.index += 1;
            }
            if self.done() || !self.peek()?.is_ascii_digit() {
                return Err(parse_error(self.index, "bad number"));
            }
            while !self.done() && self.peek()?.is_ascii_digit() {
                self.index += 1;
            }
        }
        let raw = &self.text[start..self.index];
        let value = raw
            .parse::<f64>()
            .map_err(|_| parse_error(start, "bad number"))?;
        Ok(JsonNumber::Finite(value))
    }

    fn consume(&mut self, token: &str) -> Result<(), DomainError> {
        if self.starts_with(token) {
            self.index += token.len();
            Ok(())
        } else {
            Err(parse_error(self.index, "unexpected character"))
        }
    }

    fn starts_with(&self, token: &str) -> bool {
        self.text.as_bytes()[self.index..].starts_with(token.as_bytes())
    }

    fn reject_ident_tail(&self) -> Result<(), DomainError> {
        if self.done() {
            return Ok(());
        }
        let byte = self.text.as_bytes()[self.index];
        if byte.is_ascii_alphanumeric() || byte == b'_' {
            Err(parse_error(self.index, "unexpected character"))
        } else {
            Ok(())
        }
    }
}

struct BoundScanner<'a> {
    text: &'a str,
    index: usize,
    cancel: &'a CancelToken,
    steps: usize,
}

impl<'a> BoundScanner<'a> {
    fn done(&self) -> bool {
        self.index >= self.text.len()
    }

    fn peek(&self) -> Result<u8, DomainError> {
        self.text
            .as_bytes()
            .get(self.index)
            .copied()
            .ok_or_else(|| parse_error(self.index, "unexpected end of input"))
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
        if self.steps.is_multiple_of(64) {
            self.cancel.check()?;
        }
        Ok(())
    }

    fn value_bound(&mut self, depth: usize) -> Result<u64, DomainError> {
        self.checkpoint()?;
        if depth > MAX_JSON_DEPTH {
            return Err(parse_error(self.index, "nesting too deep"));
        }
        self.skip_ws()?;
        let start = self.index;
        let byte = self.peek()?;
        let payload = match byte {
            b'{' => self.object_bound(depth)?,
            b'[' => self.array_bound(depth)?,
            b'"' => {
                let body = self.string_encoded_body()?;
                string_cap_bytes(body)?
            }
            b't' | b'f' | b'n' | b'I' | b'N' | b'-' | b'0'..=b'9' => {
                self.skip_literal_value()?;
                0
            }
            _ => 0,
        };
        let span = self.index.saturating_sub(start);
        let raw = string_cap_bytes(span)?;
        bound_add(bound_add(json_value_shell_bytes(), payload)?, raw)
    }

    fn object_bound(&mut self, depth: usize) -> Result<u64, DomainError> {
        let _ = self.bump()?;
        self.skip_ws()?;
        let mut sum = 0u64;
        let mut child_count = 0usize;
        if self.peek()? != b'}' {
            loop {
                self.checkpoint()?;
                child_count = child_count.saturating_add(1);
                self.skip_ws()?;
                let key_body = self.string_encoded_body()?;
                let key_cap = string_cap_bytes(key_body)?;
                self.skip_ws()?;
                if self.bump()? != b':' {
                    break;
                }
                let val = self.value_bound(depth + 1)?;
                let pair = bound_add(bound_add(json_pair_shell_bytes(), key_cap)?, val)?;
                sum = bound_add(sum, pair)?;
                self.skip_ws()?;
                match self.peek()? {
                    b'}' => {
                        let _ = self.bump()?;
                        break;
                    }
                    b',' => {
                        let _ = self.bump()?;
                    }
                    _ => break,
                }
            }
        } else {
            let _ = self.bump()?;
        }
        let vec_backing = vec_elems_bytes::<(String, JsonValue)>(child_count)?;
        bound_add(vec_backing, sum)
    }

    fn array_bound(&mut self, depth: usize) -> Result<u64, DomainError> {
        let _ = self.bump()?;
        self.skip_ws()?;
        let mut sum = 0u64;
        let mut child_count = 0usize;
        if self.peek()? != b']' {
            loop {
                self.checkpoint()?;
                child_count = child_count.saturating_add(1);
                sum = bound_add(sum, self.value_bound(depth + 1)?)?;
                self.skip_ws()?;
                match self.peek()? {
                    b']' => {
                        let _ = self.bump()?;
                        break;
                    }
                    b',' => {
                        let _ = self.bump()?;
                    }
                    _ => break,
                }
            }
        } else {
            let _ = self.bump()?;
        }
        let vec_backing = vec_elems_bytes::<JsonValue>(child_count)?;
        bound_add(vec_backing, sum)
    }

    fn string_encoded_body(&mut self) -> Result<usize, DomainError> {
        let start = self.index;
        if self.bump()? != b'"' {
            return Ok(0);
        }
        loop {
            if self.done() {
                return Ok(encoded_string_body_upper(self.index.saturating_sub(start)));
            }
            let byte = self.bump()?;
            if byte == b'"' {
                return Ok(encoded_string_body_upper(
                    self.index.saturating_sub(1).saturating_sub(start),
                ));
            }
            if byte == b'\\' {
                if self.done() {
                    return Ok(encoded_string_body_upper(self.index.saturating_sub(start)));
                }
                let esc = self.bump()?;
                if esc == b'u' {
                    let _ = self.skip_hex4();
                    if self.starts_with("\\u") {
                        self.index += 2;
                        let _ = self.skip_hex4();
                    }
                }
            }
        }
    }

    fn skip_hex4(&mut self) -> Result<(), DomainError> {
        if self.text.len().saturating_sub(self.index) < 4 {
            return Ok(());
        }
        self.index += 4;
        Ok(())
    }

    fn starts_with(&self, token: &str) -> bool {
        self.text.as_bytes()[self.index..].starts_with(token.as_bytes())
    }

    fn skip_literal_value(&mut self) -> Result<(), DomainError> {
        let byte = self.peek()?;
        if byte == b'{' || byte == b'[' || byte == b'"' {
            return Ok(());
        }
        if self.starts_with("true") {
            self.index += 4;
        } else if self.starts_with("false") {
            self.index += 5;
        } else if self.starts_with("null") {
            self.index += 4;
        } else if self.starts_with("Infinity") {
            self.index += 8;
        } else if self.starts_with("NaN") {
            self.index += 3;
        } else if self.starts_with("-Infinity") {
            self.index += 9;
        } else {
            if byte == b'-' {
                self.index += 1;
            }
            while !self.done() && self.peek()?.is_ascii_digit() {
                self.index += 1;
            }
            if !self.done() && self.peek()? == b'.' {
                self.index += 1;
                while !self.done() && self.peek()?.is_ascii_digit() {
                    self.index += 1;
                }
            }
            if !self.done() && matches!(self.peek()?, b'e' | b'E') {
                self.index += 1;
                if !self.done() && matches!(self.peek()?, b'+' | b'-') {
                    self.index += 1;
                }
                while !self.done() && self.peek()?.is_ascii_digit() {
                    self.index += 1;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod bound_tests {
    use super::*;
    use crate::CancelReason;

    #[test]
    fn preadmission_preserves_parser_failure_messages() {
        let cancel = CancelToken::new();
        for text in [
            "",
            "\u{feff}",
            "{",
            "[",
            r#"{"a":1,}"#,
            "[1,]",
            r#"{"a":"\x"}"#,
            r#"{"a":"\uD800"}"#,
            r#"{"a":"\uabcd中\u"}"#,
            "1e",
            "NaNx",
            "{} []",
        ] {
            let stripped = text.strip_prefix('\u{feff}').unwrap_or(text);
            let mut parser = Parser {
                text: stripped,
                index: 0,
                cancel: &cancel,
                steps: 0,
            };
            let expected = (|| {
                parser.skip_ws()?;
                let value = parser.parse_value(0)?;
                parser.skip_ws()?;
                if !parser.done() {
                    return Err(parse_error(parser.index, "trailing content"));
                }
                Ok(value)
            })()
            .unwrap_err();
            let actual = parse_json(text).unwrap_err();
            assert_eq!(actual.code(), expected.code(), "{text}");
            assert_eq!(actual.message(), expected.message(), "{text}");
        }
        let deep = format!("{}0{}", "[".repeat(258), "]".repeat(258));
        assert_eq!(
            parse_json(&deep).unwrap_err().message(),
            parse_error(257, "nesting too deep").message()
        );
    }

    #[test]
    fn json_bound_exact_accepts_minimal_object() {
        let cancel = CancelToken::new();
        let text = "{\"a\":1}";
        let need = json_parse_payload_bound_bytes(text, &cancel).unwrap();
        let parsed = parse_json_budgeted(text, need, &cancel).unwrap();
        assert!(matches!(parsed.kind, JsonKind::Object(_)));
        assert_eq!(
            parse_json_budgeted(text, need.saturating_sub(1), &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
    }

    #[test]
    fn json_bound_nested_unknown_roundtrip_under_budget() {
        let cancel = CancelToken::new();
        let text = r#"{"schema_version":1,"extra":{"nested":true}}"#;
        let need = json_parse_payload_bound_bytes(text, &cancel).unwrap();
        let root = parse_json_budgeted(text, need, &cancel).unwrap();
        assert!(matches!(root.kind, JsonKind::Object(_)));
    }

    #[test]
    fn json_bound_cancel() {
        let cancel = CancelToken::new();
        assert!(cancel.request(CancelReason::User));
        let err = json_parse_payload_bound_bytes("{}", &cancel).unwrap_err();
        assert_eq!(err.code(), ErrorCode::Canceled);
    }

    #[test]
    fn parse_still_handles_bom_infinity_and_nan() {
        let text = "\u{feff}{\"x\":Infinity,\"y\":NaN}";
        let value = parse_json(text).unwrap();
        let JsonKind::Object(pairs) = value.kind else {
            panic!("object");
        };
        assert_eq!(pairs.len(), 2);
    }
}
