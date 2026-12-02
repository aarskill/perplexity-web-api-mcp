use crate::error::{Error, Result};
use crate::parse::parse_sse_event;
use crate::types::SearchEvent;
use serde_json::Value;
use bytes::{Bytes, BytesMut};
use futures_util::Stream;
use memchr::memmem;
use std::pin::Pin;
use std::sync::LazyLock;
use std::task::{Context, Poll};

const EVENT_MESSAGE_PREFIX: &[u8] = b"event: message\r\n";
const EVENT_END_OF_STREAM_PREFIX: &[u8] = b"event: end_of_stream\r\n";
const DATA_PREFIX: &[u8] = b"data: ";
const DELIMITER: &[u8] = b"\r\n\r\n";
static DELIMITER_FINDER: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(DELIMITER));

pin_project_lite::pin_project! {
    pub struct SseStream<S> {
        #[pin]
        inner: S,
        buffer: BytesMut,
        finished: bool,
    }
}

impl<S> SseStream<S>
where
    S: Stream<Item = std::result::Result<Bytes, rquest::Error>>,
{
    pub fn new(inner: S) -> Self {
        Self { inner, buffer: BytesMut::new(), finished: false }
    }
}

impl<S> Stream for SseStream<S>
where
    S: Stream<Item = std::result::Result<Bytes, rquest::Error>>,
{
    type Item = Result<SearchEvent>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut this = self.project();

        if *this.finished {
            return Poll::Ready(None);
        }

        loop {
            if let Some(event) = try_parse_event(this.buffer, this.finished) {
                return Poll::Ready(Some(event));
            }

            if *this.finished {
                return Poll::Ready(None);
            }

            match this.inner.as_mut().poll_next(cx) {
                Poll::Ready(Some(Ok(chunk))) => {
                    this.buffer.extend_from_slice(&chunk);
                }
                Poll::Ready(Some(Err(e))) => {
                    return Poll::Ready(Some(Err(Error::SearchRequest(e))));
                }
                Poll::Ready(None) => {
                    *this.finished = true;
                    if debug_raw() && !this.buffer.is_empty() {
                        eprintln!("[pplx-debug] stream ended with {} unparsed bytes", this.buffer.len());
                    }
                    if this.buffer.is_empty() {
                        return Poll::Ready(None);
                    }
                }
                Poll::Pending => {
                    return Poll::Pending;
                }
            }
        }
    }
}

#[allow(clippy::collapsible_if)]
fn try_parse_event(buffer: &mut BytesMut, finished: &mut bool) -> Option<Result<SearchEvent>> {
    if let Some(pos) = DELIMITER_FINDER.find(buffer) {
        let event_bytes = buffer.split_to(pos + DELIMITER.len());
        let event_data = &event_bytes[..pos];

        if debug_raw() {
            debug_log_frame(event_data);
        }

        // Check for end of stream event
        if event_data.starts_with(EVENT_END_OF_STREAM_PREFIX) {
            *finished = true;
            return None;
        }

        // Check for message event
        if event_data.starts_with(EVENT_MESSAGE_PREFIX) {
            let after_event = &event_data[EVENT_MESSAGE_PREFIX.len()..];
            if let Some(data_start) = memmem::find(after_event, DATA_PREFIX) {
                let json_bytes = &after_event[data_start + DATA_PREFIX.len()..];
                // Validate UTF-8 and parse
                return match std::str::from_utf8(json_bytes) {
                    Ok(json_str) => Some(parse_sse_event(json_str)),
                    Err(_) => Some(Err(Error::InvalidUtf8)),
                };
            }
        }
    }

    None
}

/// Opt-in debug mode, read at call time: `PERPLEXITY_DEBUG_RAW=1` (or `true`).
fn debug_raw() -> bool {
    matches!(std::env::var("PERPLEXITY_DEBUG_RAW").as_deref(), Ok("1" | "true"))
}

/// String values under these keys are enum-like (never user content) and are shown
/// verbatim when they look like a plain identifier or path. All other strings
/// become `<str>`.
const DEBUG_LITERAL_KEYS: &[&str] = &[
    "status",
    "op",
    "type",
    "variant",
    "message_mode",
    "final",
    "final_sse_message",
    "text_completed",
    "intended_usage",
    "field",
    "step_type",
    "widget_type",
    "answer_mode_type",
    "tool_name",
    "mode",
    "version",
    "path",
];

fn looks_like_id(s: &str) -> bool {
    s.len() >= 16 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Object keys: plain identifiers only (keys can carry ids; those become `<key>`).
fn is_safe_key(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 48
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && !looks_like_id(s)
}

/// Enum-like literal values: identifiers, dotted versions, structural paths.
fn is_safe_literal(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'/' | b'.'))
        && !looks_like_id(s)
}

/// Structural skeleton of a JSON value: key names, value types, array lengths and
/// allow-listed enum-like literals. No other string, number or id is ever emitted.
fn debug_skeleton(v: &Value, key: Option<&str>, depth: usize) -> Value {
    if depth > 12 {
        return Value::String("<deep>".into());
    }
    match v {
        Value::Null => Value::String("<null>".into()),
        Value::Bool(b) => Value::Bool(*b),
        Value::Number(_) => Value::String("<num>".into()),
        Value::String(s) => {
            if key.is_some_and(|k| DEBUG_LITERAL_KEYS.contains(&k)) && is_safe_literal(s) {
                Value::String(s.clone())
            } else {
                Value::String("<str>".into())
            }
        }
        Value::Array(a) => {
            let items: Vec<Value> =
                a.iter().take(3).map(|x| debug_skeleton(x, None, depth + 1)).collect();
            serde_json::json!({ "<arr_len>": a.len(), "<items>": items })
        }
        Value::Object(m) => Value::Object(
            m.iter()
                .map(|(k, x)| {
                    let name = if is_safe_key(k) { k.clone() } else { "<key>".to_string() };
                    (name, debug_skeleton(x, Some(k), depth + 1))
                })
                .collect(),
        ),
    }
}

/// Logs one SSE frame (event name + data skeleton) to stderr. Never logs values.
fn debug_log_frame(frame: &[u8]) {
    let text = String::from_utf8_lossy(frame);
    let mut name = String::from("<none>");
    let mut data: Option<&str> = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("event:") {
            let rest = rest.trim();
            name = if is_safe_key(rest) { rest.to_string() } else { "<other>".to_string() };
        } else if let Some(rest) = line.strip_prefix("data:") {
            data = Some(rest.trim_start());
        }
    }
    let body = match data {
        None => "<no-data>".to_string(),
        Some(d) => match serde_json::from_str::<Value>(d) {
            Ok(v) => debug_skeleton(&v, None, 0).to_string(),
            Err(_) => format!("<non-json bytes={}>", d.len()),
        },
    };
    let mut line = format!("[pplx-debug] event={name} {body}");
    line.truncate(6000);
    eprintln!("{line}");
}
