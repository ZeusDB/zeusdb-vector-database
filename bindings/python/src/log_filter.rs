//! The log filter of the process.
//!
//! The filter of the library decides where the filter names levels and targets
//! alone, for which it takes no lock. A filter that names a span or a field is
//! decided here, and each span has the level that the filter gives it. A child
//! forked at any moment takes the records that its parent takes.

use matchers::Pattern;
use std::collections::BTreeMap;
use std::fmt::Debug;
use std::io::{self, Write};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::subscriber::Interest;
use tracing::{Metadata, Subscriber};
use tracing_subscriber::field::RecordFields;
use tracing_subscriber::filter::{Directive, LevelFilter, ParseError};
use tracing_subscriber::layer::Context;
use tracing_subscriber::{EnvFilter, Layer};

use crate::log_spans;

pub(crate) enum Filter {
    /// Levels and targets alone.
    Levels(Box<EnvFilter>),
    /// At least one part that names a span or a field.
    Spans {
        /// The parts, each ahead of those that say less.
        parts: Vec<Part>,
        /// The highest level of the parts that name a span or a field, with
        /// those that a later part has the place of.
        most: LevelFilter,
        max_level: Option<LevelFilter>,
    },
}

/// One part of a filter, such as `target[span{field=value}]=level`.
pub(crate) struct Part {
    target: String,
    span: Option<String>,
    field: Option<String>,
    value: Option<Wanted>,
    level: LevelFilter,
}

/// The value that a part names for a field.
enum Wanted {
    Bool(bool),
    Unsigned(u64),
    Signed(i64),
    Fraction(f64),
    /// The pattern that a text has to match.
    Text(Box<Pattern>),
}

impl Filter {
    /// The filter in `text`, without each part that does not parse. A line on
    /// stderr names each of those, where stderr takes it.
    pub(crate) fn new(text: &str) -> Self {
        let text = trimmed(text);
        let parses = |part: &&str| {
            let refused = part.parse::<Directive>().err();
            if let Some(cause) = &refused {
                let _ = writeln!(io::stderr(), "ignoring `{part}`: {cause}");
            }
            refused.is_none()
        };
        let parts = text.split(',').filter(|part| !part.is_empty());
        let text = parts.filter(parses).collect::<Vec<_>>().join(",");
        Self::of(EnvFilter::new(&text), &text)
    }

    pub(crate) fn try_new(text: &str) -> Result<Self, ParseError> {
        let text = trimmed(text);
        Ok(Self::of(EnvFilter::try_new(&text)?, &text))
    }

    fn of(library: EnvFilter, text: &str) -> Self {
        let mut parts: BTreeMap<Directive, Part> = BTreeMap::new();
        let mut most = LevelFilter::OFF;
        for directive in text.split(',').filter_map(|part| part.parse().ok()) {
            // Two parts that differ in their level alone have one place in the
            // order, and the later of them holds.
            if let Some(part) = Part::read(&directive) {
                if part.follows() {
                    most = most.max(part.level);
                }
                parts.insert(directive, part);
            }
        }
        let parts: Vec<Part> = parts.into_values().collect();
        if !parts.iter().any(Part::follows) {
            return Self::Levels(Box::new(library));
        }
        Self::Spans {
            parts,
            most,
            max_level: library.max_level_hint(),
        }
    }

    /// Give the span with `id` the level of the parts that name it with the
    /// values in `fields`.
    fn see(&self, id: &Id, metadata: &Metadata<'_>, fields: &impl RecordFields) {
        if let Self::Spans { parts, .. } = self {
            let named = parts.iter().filter(|part| {
                part.follows() && part.names_kind(metadata) && part.has_value(fields)
            });
            if let Some(level) = named.map(|part| part.level).max() {
                log_spans::take_up_to(id, level);
            }
        }
    }
}

impl<S: Subscriber> Layer<S> for Filter {
    fn register_callsite(&self, metadata: &'static Metadata<'static>) -> Interest {
        match self {
            Self::Levels(library) => Layer::<S>::register_callsite(library, metadata),
            Self::Spans { parts, .. } if follow(parts, metadata) || take(parts, metadata) => {
                Interest::always()
            }
            Self::Spans { .. } => Interest::sometimes(),
        }
    }

    fn max_level_hint(&self) -> Option<LevelFilter> {
        match self {
            Self::Levels(library) => EnvFilter::max_level_hint(library),
            Self::Spans { max_level, .. } => *max_level,
        }
    }

    fn enabled(&self, metadata: &Metadata<'_>, context: Context<'_, S>) -> bool {
        match self {
            Self::Levels(library) => EnvFilter::enabled(library, metadata, context),
            Self::Spans { parts, most, .. } => {
                let level = metadata.level();
                let inside = || log_spans::taken_at(level) || follow(parts, metadata);
                most >= level && inside() || take(parts, metadata)
            }
        }
    }

    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, _: Context<'_, S>) {
        self.see(id, attrs.metadata(), attrs);
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, _: Context<'_, S>) {
        self.see(id, log_spans::metadata(id), values);
    }
}

/// The filter in `text` with no space at either end of a part. A text that holds
/// spaces and commas alone stays as it is.
fn trimmed(text: &str) -> String {
    let parts: Vec<&str> = text.split(',').map(str::trim).collect();
    if parts.iter().all(|part| part.is_empty()) {
        return text.to_string();
    }
    parts.join(",")
}

/// Whether one of `parts` names the span of `metadata`, whatever its values are.
fn follow(parts: &[Part], metadata: &Metadata<'_>) -> bool {
    let names = |part: &Part| part.follows() && part.names_kind(metadata);
    metadata.is_span() && parts.iter().any(names)
}

/// Whether `parts` take a record or a span wherever it is made. The first part
/// that names it decides.
fn take(parts: &[Part], metadata: &Metadata<'_>) -> bool {
    let decides = parts.iter().find(|part| {
        let everywhere = part.span.is_none() && part.value.is_none();
        let field = !metadata.is_event() || part.names_field(metadata);
        everywhere && metadata.target().starts_with(&part.target) && field
    });
    decides.is_some_and(|part| part.level >= *metadata.level())
}

impl Part {
    /// The part that `directive` is, read from the text that the library writes
    /// for it.
    fn read(directive: &Directive) -> Option<Self> {
        let written = directive.to_string();
        let (names, level) = written.rsplit_once('=').unwrap_or(("", &written));
        let (target, inside) = match names.split_once('[') {
            Some((target, inside)) => (target, Some(inside.strip_suffix(']')?)),
            None => (names, None),
        };
        let (span, field) = match inside.and_then(|inside| inside.split_once('{')) {
            Some((span, field)) => (Some(span).filter(|span| !span.is_empty()), Some(field)),
            None => (inside, None),
        };
        let field = field.map(|field| field.strip_suffix('}').unwrap_or(field));
        let (field, value) = match field.and_then(|field| field.split_once('=')) {
            Some((field, value)) => {
                // The library writes the fraction 4.0 as the whole number 4.
                let is_exact = written.parse().ok().as_ref() == Some(directive);
                (Some(field), Some(Wanted::read(value, is_exact)?))
            }
            None => (field, None),
        };
        Some(Self {
            target: target.to_string(),
            span: span.map(str::to_string),
            field: field.map(str::to_string),
            value,
            level: level.parse().ok()?,
        })
    }

    /// Whether the part names a span or a field.
    fn follows(&self) -> bool {
        self.span.is_some() || self.field.is_some()
    }

    fn names_field(&self, metadata: &Metadata<'_>) -> bool {
        let field = self.field.as_ref();
        field.is_none_or(|field| metadata.fields().field(field).is_some())
    }

    /// Whether the part names the spans that `metadata` describes.
    fn names_kind(&self, metadata: &Metadata<'_>) -> bool {
        let span = self.span.as_ref();
        metadata.target().starts_with(&self.target)
            && span.is_none_or(|span| span == metadata.name())
            && self.names_field(metadata)
    }

    /// Whether `fields` have the value that the part names, if it names one.
    fn has_value(&self, fields: &impl RecordFields) -> bool {
        let mut value = Value {
            part: self,
            is_wanted: self.value.is_none(),
        };
        fields.record(&mut value);
        value.is_wanted
    }
}

impl Wanted {
    /// The value in `text`, which is a fraction where it is a number and not
    /// `is_exact`.
    fn read(text: &str, is_exact: bool) -> Option<Self> {
        let whole = |text: &str| {
            let unsigned = text.parse().map(Self::Unsigned);
            unsigned.or_else(|_| text.parse().map(Self::Signed)).ok()
        };
        let fraction = || text.parse().map(Self::Fraction).ok();
        let pattern = || text.parse().map(Box::new).map(Self::Text).ok();
        if let Ok(value) = text.parse() {
            return Some(Self::Bool(value));
        }
        let whole = is_exact.then(|| whole(text)).flatten();
        whole.or_else(fraction).or_else(pattern)
    }
}

/// Finds out whether the fields of a span have the value that a part names.
struct Value<'a> {
    part: &'a Part,
    is_wanted: bool,
}

impl Value<'_> {
    fn see(&mut self, field: &Field, is_wanted: impl FnOnce(&Wanted) -> bool) {
        if self.part.field.as_deref() == Some(field.name()) {
            self.is_wanted |= self.part.value.as_ref().is_some_and(is_wanted);
        }
    }
}

impl Visit for Value<'_> {
    fn record_bool(&mut self, field: &Field, value: bool) {
        self.see(
            field,
            |wanted| matches!(wanted, Wanted::Bool(wanted) if *wanted == value),
        );
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.see(
            field,
            |wanted| matches!(wanted, Wanted::Unsigned(wanted) if *wanted == value),
        );
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.see(field, |wanted| match wanted {
            Wanted::Signed(wanted) => *wanted == value,
            Wanted::Unsigned(wanted) => i64::try_from(*wanted) == Ok(value),
            _ => false,
        });
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        self.see(field, |wanted| match wanted {
            Wanted::Fraction(wanted) if wanted.is_nan() => value.is_nan(),
            Wanted::Fraction(wanted) => (value - wanted).abs() < f64::EPSILON,
            _ => false,
        });
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.see(
            field,
            |wanted| matches!(wanted, Wanted::Text(pattern) if pattern.matches(&value)),
        );
    }

    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        self.see(
            field,
            |wanted| matches!(wanted, Wanted::Text(pattern) if pattern.debug_matches(&value)),
        );
    }
}
