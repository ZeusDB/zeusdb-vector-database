//! The spans of the engine's log records, and the layer that writes both.
//!
//! A span is a value of its own, and each thread has a list of the spans that it
//! is inside of. No thread takes a lock for a span, or as it starts or ends. A
//! child can be forked at any moment. It makes spans at once, and its records
//! name the spans that were open at the fork as those of its parent do.

use std::cell::RefCell;
use std::fmt;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::Arc;
use std::{iter, mem, ptr, thread};
use tracing::field::{FieldSet, Value};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};
use tracing_subscriber::field::{MakeExt, RecordFields};
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::fmt::format::{self, FormatEvent, FormatFields, JsonFields, Writer};
use tracing_subscriber::fmt::{self as records, time::UtcTime, FmtContext, MakeWriter};
use tracing_subscriber::layer::{Context, Layer};
use tracing_subscriber::registry::{self, LookupSpan};

type Object = serde_json::Map<String, serde_json::Value>;

/// A span of the engine. Each handle of it is a reference to it, and so is its
/// place in the list of a thread that is inside of it.
pub(crate) struct Span {
    metadata: &'static Metadata<'static>,
    /// The span around it.
    parent: Option<Arc<Span>>,
    /// Its fields, as the records name them.
    fields: AtomicPtr<Fields>,
    /// The place in `LEVELS` of the level up to which a filter takes the records
    /// inside it.
    level: AtomicUsize,
}

/// The fields of a span as one text. A span that gets a field later has a new
/// text, and keeps each earlier one to its end, for a thread that reads it.
struct Fields {
    text: String,
    earlier: *mut Fields,
}

/// A span that a thread is inside of.
struct Inside {
    span: Arc<Span>,
    /// The level that the span had as the thread entered it.
    level: LevelFilter,
    /// Whether the thread was inside the span already.
    again: bool,
}

const LEVELS: [LevelFilter; 6] = [
    LevelFilter::OFF,
    LevelFilter::ERROR,
    LevelFilter::WARN,
    LevelFilter::INFO,
    LevelFilter::DEBUG,
    LevelFilter::TRACE,
];

thread_local! {
    /// The spans that this thread is inside of, the last one entered last.
    static ENTERED: RefCell<Vec<Inside>> = const { RefCell::new(Vec::new()) };
}

/// Give `call` the spans that this thread is inside of. At the end of a thread
/// there is no list any more, and the call gives the default.
fn entered<T: Default>(call: impl FnOnce(&mut Vec<Inside>) -> T) -> T {
    let list = ENTERED.try_with(|spans| call(&mut spans.borrow_mut()));
    list.unwrap_or_default()
}

impl Span {
    /// Where the span with `id` is, which `Spans::new_span` made the ID from.
    #[expect(clippy::cast_possible_truncation, reason = "an address in memory")]
    fn place(id: &Id) -> *const Self {
        ptr::with_exposed_provenance(id.into_u64() as usize)
    }

    /// The span with `id`.
    fn of(id: &Id) -> Arc<Self> {
        let span = Self::place(id);
        // SAFETY: a handle of the span or the list of this thread names the ID,
        // and each of them holds a reference.
        unsafe {
            Arc::increment_strong_count(span);
            Arc::from_raw(span)
        }
    }

    /// The span that a record of this thread is in.
    fn current() -> Option<Arc<Self>> {
        entered(|spans| {
            let last = spans.iter().rfind(|inside| !inside.again);
            last.map(|inside| inside.span.clone())
        })
    }

    /// The spans around this one and the span itself, the outermost first.
    fn path(&self) -> Vec<&Self> {
        let outwards = iter::successors(Some(self), |span| span.parent.as_deref());
        let mut path: Vec<_> = outwards.collect();
        path.reverse();
        path
    }

    /// The fields as one object of JSON whose last entry is the name of the span.
    fn object(&self) -> String {
        let fields = self.fields().strip_suffix('}').unwrap_or("{");
        let comma = if fields == "{" { "" } else { "," };
        let name = serde_json::Value::from(self.metadata.name());
        format!("{fields}{comma}\"name\":{name}}}")
    }

    fn fields(&self) -> &str {
        // SAFETY: the text was made by `set_fields`, and is there for as long as
        // the span.
        let fields = unsafe { self.fields.load(Ordering::Acquire).as_ref() };
        fields.map_or("", |fields| &fields.text)
    }

    /// Put the text that `next` makes from the present one in its place.
    fn set_fields(&self, next: impl Fn(&str) -> String) {
        let mut earlier = self.fields.load(Ordering::Acquire);
        loop {
            // SAFETY: as in `fields`.
            let present = unsafe { earlier.as_ref() }.map_or("", |fields| &fields.text);
            let text = next(present);
            let fields = Box::into_raw(Box::new(Fields { text, earlier }));
            let (taken, failed) = (Ordering::AcqRel, Ordering::Acquire);
            match self.fields.compare_exchange(earlier, fields, taken, failed) {
                Ok(_) => return,
                // SAFETY: no other thread has seen the text.
                Err(other) => {
                    drop(unsafe { Box::from_raw(fields) });
                    earlier = other;
                }
            }
        }
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        let mut fields = *self.fields.get_mut();
        while !fields.is_null() {
            // SAFETY: `set_fields` made each text with `Box::into_raw`, and no
            // thread reads one of a span that no reference names.
            fields = unsafe { Box::from_raw(fields) }.earlier;
        }
    }
}

/// The ID of the span that this thread is inside of.
pub(crate) fn current() -> Option<Id> {
    let place = Span::current().map(|span| Arc::as_ptr(&span).expose_provenance());
    place.map(|place| Id::from_u64(place as u64))
}

pub(crate) fn metadata(id: &Id) -> &'static Metadata<'static> {
    Span::of(id).metadata
}

/// Have the records inside the span with `id` taken up to `level`, and up to a
/// higher level that it has already. A thread that is inside the span goes by
/// the level that the span had before.
pub(crate) fn take_up_to(id: &Id, level: LevelFilter) {
    let place = LEVELS.iter().position(|other| *other == level);
    let span = Span::of(id);
    span.level
        .fetch_max(place.unwrap_or_default(), Ordering::Relaxed);
}

/// Whether this thread is inside a span whose records are taken at `level`.
pub(crate) fn taken_at(level: &Level) -> bool {
    entered(|spans| spans.iter().any(|inside| inside.level >= *level))
}

/// The subscriber that keeps the spans, below the filter and the layer that
/// writes the records.
///
/// It names no current span to `tracing`. `current` does, for the threads that go
/// on with a call.
pub(crate) struct Spans;

impl Subscriber for Spans {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, attrs: &Attributes<'_>) -> Id {
        let around = || attrs.is_contextual().then(Span::current).flatten();
        let span = Arc::new(Span {
            metadata: attrs.metadata(),
            parent: attrs.parent().map(Span::of).or_else(around),
            fields: AtomicPtr::default(),
            level: AtomicUsize::new(0),
        });
        Id::from_u64(Arc::into_raw(span).expose_provenance() as u64)
    }

    /// The layers above take the fields.
    fn record(&self, _: &Id, _: &Record<'_>) {}

    fn record_follows_from(&self, _: &Id, _: &Id) {}

    fn event(&self, _: &Event<'_>) {}

    fn enter(&self, id: &Id) {
        let span = Span::of(id);
        let level = LEVELS[span.level.load(Ordering::Relaxed)];
        entered(|spans| {
            let again = spans.iter().any(|inside| Arc::ptr_eq(&inside.span, &span));
            spans.push(Inside { span, level, again });
        });
    }

    fn exit(&self, id: &Id) {
        let span = Span::of(id);
        entered(|spans| {
            let is_it = |inside: &Inside| Arc::ptr_eq(&inside.span, &span);
            spans.iter().rposition(is_it).map(|at| spans.remove(at))
        });
    }

    fn clone_span(&self, id: &Id) -> Id {
        mem::forget(Span::of(id));
        id.clone()
    }

    /// No layer above asks for the end of a span, so none is told of it.
    fn try_close(&self, id: Id) -> bool {
        // SAFETY: `new_span` or `clone_span` left the reference of this handle.
        drop(unsafe { Arc::from_raw(Span::place(&id)) });
        false
    }
}

/// The layer of the library asks for the spans through this. `Format` adds them
/// to its records, so it finds none here.
impl<'a> LookupSpan<'a> for Spans {
    type Data = registry::Data<'a>;

    fn span_data(&'a self, _: &Id) -> Option<Self::Data> {
        None
    }
}

/// What a record looks like.
#[derive(Clone, Copy)]
pub(crate) enum Form {
    /// One object of JSON.
    Json,
    /// A line to read. A thread writes one more as it enters a span, and one as
    /// it leaves it.
    Human { colors: bool },
}

/// The layer above the filter, which writes each record to `writer`.
pub(crate) fn layer<S, W>(form: Form, writer: W) -> Box<dyn Layer<S> + Send + Sync>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    W: for<'a> MakeWriter<'a> + Send + Sync + 'static,
{
    let layer = records::layer().with_writer(writer);
    let library = format::format().with_timer(UtcTime::rfc_3339());
    match form {
        Form::Json => {
            let library = library.with_file(true).with_line_number(true).json();
            let library = library.with_current_span(false).with_span_list(false);
            let layer = layer
                .with_ansi(false)
                .event_format(Format { library, form });
            Box::new(Records { layer, form })
        }
        Form::Human { colors } => {
            let library = library.with_target(false).with_ansi(colors).compact();
            let layer = layer
                .with_ansi(colors)
                .event_format(Format { library, form });
            Box::new(Records { layer, form })
        }
    }
}

struct Records<L> {
    layer: L,
    form: Form,
}

impl<L> Records<L> {
    /// Write the record of a step of this thread into the span with `id` or out
    /// of it, where the form has one.
    fn step<S: Subscriber>(&self, id: &Id, step: &str, context: &Context<'_, S>)
    where
        L: Layer<S>,
    {
        if matches!(self.form, Form::Human { .. }) {
            let metadata = Span::of(id).metadata;
            let names = FieldSet::new(&["message"], metadata.callsite());
            for message in &names {
                let values = [(&message, Some(&step as &dyn Value))];
                let values = names.value_set(&values);
                let record = Event::new_child_of(id.clone(), metadata, &values);
                self.layer.on_event(&record, context.clone());
            }
        }
    }
}

impl<S: Subscriber, L: Layer<S>> Layer<S> for Records<L> {
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, _: Context<'_, S>) {
        Span::of(id).set_fields(|_| self.form.fields(attrs));
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, _: Context<'_, S>) {
        let span = Span::of(id);
        span.set_fields(|earlier| self.form.add(earlier, self.form.fields(values)));
    }

    fn on_event(&self, event: &Event<'_>, context: Context<'_, S>) {
        self.layer.on_event(event, context);
    }

    fn on_enter(&self, id: &Id, context: Context<'_, S>) {
        self.step(id, "enter", &context);
    }

    fn on_exit(&self, id: &Id, context: Context<'_, S>) {
        self.step(id, "exit", &context);
    }
}

impl Form {
    /// `fields` as the records inside a span name them, an object in JSON.
    fn fields(self, fields: impl RecordFields) -> String {
        let mut text = String::new();
        let writer = Writer::new(&mut text);
        let _ = match self {
            Form::Json => JsonFields::new().format_fields(writer, fields),
            Form::Human { .. } => {
                let [_, dim, italic, plain] = self.styles();
                let written = format::debug_fn(move |writer, field, value| {
                    write!(writer, "{italic}{field}{plain}{dim}={plain}{value:?}")
                });
                written.delimited(" ").format_fields(writer, fields)
            }
        };
        text
    }

    /// The fields in `earlier` with those in `later`, which replace the earlier
    /// ones in JSON and stand after them for a person.
    fn add(self, earlier: &str, later: String) -> String {
        if earlier.is_empty() {
            return later;
        }
        match self {
            Form::Json => {
                let read = |text| serde_json::from_str::<Object>(text).unwrap_or_default();
                let mut all = read(earlier);
                all.extend(read(&later));
                serde_json::Value::from(all).to_string()
            }
            Form::Human { .. } => format!("{earlier} {later}"),
        }
    }

    /// What makes the text after it bold, dim, italic and plain again.
    fn styles(self) -> [&'static str; 4] {
        match self {
            Form::Human { colors: true } => ["\x1b[1m", "\x1b[2m", "\x1b[3m", "\x1b[0m"],
            _ => [""; 4],
        }
    }
}

/// The format of the library, which finds no spans, with the spans of a record
/// added.
struct Format<F> {
    library: F,
    form: Form,
}

impl<S, N, F> FormatEvent<S, N> for Format<F>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
    F: FormatEvent<S, N>,
{
    fn format_event(
        &self,
        context: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let mut record = String::new();
        self.library
            .format_event(context, Writer::new(&mut record), event)?;
        let inside = Span::current();
        let span = event.parent().map(Span::of).or_else(|| inside.clone());
        if let Form::Json = self.form {
            // The spans and the thread are the last entries of the object.
            writer.write_str(record.strip_suffix("}\n").ok_or(fmt::Error)?)?;
            if let Some(span) = &span {
                let path = inside.as_deref().map(Span::path).unwrap_or_default();
                let all: Vec<_> = path.into_iter().map(Span::object).collect();
                let all = all.join(",");
                write!(writer, ",\"span\":{},\"spans\":[{all}]", span.object())?;
            }
            return writeln!(writer, ",\"threadId\":\"{:?}\"}}", thread::current().id());
        }
        // The names of the spans stand between the level and the message, and
        // their fields after the message.
        let path = span.as_deref().map(Span::path).unwrap_or_default();
        let [bold, dim, _, plain] = self.form.styles();
        let level = event.metadata().level().as_str();
        let start = record.find(level).ok_or(fmt::Error)? + level.len() + plain.len() + 1;
        let (start, message) = record.split_at_checked(start).ok_or(fmt::Error)?;
        let message = message.strip_suffix('\n').unwrap_or(message);
        writer.write_str(start)?;
        for span in &path {
            write!(writer, "{bold}{}{plain}:", span.metadata.name())?;
        }
        let space = if path.is_empty() { "" } else { " " };
        write!(writer, "{space}{message}")?;
        // A record made with `parent: None` has the names alone.
        let has_fields = |span: &&&Span| !event.is_root() && !span.fields().is_empty();
        for span in path.iter().filter(has_fields) {
            write!(writer, " {dim}{}{plain}", span.fields())?;
        }
        writeln!(writer)
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_types)]
pub(crate) mod tests {
    use super::*;
    use crate::log_filter::Filter;
    use std::io::{self, Write};
    use std::panic;
    use std::sync::mpsc::{channel, Sender};
    use std::sync::{Mutex, MutexGuard, PoisonError};
    use tracing::field::Empty;
    use tracing::subscriber::NoSubscriber;
    use tracing::{debug, error, error_span, info, info_span, trace, warn, Dispatch};
    use tracing_subscriber::fmt::format::FmtSpan;
    use tracing_subscriber::{layer::SubscriberExt, EnvFilter, Registry};
    use zeusdb_vector_core::{find_call_spans_with, CallSpan};

    /// Have no other test of the crate set a log up. `tracing` keeps one state
    /// for every setup of a process.
    pub(crate) fn alone() -> MutexGuard<'static, ()> {
        static ALONE: Mutex<()> = Mutex::new(());
        ALONE.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Run `call` with its records going to `on`.
    pub(crate) fn with_log<T>(on: impl Into<Dispatch>, call: impl FnOnce() -> T) -> T {
        let _alone = alone();
        let on = on.into();
        tracing::dispatcher::with_default(&on, call)
    }

    /// A writer that sends each record on.
    struct Lines(Sender<String>);

    impl Write for Lines {
        fn write(&mut self, record: &[u8]) -> io::Result<usize> {
            let _ = self.0.send(String::from_utf8_lossy(record).into_owned());
            Ok(record.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Run `call` in a thread of its own, which logs as this one does.
    fn in_a_thread(call: impl FnOnce() + Send + 'static) {
        let on = tracing::dispatcher::get_default(Clone::clone);
        let call = move || tracing::dispatcher::with_default(&on, call);
        thread::spawn(call).join().unwrap();
    }

    /// Log in and around spans, in one thread after another.
    fn calls() {
        let cause = io::Error::other("a \"quoted\" cause");
        info!(target: "zeusdb_vector_database::a", count = 3, "Before a span");
        let add = info_span!(target: "zeusdb_vector_database::a", "add", overwrite = true,
            rows = 4, offset = -4, space = "cosine", path = %"a b", rerank = None::<i64>);
        let entered = add.enter();
        for again in 0..2 {
            let again = (again == 1).then(|| add.enter());
            error!(target: "zeusdb_vector_database::a", error = %cause, "First\nand second");
            warn!(target: "other", ratio = 0.1, at = ?Some("x"), flag = false, "A \x1b[1m warning");
            debug!(target: "zeusdb_vector_database::a", rows = 9, operation = "named");
            trace!(target: "zeusdb_vector_database::b", "Deep");
            drop(again);
        }
        let save = error_span!(target: "zeusdb_vector_database::b", "save");
        let inside = save.enter();
        info!(target: "zeusdb_vector_database::b", "In two spans");
        add.in_scope(|| info!(target: "zeusdb_vector_database::b", "In the outer span again"));
        info!(target: "other", parent: &add, "Of the outer span");
        info!(target: "zeusdb_vector_database::b", parent: None, "Of no span");
        let root = error_span!(target: "zeusdb_vector_database::b", parent: None, "root", rows = 4);
        let child = error_span!(target: "other", parent: &add, "child", space = ?"l2");
        for span in [root, child] {
            // The last handle of the span is in the other thread.
            in_a_thread(move || {
                span.in_scope(|| debug!(target: "zeusdb_vector_database::a", "On"));
            });
        }
        for rows in 0..2 {
            let add = add.clone();
            in_a_thread(move || {
                add.in_scope(|| debug!(target: "zeusdb_vector_database::a", rows, "Shared"));
            });
        }
        drop(inside);
        drop(entered);
        later_fields();
        panics();
        info!(target: "zeusdb_vector_database::a", "After the spans");
    }

    /// Log in a span that gets its fields while a thread is inside it.
    fn later_fields() {
        let note = |step: &str| debug!(target: "zeusdb_vector_database::a", step, "Later fields");
        let train = info_span!(target: "zeusdb_vector_database::b", "train", size = 2,
            rows = Empty, offset = Empty, overwrite = Empty, space = Empty, path = Empty,
            ratio = Empty);
        let entered = train.enter();
        note("none yet");
        train.record("rows", 4).record("offset", -4_i64);
        train
            .record("overwrite", true)
            .record("space", "cosine \"two\"");
        note("as it was entered");
        train.in_scope(|| note("entered again"));
        train.record("space", "cosine").record("ratio", 0.1 + 0.2);
        train
            .record("path", tracing::field::display("a b"))
            .record("rerank", 3);
        drop(entered);
        train.in_scope(|| note("all"));
        // A span with no field at first.
        let empty = info_span!(target: "zeusdb_vector_database::b", "empty", rows = Empty);
        empty.in_scope(|| note("no field"));
        empty.record("rows", 4_u64);
        empty.in_scope(|| note("one field"));
        drop(empty);
        for ratio in [4.0, f64::NAN, f64::INFINITY, 0.3] {
            let span = info_span!(target: "zeusdb_vector_database::b", "ratio", ratio);
            span.in_scope(|| note("a fraction"));
        }
    }

    /// Log in a call that panics inside two spans, and after it.
    fn panics() {
        let call = || {
            let _outer = error_span!(target: "zeusdb_vector_database::a", "outer").entered();
            let _inner = error_span!(target: "other", "add", rows = 4).entered();
            debug!(target: "zeusdb_vector_database::a", "About to panic");
            // The hook of a panic writes no line for this one.
            panic::resume_unwind(Box::new("a panic"));
        };
        assert!(panic::catch_unwind(panic::AssertUnwindSafe(call)).is_err());
        debug!(target: "zeusdb_vector_database::a", "After a panic");
    }

    /// The records of `calls`, each without its time and its thread.
    fn records_of(subscriber: impl FnOnce(Sender<String>) -> Dispatch) -> Vec<String> {
        let (sender, lines) = channel();
        tracing::dispatcher::with_default(&subscriber(sender), calls);
        let plain = |line: String| {
            let start = line.find([' ', ',']).unwrap();
            let end = line.find("ThreadId(").unwrap_or(line.len());
            line[start..end].to_string()
        };
        lines.into_iter().map(plain).collect()
    }

    /// For each filter and form, the records are those that the library writes
    /// with the spans in its own store and its own filter.
    #[test]
    fn the_records_are_those_of_the_library() {
        let _alone = alone();
        for filter in [
            "off",
            "info",
            "trace",
            "zeusdb_vector_database=debug,other=error",
            "zeusdb_vector_database::a=trace,zeusdb_vector_database=warn",
            "[add]=debug",
            "[add]=warn,[add]=trace",
            "warn,zeusdb_vector_database::a[add]=trace",
            "error,other[add]=trace",
            "[add{rows}]=debug",
            "[{rows}]=debug",
            "info,[{rows}]=off",
            "info,zeusdb_vector_database[{rows}]=error",
            "[{rows=4}]=trace",
            "[{rows=5}]=trace",
            "[{rows=4.0}]=trace",
            "[{offset=-4}]=trace",
            "[{overwrite=true}]=debug,[save]=info",
            "[{overwrite=false}]=debug",
            "[{space=cosine}]=debug",
            "[{space=cos}]=debug",
            "[{space=sine}]=debug",
            "[{space=s}]=debug",
            "[{space=l2}]=debug",
            "[{space=cos.*}]=debug",
            "[{space=cos.*}]=debug,[add]=info",
            "[add{space=^cos[a-i]+ne$}]=trace",
            "[{space=c.s}]=debug",
            "[{space=cosine|l2}]=trace,warn",
            "[{space=(?i)COSINE}]=debug",
            "[{space=\"l[0-9]\"}]=debug",
            "[{space=[0-9]}]=debug",
            "[{space=.*}]=debug",
            "[{space=}]=debug",
            "[{space=euclid.*}]=debug,zeusdb_vector_database=info",
            "[{space=co(s}]=debug",
            "[{space=co(s}]=debug,[add]=info",
            "[{space=*}]=debug,[save]=info",
            "zeusdb_vector_database::a[add{space=cos.*}]=debug,other=off",
            "zeusdb_vector_database::b[{space=cos.*}]=debug,other=off",
            "[{path=a b}]=debug,warn",
            "[{path=b}]=debug",
            "[{rerank=3}]=debug",
            "[{rerank}]=debug",
            "[child]=trace,[root]=trace",
            "[train]=debug",
            "[train{rows}]=debug",
            "[train{rows=4}]=debug,warn",
            "[train{offset=-4}]=debug,[train{size=2}]=info",
            "[train{space=cosine}]=debug",
            "[train{space=two}]=debug,[train{space=two\"}]=debug",
            "[train{path=b}]=trace,[train{overwrite=true}]=info",
            "[{ratio=0.3}]=debug",
            "[{ratio=4.0}]=debug",
            "[{ratio=4}]=debug",
            "[{ratio=NaN}]=debug",
            "[{ratio=inf}]=debug",
            "[add]=trace,[add{rows=4}]=info",
            "[add]=trace,[add]=warn",
            "[train{rows=4}]=trace,[train{space=cosine}]=info",
            "zeusdb_vector_database=trace,[save]=info,zeusdb_vector_database=error",
            "[add]=off,[{rows=4}]=debug",
            "[outer]=debug",
            "[]=debug",
            "[]=debug,[save]=info",
            "[add]",
            "zeusdb_vector_database",
            "",
            ",,",
            "loud",
            "[add",
            "[add{rows=4]=debug,info",
            "loud=loud,[add]=debug",
        ] {
            // Beside a second setup, `tracing` asks a filter about each span and
            // record. Alone it asks some filters once for a place in the code.
            for (json, colors, setups) in [
                (true, false, 1),
                (true, false, 2),
                (false, false, 1),
                (false, true, 1),
            ] {
                let _second = (setups == 2).then(|| Dispatch::new(NoSubscriber::default()));
                let ours = records_of(|sender| {
                    let form = if json {
                        Form::Json
                    } else {
                        Form::Human { colors }
                    };
                    let writer = layer(form, move || Lines(sender.clone()));
                    Spans.with(Filter::new(filter)).with(writer).into()
                });
                let library = records_of(|sender| {
                    let writer = records::layer().with_writer(move || Lines(sender.clone()));
                    let writer = writer.with_timer(UtcTime::rfc_3339()).with_ansi(colors);
                    let registry = Registry::default().with(EnvFilter::new(filter));
                    if json {
                        let writer = writer.json().with_file(true).with_line_number(true);
                        registry.with(writer.with_thread_ids(true)).into()
                    } else {
                        let writer = writer.compact().with_target(false);
                        let steps = FmtSpan::ENTER | FmtSpan::EXIT;
                        registry.with(writer.with_span_events(steps)).into()
                    }
                });
                assert_eq!(ours, library, "{filter} {json} {colors} {setups}");
                assert!(filter != "trace" || ours.len() > 12, "{ours:?}");
            }
        }
    }

    /// The library's filter is asked about levels and targets alone.
    #[test]
    fn a_filter_that_names_a_span_or_a_field_is_decided_here() {
        for (filter, here) in [
            ("info", false),
            ("zeusdb_vector_database=debug,other=warn", false),
            ("[add", false),
            ("[add]=debug", true),
            ("[]=debug", true),
            ("warn,[{rows}]=debug", true),
            ("[{space=cos.*}]=debug", true),
            ("other[add{space=co=s}]=debug", true),
        ] {
            let filter_here = matches!(Filter::new(filter), Filter::Spans { .. });
            assert_eq!(filter_here, here, "{filter}");
        }
        for filter in ["[{space=co(s}]=debug", "[add]=loud", "[add", "[{}]=info"] {
            let library = EnvFilter::try_new(filter).unwrap_err();
            let ours = Filter::try_new(filter).err().unwrap();
            assert_eq!(ours.to_string(), library.to_string(), "{filter}");
        }
    }

    /// The space at the ends of a part is not read, whatever letters the part has.
    /// A filter of commas and spaces alone that has a space is refused.
    #[test]
    fn a_part_of_a_filter_is_read_without_the_space_around_it() {
        let _alone = alone();
        let records = |filter: Filter| {
            records_of(|sender| {
                let writer = layer(Form::Json, move || Lines(sender.clone()));
                Spans.with(filter).with(writer).into()
            })
        };
        for (spaced, filter) in [
            ("warn, info", "warn,info"),
            ("error , other=trace\t", "error,other=trace"),
            ("warn, [add]=debug", "warn,[add]=debug"),
            (
                " [add{space=cos.*}]=debug ,info,",
                "[add{space=cos.*}]=debug,info",
            ),
            (
                "warn, [{space=é|cosine}]=debug",
                "warn,[{space=é|cosine}]=debug",
            ),
            ("\u{3000}é=debug,\u{a0}[save]=info", "é=debug,[save]=info"),
        ] {
            let expected = records(Filter::new(filter));
            assert!(!expected.is_empty(), "{filter}");
            assert_eq!(records(Filter::new(spaced)), expected, "{spaced:?}");
            let tried = Filter::try_new(spaced).unwrap();
            assert_eq!(records(tried), expected, "{spaced:?}");
        }
        let info = records(Filter::new("info"));
        for refused in ["é=loud", "[{space=é(}]=debug", "é é[", "[é]é=debug"] {
            let spaced = format!("info, {refused}");
            assert!(Filter::try_new(&spaced).is_err(), "{spaced:?}");
            assert_eq!(records(Filter::new(&spaced)), info, "{spaced:?}");
        }
        for blank in [" ", " , \t", ", "] {
            assert!(Filter::try_new(blank).is_err(), "{blank:?}");
        }
    }

    /// A thread that goes on with a call is inside the innermost span of the call
    /// that the filter takes. That span ends with the call.
    #[test]
    fn a_call_hands_its_span_to_its_threads() {
        let (sender, lines) = channel();
        let writer = layer(Form::Json, move || Lines(sender.clone()));
        let on = Spans.with(Filter::new("info")).with(writer);
        find_call_spans_with(current);
        with_log(on, || {
            let log = || info!(target: "zeusdb_vector_database::a", "Goes on");
            let hand = |call: CallSpan| {
                in_a_thread(move || {
                    let inside = call.enter();
                    log();
                    drop(inside);
                    log();
                });
            };
            hand(CallSpan::here());
            let _outer = info_span!("outer").entered();
            let _not_taken = tracing::debug_span!("inner").entered();
            hand(CallSpan::here());
            let inner = info_span!("taken").entered();
            hand(CallSpan::here());
            let span = Span::current().unwrap();
            assert_eq!(Arc::strong_count(&span), 3);
            drop(inner);
            assert_eq!(Arc::strong_count(&span), 1);
        });
        let spans: Vec<Option<String>> = lines
            .iter()
            .map(|line| serde_json::from_str::<Object>(&line).unwrap())
            .map(|record| Some(record.get("span")?["name"].as_str()?.to_string()))
            .collect();
        let spans: Vec<_> = spans.iter().map(Option::as_deref).collect();
        assert_eq!(
            spans,
            [None, None, Some("outer"), None, Some("taken"), None]
        );
    }

    /// Each field that threads add to one span at the same time is in it.
    #[test]
    fn a_span_has_every_field_that_threads_add_at_once() {
        for form in [Form::Json, Form::Human { colors: false }] {
            let on = Spans.with(layer(form, io::sink));
            let make = || info_span!("shared", a = Empty, b = Empty, c = Empty, d = Empty);
            let span = with_log(on, make);
            thread::scope(|scope| {
                for name in ["a", "b", "c", "d"] {
                    let span = &span;
                    scope.spawn(move || {
                        for time in 0..200 {
                            span.record(name, time);
                        }
                    });
                }
            });
            let span = Span::of(&span.id().unwrap());
            let fields = span.fields();
            match form {
                Form::Json => assert_eq!(fields, r#"{"a":199,"b":199,"c":199,"d":199}"#),
                Form::Human { .. } => assert_eq!(fields.split(' ').count(), 800, "{fields}"),
            }
        }
    }

    /// A span is there for as long as a handle names it, a thread is inside it or
    /// a span inside it is there.
    #[test]
    fn a_span_ends_after_its_last_use() {
        let subscriber = Spans.with(layer(Form::Json, io::sink));
        find_call_spans_with(current);
        with_log(subscriber, || {
            let outer = info_span!("outer");
            let kept = Arc::downgrade(&Span::of(&outer.id().unwrap()));
            let inner = outer.in_scope(|| info_span!("inner"));
            let other = outer.clone();
            drop(outer);
            other.in_scope(|| assert!(Span::current().is_some()));
            drop(other);
            assert!(kept.upgrade().is_some());
            drop(inner);
            assert!(kept.upgrade().is_none());
            // The thread stays inside a span that has no handle.
            let entered = info_span!("entered");
            let kept = Arc::downgrade(&Span::of(&entered.id().unwrap()));
            mem::forget(entered.enter());
            drop(entered);
            drop(CallSpan::here());
            assert_eq!(kept.strong_count(), 1);
        });
    }
}
