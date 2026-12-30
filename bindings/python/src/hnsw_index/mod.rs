//! The Python surface of the index: the `#[pyclass]` that wraps a
//! `Collection`, the one `#[pymethods]` block, and `AddResult`.
//!
//! # What lives here and what does not
//!
//! Every method here does four things and nothing else: it parses its
//! arguments into owned Rust, it calls one operation on the collection
//! through `Collection::run`, and it converts what comes back, with the
//! interpreter lock released around any call that may wait for an engine
//! guard or does more than a constant amount of work. A cheap read of a guard
//! or two keeps the lock while every guard it takes is free, and releases it
//! to wait where a writer holds one; see `HNSWIndex::cheap`. The collection
//! and every operation on it are in `zeusdb_vector_hnsw`, which names nothing
//! of Python, so what is left here is the Python-facing contract, being the
//! signatures, the docstrings and the exception classes.
//!
//! # A panic inside the engine
//!
//! Every method and property makes its call through `Collection::run`, so a
//! panic inside the engine stops the index and raises `RuntimeError`, and
//! every later call on the index raises the same, naming the call that
//! stopped it. No panic reaches PyO3's boundary, where it would raise
//! `PanicException`, which `except Exception` does not catch. Index creation
//! and a load have no index to stop and go through `run_without_index`.
//! The `#[pymethods]` block cannot be split: PyO3 accepts a second one only
//! under its `multiple-pymethods` feature, which would add a dependency this
//! crate does not take.
//!
//! | module | what it covers |
//! |---|---|
//! | `construct` | reading a declaration, its quantization mapping and its sparse space, and the neighbour selection warning |
//! | `input` | turning Python input into records and query vectors |
//! | `query` | reading a query over one or more arms, and writing its page and its plan |
//!
//! # Why the module keeps its name
//!
//! The module path is the target of every log record an entry point emits,
//! and `zeusdb_vector_database::hnsw_index` is what a filter directive
//! matches. Every `LOG_TARGET` in the index crate's `collection` module is
//! that target or one under it, so a record carrying one falls under that
//! target as an entry point's record does.
//!
//! # Interior mutability
//!
//! The wrapper holds the collection by value and every method takes `&self`.
//! `rebuild`, `compact` and `clear` replace the whole graph, and they do so
//! through `&self` by swapping guarded fields under the mutation lock, so
//! nothing here needs `&mut` and PyO3's exclusive borrow is never taken. That
//! is what lets a search run while a write is in flight.

mod construct;
mod input;
mod query;

use crate::conversion::{
    batch_hits_to_python, count, count_if_given, hits_to_python, python_dict_to_value_map,
    value_map_to_python, Items, Real32,
};
use crate::durability::parse_durability;
use crate::interpreter::{release, wait};
use crate::{first_use, PyEngineError};
use input::{Parsed, SparseInput};
use numpy::{PyArray1, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use query::{page_to_python, plan_to_python};
use std::collections::{BTreeMap, HashMap};
use std::mem::ManuallyDrop;
use std::time::Instant;
use tracing::{debug, error, instrument, trace};
use zeusdb_vector_core::{compile_filter, Error};
use zeusdb_vector_hnsw::{
    run_without_index, Added, Collection, IdentityRecord, ParsedRecord, QuantizationScheme,
    QueryHits, Recovery, SparseHalf,
};

/// The result of one ``add()``, which tells what the index stored.
///
/// Check ``is_success()`` after every call, and read ``errors`` for the
/// records to correct and add again. The attributes are read-only.
// The Python form of `Added`, whose `inserted` gives both
// `total_inserted` and `ids`.
#[derive(Debug, Clone)]
#[pyclass(module = "zeusdb_vector_database")]
pub struct AddResult {
    /// int: The number of records that the call stored.
    #[pyo3(get)]
    pub total_inserted: usize,
    /// int: The number of records that the call did not store.
    #[pyo3(get)]
    pub total_errors: usize,
    /// list[str]: One message for each record that the call did not store. It
    /// names the ID of the record, or, where the record has none, its
    /// position in the list, batch, or array, counted from 0.
    #[pyo3(get)]
    pub errors: Vec<String>,
    /// tuple[int, int]: The number of records in the call, and the ``dim`` of
    /// the index.
    #[pyo3(get)]
    pub vector_shape: Option<(usize, usize)>,

    /// list[str]: The ID of each stored record, in the order of the call,
    /// with the IDs that the index generated.
    #[pyo3(get)]
    pub ids: Vec<String>,
}

impl From<Added> for AddResult {
    fn from(added: Added) -> Self {
        AddResult {
            total_inserted: added.inserted.len(),
            total_errors: added.total_errors,
            errors: added.errors,
            vector_shape: added.vector_shape,
            ids: added.inserted,
        }
    }
}

#[pymethods]
impl AddResult {
    // The two counts and the shape, the shape as Python writes the value
    // `vector_shape` holds: `(rows, dim)`, or `None`.
    fn __repr__(&self) -> String {
        let shape = match self.vector_shape {
            Some((rows, dim)) => format!("({}, {})", rows, dim),
            None => "None".to_string(),
        };
        format!(
            "AddResult(inserted={}, errors={}, shape={})",
            self.total_inserted, self.total_errors, shape
        )
    }

    // Raise `TypeError`, for `pickle` and for `copy`.
    fn __reduce__(slf: &Bound<'_, Self>) -> PyResult<()> {
        Err(not_pickled(slf))
    }

    /// Return whether the call stored every record.
    ///
    /// Returns:
    ///     bool: ``True`` where ``errors`` is empty.
    pub fn is_success(&self) -> bool {
        self.total_errors == 0
    }

    /// Return both counts in one line of text.
    ///
    /// Returns:
    ///     str: The line, such as ``"2 inserted, 1 errors"``.
    // The text is ASCII, which every code page of a Windows console prints.
    pub fn summary(&self) -> String {
        format!(
            "{} inserted, {} errors",
            self.total_inserted, self.total_errors
        )
    }
}

/// The error for an object that `pickle` and `copy` cannot take, in the words
/// that Python has for one.
fn not_pickled(object: &Bound<'_, PyAny>) -> PyErr {
    match object.get_type().fully_qualified_name() {
        Ok(name) => {
            PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!("cannot pickle '{name}' object"))
        }
        Err(error) => error,
    }
}

/// An index of records, which ``create()`` and ``load()`` return.
///
/// Each record is a vector with an ID and metadata. ``len(index)`` is the
/// number of records, and ``id in index`` tells whether the index holds
/// a record with that ID. The properties are read-only.
///
/// Several threads can search an index while another one changes it.
// No method takes `&mut self`, with which PyO3 refuses a call while
// another thread is inside one. `Collection` guards its own fields, and
// documents the order of its locks. `recovery` is `None` on an index that
// `create()` made.
#[pyclass(module = "zeusdb_vector_database")]
pub struct HNSWIndex {
    inner: ManuallyDrop<Collection>,
    recovery: Option<Recovery>,
}

/// The collection drops with the interpreter released. Its drop waits for the
/// thread that syncs the journal.
impl Drop for HNSWIndex {
    fn drop(&mut self) {
        // SAFETY: nothing uses the collection after this.
        let inner = unsafe { ManuallyDrop::take(&mut self.inner) };
        wait(|| {
            #[cfg(feature = "test-support")]
            crate::test_support::pause_here("drop");
            drop(inner);
        });
    }
}

/// `error` with the value the caller gave where it refuses a dense arm's
/// value that is not finite, for its words to name. Any other error is
/// returned as it is.
fn arm_value_given(mut error: Error, arms: &Bound<PyAny>) -> Error {
    if let Error::SearchVectorNotFinite { index, given, .. } = &mut error {
        *given = input::refused_arm_value(arms, *index);
    }
    error
}

/// The queries a `search` call carries: one vector, processed for the space,
/// or a batch of them.
enum Queries {
    One(Vec<f32>),
    Batch(Vec<Vec<f32>>),
}

/// What a `search` call's queries returned, one page or one page a query.
enum Pages {
    One(QueryHits),
    Batch(Vec<QueryHits>),
}
/// Make an index, for ``VectorDatabase.create()``.
// The rules of a valid index are held here, whether or not `create()`
// holds them as well. `create()` alone refuses an unknown key of
// `quantization_config`.
//
// The argument list is the Python signature, one value per keyword.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(name = "_create_hnsw_index")]
#[pyo3(signature = (dim, space, m, ef_construction, expected_size, quantization_config = None, indexed_fields = None, sparse = None))]
pub fn create_hnsw_index(
    py: Python<'_>,
    dim: i64,
    space: String,
    m: i64,
    ef_construction: i64,
    expected_size: i64,
    quantization_config: Option<&Bound<PyDict>>,
    indexed_fields: Option<Vec<String>>,
    sparse: Option<&Bound<PyDict>>,
) -> Result<HNSWIndex, PyEngineError> {
    run_without_index("create()", || {
        construct::build(
            py,
            count(dim, "dim")?,
            space,
            count(m, "m")?,
            count(ef_construction, "ef_construction")?,
            count(expected_size, "expected_size")?,
            quantization_config,
            indexed_fields.unwrap_or_default(),
            sparse,
        )
    })
}
impl HNSWIndex {
    /// Wrap a collection the index crate built.
    pub(crate) fn wrap(inner: Collection) -> Self {
        HNSWIndex {
            inner: ManuallyDrop::new(inner),
            recovery: None,
        }
    }

    /// Wrap a collection a load built, with what the load did.
    pub(crate) fn wrap_loaded(inner: Collection, recovery: Recovery) -> Self {
        HNSWIndex {
            inner: ManuallyDrop::new(inner),
            recovery: Some(recovery),
        }
    }

    // ------------------------------------------------------------------
    // The four ways a method calls the collection. Every method and every
    // property makes its call through `held`, `released` or `cheap`, so that
    // call is made through `Collection::run`: a stopped index refuses it
    // before it runs, and a panic inside it stops the index and raises
    // `RuntimeError` rather than crossing into Python. `peek` reads a log
    // field outside `Collection::run`, and gives `None` on a stopped index.
    // ------------------------------------------------------------------

    /// `call` through the rule a panic keeps, with the interpreter held. For
    /// a call that takes no engine guard, and for a body that reads Python
    /// objects around a call it makes with the interpreter released.
    fn held<T>(
        &self,
        operation: &'static str,
        call: impl FnOnce(&Collection) -> Result<T, PyEngineError>,
    ) -> Result<T, PyEngineError> {
        self.inner.run(operation, || call(&self.inner))
    }

    /// `call` through the rule a panic keeps, with the interpreter released.
    /// For a call that does more than a constant amount of work, or that may
    /// wait for the mutation guard or for a writer's storage guard.
    fn released<T: Send>(
        &self,
        py: Python<'_>,
        operation: &'static str,
        call: impl FnOnce(&Collection) -> Result<T, Error> + Send,
    ) -> Result<T, PyEngineError> {
        let inner = &self.inner;
        run_released!(py, inner, operation, call(inner))
    }

    /// A read of an engine guard or two through the rule a panic keeps, with
    /// the interpreter held where `now` finds every guard free, and with it
    /// released for `wait` where a writer holds one or a panic poisoned one.
    /// A cheap call so pays no hand-off of the interpreter when nothing is
    /// writing, and never waits for a writer with the interpreter held.
    fn cheap<T: Send>(
        &self,
        py: Python<'_>,
        operation: &'static str,
        now: impl FnOnce(&Collection) -> Option<T>,
        wait: impl FnOnce(&Collection) -> T + Send,
    ) -> Result<T, PyEngineError> {
        let inner = &self.inner;
        if let Some(value) = inner.run(operation, || Ok::<_, Error>(now(inner)))? {
            return Ok(value);
        }
        run_released!(py, inner, operation, Ok::<_, Error>(wait(inner)))
    }

    /// What `read` gives where the index is not stopped and every guard it
    /// takes is free now, and `None` otherwise. For a log field, which is
    /// read with the interpreter held before a method's body runs, so it
    /// neither waits nor meets a poisoned guard, and records nothing in
    /// either case.
    fn peek<T>(&self, read: impl FnOnce(&Collection) -> Option<T>) -> Option<T> {
        if self.inner.is_stopped() {
            None
        } else {
            read(&self.inner)
        }
    }

    /// Remove every record `filter` selects and report how many went, for
    /// `delete` and `remove_where`, each of which calls it under its own name.
    fn remove_matching(
        py: Python<'_>,
        inner: &Collection,
        filter: &Bound<PyDict>,
    ) -> Result<usize, PyEngineError> {
        let conditions = compile_filter(&python_dict_to_value_map(filter)?)?;
        Ok(release(py, || inner.remove_where(&conditions))?)
    }

    /// An identity as `identity` and `backup` return it.
    fn identity_dict(py: Python<'_>, record: &IdentityRecord) -> PyResult<Py<PyAny>> {
        let hex = |id: u128| format!("{:032x}", id);
        let identity = &record.identity;
        let dict = PyDict::new(py);
        dict.set_item("collection_id", hex(identity.collection_id))?;
        dict.set_item("generation", identity.generation)?;
        dict.set_item("snapshot", identity.snapshot.map(hex))?;
        dict.set_item("parent", identity.parent.map(hex))?;
        dict.set_item("saved_at", record.saved_at.as_deref())?;
        dict.set_item("sequence", record.sequence)?;
        Ok(dict.into())
    }

    /// What a load did, as `recovery` returns it.
    fn recovery_dict(py: Python<'_>, recovery: &Recovery) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        dict.set_item("format_version", &recovery.format_version)?;
        dict.set_item("journaled", recovery.journaled)?;
        dict.set_item("checkpoint_sequence", recovery.checkpoint_sequence)?;
        dict.set_item("first_sequence", recovery.first_sequence)?;
        dict.set_item("records_in_journal", recovery.records_in_journal)?;
        dict.set_item("replayed", recovery.replayed)?;
        dict.set_item("withdrawn", recovery.withdrawn)?;
        dict.set_item("skipped", recovery.skipped)?;
        dict.set_item("segments", recovery.segments)?;
        let damage = match &recovery.damage {
            Some(damage) => {
                let entry = PyDict::new(py);
                entry.set_item("kind", damage.kind)?;
                entry.set_item("segment", &damage.segment)?;
                entry.set_item("at", damage.at)?;
                entry.set_item("sequence", damage.sequence)?;
                entry.set_item("detail", damage.detail.as_deref())?;
                Some(entry)
            }
            None => None,
        };
        dict.set_item("damage", damage)?;
        dict.set_item("restored_from_aside", recovery.restored_from_aside)?;
        dict.set_item("graph_rebuilt", recovery.graph_rebuilt)?;
        dict.set_item("upgraded_from", recovery.upgraded_from.as_deref())?;
        dict.set_item(
            "checkpoint_taken",
            recovery.checkpoint_taken.map(|taken| taken.name()),
        )?;
        dict.set_item("read_only", recovery.read_only.is_some())?;
        dict.set_item("read_only_reason", recovery.read_only.as_deref())?;
        let repair = match &recovery.repair {
            Some(repair) => {
                let entry = PyDict::new(py);
                entry.set_item("kept_through", repair.kept_through)?;
                entry.set_item("discarded_from", repair.discarded_from)?;
                entry.set_item("records_discarded", repair.records_discarded)?;
                entry.set_item("bytes_discarded", repair.bytes_discarded)?;
                entry.set_item(
                    "quarantine",
                    repair
                        .quarantine
                        .as_ref()
                        .map(|path| path.display().to_string()),
                )?;
                Some(entry)
            }
            None => None,
        };
        dict.set_item("repair", repair)?;
        let replaced = PyList::empty(py);
        for value in recovery.replaced() {
            let entry = PyDict::new(py);
            entry.set_item("file", &value.file)?;
            entry.set_item("field", &value.field)?;
            entry.set_item("recorded", &value.recorded)?;
            entry.set_item("taken", &value.taken)?;
            entry.set_item("detail", &value.detail)?;
            replaced.append(entry)?;
        }
        dict.set_item("replaced", replaced)?;
        Ok(dict.into())
    }

    /// The shape rule for a 2-D query array
    ///
    /// Shared by the `f32` and `f64` batch arms because a query is wrong in the
    /// same way whatever it is made of. The messages are worded to match the
    /// list arm below them: an empty batch is refused in the same words, and a
    /// row of the wrong width says "dimension mismatch" rather than describing
    /// a shape, because that is what a caller who passed a list would read.
    fn validate_batch_array_shape(shape: &[usize], dim: usize) -> Result<(), Error> {
        // The array can change while a record is written.
        let shape = shape.to_vec();
        if shape.len() != 2 {
            error!(
                operation = "search",
                error = "shape_mismatch",
                expected_shape = format!("(N, {})", dim),
                actual_shape = format!("{:?}", shape),
                "NumPy array shape mismatch"
            );
            return Err(Error::BatchArrayShape { dim, shape });
        }

        if shape[0] == 0 {
            error!(
                operation = "search",
                error = "empty_batch",
                "Batch cannot be empty"
            );
            return Err(Error::BatchEmpty);
        }

        if shape[1] != dim {
            error!(
                operation = "search",
                error = "dimension_mismatch",
                expected = dim,
                actual = shape[1],
                "NumPy batch row width does not match the index"
            );
            return Err(Error::SearchVectorDimension {
                expected: dim,
                got: shape[1],
            });
        }

        Ok(())
    }
}
#[pymethods]
impl HNSWIndex {
    /// Return the settings and the memory of the quantization.
    ///
    /// Returns:
    ///     dict or None: ``None`` without a ``quantization_config``, or a
    ///     ``dict`` with these keys:
    ///
    ///     - ``type`` (str): ``"pq"`` or ``"int8"``.
    ///     - ``training_size`` (int): The number of records that train the
    ///       index.
    ///     - ``is_trained`` (bool): ``True`` after training.
    ///     - ``compression_ratio`` (float): The size of a vector over the size
    ///       of its code.
    ///     - ``memory_mb`` (float): The memory of the codebook, or of the
    ///       scales, in megabytes.
    ///     - ``scale`` (str): With ``"int8"``, how the scales are fitted.
    ///     - ``subvectors`` (int): With ``"pq"``, the number of groups that a
    ///       vector splits into.
    ///     - ``bits`` (int): With ``"pq"``, from 1 to 8. The codebook holds
    ///       2^bits patterns for each group.
    ///     - ``total_centroids`` (int): With ``"pq"``, the number of patterns
    ///       in the codebook.
    ///     - ``sdc_memory_mb`` and ``centroid_norm_memory_mb`` (float): With
    ///       ``"pq"``, the memory of the two tables that training computes
    ///       from the codebook, in megabytes.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> config = {"type": "int8"}
    ///     >>> index = vdb.create(
    ///     ...     "hnsw", dim=4, space="l2", quantization_config=config
    ///     ... )
    ///     >>> info = index.get_quantization_info()
    ///     >>> info["type"], info["is_trained"], info["compression_ratio"]
    ///     ('int8', False, 4.0)
    pub fn get_quantization_info(
        &self,
        py: Python<'_>,
    ) -> Result<Option<Py<PyAny>>, PyEngineError> {
        let report = self.cheap(
            py,
            "get_quantization_info()",
            Collection::try_quantization_report,
            Collection::quantization_report,
        )?;
        let Some(report) = report else {
            return Ok(None);
        };
        let dict = PyDict::new(py);
        dict.set_item("type", report.scheme.type_name())?;
        match &report.scheme {
            QuantizationScheme::Pq { subvectors, bits } => {
                dict.set_item("subvectors", *subvectors)?;
                dict.set_item("bits", *bits)?;
            }
            QuantizationScheme::Int8 { scale } => {
                dict.set_item("scale", scale.name())?;
            }
        }
        dict.set_item("training_size", report.training_size)?;

        if let Some(max_training) = report.max_training_vectors {
            dict.set_item("max_training_vectors", max_training)?;
        }

        if let Some(quantizer) = report.quantizer {
            dict.set_item("is_trained", quantizer.is_trained)?;
            dict.set_item("memory_mb", quantizer.memory_mb)?;
            if let Some(total_centroids) = quantizer.total_centroids {
                dict.set_item("total_centroids", total_centroids)?;
            }
            if let Some(sdc_memory_mb) = quantizer.sdc_memory_mb {
                dict.set_item("sdc_memory_mb", sdc_memory_mb)?;
            }
            if let Some(norm_memory_mb) = quantizer.centroid_norm_memory_mb {
                dict.set_item("centroid_norm_memory_mb", norm_memory_mb)?;
            }
            dict.set_item("compression_ratio", quantizer.compression_ratio)?;
        }

        Ok(Some(dict.into()))
    }

    /// Return whether the index has a ``quantization_config``.
    ///
    /// Returns:
    ///     bool: ``True`` for an index with one, before training as well.
    pub fn has_quantization(&self) -> Result<bool, PyEngineError> {
        self.held("has_quantization()", |inner| Ok(inner.has_quantization()))
    }

    /// Return the number of records, as ``len(index)`` does.
    ///
    /// Returns:
    ///     int: The number of records in the index.
    pub fn get_vector_count(&self, py: Python<'_>) -> Result<usize, PyEngineError> {
        self.cheap(
            py,
            "get_vector_count()",
            Collection::try_vector_count,
            Collection::vector_count,
        )
    }

    /// Return the distance metric, as the ``space`` property does.
    ///
    /// Returns:
    ///     str: ``"cosine"``, ``"l2"``, ``"l1"``, or ``"dot"``.
    pub fn get_space(&self) -> Result<String, PyEngineError> {
        self.held("get_space()", |inner| Ok(inner.metric().to_string()))
    }

    /// Rebuild the graph of a quantized index from its codes.
    ///
    /// ``add()`` does this by itself when it trains the index. To reclaim
    /// memory, call ``compact()``. To change a setting, call ``rebuild()``.
    /// Searches run while the call works, and changes wait until it returns.
    ///
    /// Returns:
    ///     bool: ``True``, or ``False`` if the index has not trained, or is a
    ///     ``"pq"`` index without records.
    ///
    /// Raises:
    ///     RuntimeError: If ``load()`` opened the index read-only, or the disk
    ///         refuses a write to the journal. The index stays as it was. If
    ///         the directory is read-only for the process, save the index into
    ///         another one, and load that. After a refused write, call
    ///         ``checkpoint()``, and make the call again.
    #[instrument(level = "info", skip(self, py), fields(
        vector_count = self.peek(Collection::try_vector_count),
        has_quantization = self.peek(|inner| Some(inner.has_quantization()))
    ), err)]
    pub fn rebuild_with_quantization(&self, py: Python<'_>) -> Result<bool, PyEngineError> {
        // The whole rebuild runs with the interpreter lock released, the mutation
        // guard included. Waiting for another writer while holding the lock would
        // stall every Python thread in the process for the length of that writer,
        // which is the failure `add` releasing the lock would otherwise create.
        self.released(py, "rebuild_with_quantization()", |inner| {
            inner.rebuild_with_quantization()
        })
    }

    /// Return whether the index searches by the codes of its vectors.
    ///
    /// Returns:
    ///     bool: ``True`` from the end of training on.
    pub fn is_quantized(&self, py: Python<'_>) -> Result<bool, PyEngineError> {
        self.cheap(
            py,
            "is_quantized()",
            Collection::try_is_quantized,
            Collection::is_quantized,
        )
    }

    /// Return whether the index has trained.
    ///
    /// Returns:
    ///     bool: ``True`` after training. While ``add()`` trains the index,
    ///     another thread reads ``True`` here before ``is_quantized()``
    ///     returns it.
    pub fn can_use_quantization(&self, py: Python<'_>) -> Result<bool, PyEngineError> {
        self.cheap(
            py,
            "can_use_quantization()",
            Collection::try_can_use_quantization,
            Collection::can_use_quantization,
        )
    }

    /// Add records, or replace the records that have the same IDs.
    ///
    /// ``add()`` stores each valid record, and puts a message for each of the
    /// others in ``errors``. Check ``is_success()`` after every call, so that
    /// you can correct those records and add them again. For what makes a
    /// record valid, see
    /// https://docs.zeusdb.com/en/latest/vector_database/usage/add.html.
    ///
    /// If ``load()`` opened the index read-only, or the disk refuses a write
    /// to the journal, ``errors`` names each valid record that the index did
    /// not take, with a ``RuntimeError``. If the directory is read-only for
    /// the process, save the index into another one, and load that. After a
    /// refused write, call ``checkpoint()``, and add those records again.
    ///
    /// Args:
    ///     data (dict, list, or numpy.ndarray): The records, in one of these
    ///         forms:
    ///
    ///         - A record, as a ``dict``. ``values`` or ``vector`` holds the
    ///           vector, a list or a one-dimensional array of ``dim``
    ///           numbers. ``id``, a ``str``, and ``metadata``, a ``dict``,
    ///           are optional. For a sparse space, add ``text``, a ``str``,
    ///           or ``sparse``, as ``{"dims": [...], "values": [...]}``.
    ///         - A list of records, or of vectors.
    ///         - A two-dimensional array of ``float32`` or ``float64``, with
    ///           one vector in each row. An array of another ``dtype`` counts
    ///           as one record, so convert it with ``astype("float32")``.
    ///         - A batch, as a ``dict`` of lists with one entry for each
    ///           record. ``embeddings`` or ``vectors`` holds the vectors, as
    ///           a list or as such an array. ``ids``, ``metadatas``, and
    ///           ``texts`` or ``sparse`` are optional, and hold ``None``
    ///           where a record has no entry.
    ///
    ///         The index generates an ID, such as ``vec_1``, for a record
    ///         without one.
    ///     overwrite (bool, optional): ``True`` replaces the whole record
    ///         that the index holds under an ID, metadata included.
    ///         ``False`` keeps that record, and names the ID in ``errors``.
    ///         Defaults to ``True``.
    ///
    /// Returns:
    ///     AddResult: The ``ids`` of the stored records, the counts
    ///     ``total_inserted`` and ``total_errors``, and ``errors``, with one
    ///     message for each of the other records.
    ///
    /// Raises:
    ///     TypeError: If ``data`` or an item of a list is a ``str``, a
    ///         number, a set, or an iterator. Also if an item of a list is
    ///         ``None``, or a field of a batch has another type.
    ///     ValueError: If ``data`` is ``None`` or a ``dict`` without a key
    ///         for vectors, the lists of a batch differ in length, or the
    ///         rows of an array are not ``dim`` values wide.
    ///
    /// Warns:
    ///     UserWarning: If a ``dict`` holds a key that ``add()`` does not
    ///         read. The data under it is not stored, and the message names
    ///         the keys to use.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> result = index.add([
    ///     ...     {"id": "a", "values": [0.1, 0.2], "metadata": {"n": 1}},
    ///     ...     {"id": "b", "values": [0.3]},
    ///     ... ])
    ///     >>> result.is_success(), result.ids
    ///     (False, ['a'])
    ///     >>> result.errors
    ///     ['Vector b: Vector dimension mismatch: expected 2, got 1']
    #[pyo3(signature = (data, overwrite = true))]
    #[instrument(level = "info", skip(self, data), fields(
        overwrite = overwrite,
        has_quantization = self.peek(|inner| Some(inner.has_quantization())),
        is_quantized = self.peek(Collection::try_is_quantized)
    ), err)]
    pub fn add(&self, data: Bound<PyAny>, overwrite: bool) -> Result<AddResult, PyEngineError> {
        self.held("add()", |inner| {
            // Input validation
            if data.is_none() {
                error!(
                    operation = "add_vectors",
                    error = "data_is_none",
                    "Data cannot be None"
                );
                return Err(
                    PyErr::new::<pyo3::exceptions::PyValueError, _>("Data cannot be None").into(),
                );
            }

            // Use error-collecting parsing
            let (parsed, mut errors, unread) = self.parse_input_data(&data)?;

            // Before a text is tokenized, an id is generated or a record is
            // stored, so a caller that turns warnings into errors has stored
            // nothing when this one raises.
            unread.warn(data.py())?;

            // Each record's sparse half, with the lock held and no guard
            // taken. A text is tokenized, and a tokenizer that fails on a
            // record is that record's error. So is a supplied vector on a
            // space with a text layer, whose term ids are the dictionary's to
            // issue, and a vector that breaks a rule the insert holds it to
            // that the collection's declaration settles; see
            // `Collection::screen_sparse_record`. Whether the space has a
            // text layer is read once per call, with no guard taken. A record
            // given no id takes a generated id once it has passed, so a
            // record refused here takes none and is named as parsing names it.
            let takes_text_alone = inner.takes_text();
            let mut records: Vec<ParsedRecord> = Vec::with_capacity(parsed.len());
            let mut generated: Vec<bool> = Vec::with_capacity(parsed.len());
            for Parsed {
                name,
                vector,
                metadata,
                sparse,
                generated: id_generated,
            } in parsed
            {
                let sparse = match sparse {
                    SparseInput::None => None,
                    SparseInput::Vector(vector) => {
                        let screened = if takes_text_alone {
                            // The vector's own rules first, as the engine
                            // applies them, so a malformed vector reads the
                            // same message on either kind of space, and then
                            // the space's.
                            vector
                                .as_ref()
                                .validate_bounded()
                                .and(Err(Error::SparseVectorOnTextSpace))
                        } else {
                            inner.screen_sparse_record(vector.as_ref())
                        };
                        if let Err(refused) = screened {
                            errors.push(format!(
                                "Vector {}: {}: {}",
                                name,
                                refused.exception().name(),
                                refused
                            ));
                            continue;
                        }
                        Some(SparseHalf::Vector(vector))
                    }
                    SparseInput::Text(text) => match inner.tokenize(&text) {
                        Ok(terms) => Some(SparseHalf::Terms(terms)),
                        Err(e) => {
                            errors.push(format!(
                                "Vector {}: {}: {}",
                                name,
                                e.exception().name(),
                                e
                            ));
                            continue;
                        }
                    },
                };
                let id = if id_generated {
                    inner.generate_id()
                } else {
                    name
                };
                records.push(ParsedRecord {
                    id,
                    vector,
                    sparse,
                    metadata,
                });
                generated.push(id_generated);
            }

            // Parsing and tokenizing are the whole of what reads Python objects,
            // and both are done. Everything below works on owned Rust, so the
            // interning and the insertion run with the interpreter lock
            // released. The mutation guard is taken inside that region rather
            // than above it, so a caller waiting for another writer waits
            // without the lock. Holding it while waiting would stall every
            // Python thread in the process for the length of the writer ahead.
            //
            // `Collection::add_generated_records` carries the proof that nothing
            // inside touches Python. A record's terms travel as strings and are
            // counted into ids there, under the mutation guard, so nothing this
            // thread holds across the boundary is an id the dictionary issued.
            let py = data.py();
            let added: Added = release(py, || {
                inner.add_generated_records(records, generated, errors, overwrite)
            });

            Ok(AddResult::from(added))
        })
    }

    /// Return the records collected toward training, as a percentage.
    ///
    /// Returns:
    ///     float: From 0.0 to 100.0. It is 100.0 after training, and 0.0
    ///     without a ``quantization_config``.
    pub fn get_training_progress(&self, py: Python<'_>) -> Result<f32, PyEngineError> {
        self.cheap(
            py,
            "get_training_progress()",
            Collection::try_training_progress,
            Collection::training_progress,
        )
    }

    /// Return the number of records to add before the index trains.
    ///
    /// Returns:
    ///     int: The number of records. It is 0 after training, and without a
    ///     ``quantization_config``.
    pub fn training_vectors_needed(&self, py: Python<'_>) -> Result<usize, PyEngineError> {
        self.cheap(
            py,
            "training_vectors_needed()",
            Collection::try_training_vectors_needed,
            Collection::training_vectors_needed,
        )
    }

    /// Return whether the index has collected its training records.
    ///
    /// Returns:
    ///     bool: ``True`` from the record that reaches ``training_size`` on.
    ///     ``False`` without a ``quantization_config``.
    pub fn is_training_ready(&self) -> Result<bool, PyEngineError> {
        self.held("is_training_ready()", |inner| Ok(inner.is_training_ready()))
    }

    /// Return what the index searches by, full-precision vectors or codes.
    ///
    /// For the ``storage_mode`` of the ``quantization_config``, call
    /// ``get_stats()``.
    ///
    /// Returns:
    ///     str: One of these values:
    ///
    ///     - ``"raw_only"``: Full-precision vectors, in an index without a
    ///       ``quantization_config``.
    ///     - ``"raw_collecting_for_training"``: Full-precision vectors, before
    ///       training.
    ///     - ``"raw_ready_for_training"``, and then
    ///       ``"raw_trained_not_rebuilt"``: Full-precision vectors, which
    ///       another thread searches while ``add()`` trains the index.
    ///     - ``"quantized_active"``: Codes, after training.
    pub fn get_storage_mode(&self, py: Python<'_>) -> Result<String, PyEngineError> {
        self.cheap(
            py,
            "get_storage_mode()",
            Collection::try_storage_mode,
            Collection::storage_mode,
        )
    }

    /// Find the records nearest to a query vector.
    ///
    /// Pass several queries at once to get a list of hits for each. To search
    /// text or sparse vectors, or to combine searches, call ``query()``. For
    /// more on searching, see
    /// https://docs.zeusdb.com/en/latest/vector_database/usage/search.html.
    ///
    /// Args:
    ///     vector (list or numpy.ndarray): The query, as a list or a
    ///         one-dimensional array of ``dim`` numbers. For several queries,
    ///         pass a list of such vectors, or a two-dimensional array.
    ///     filter (dict, optional): Searches the records whose metadata
    ///         matches it, such as ``{"lang": "en", "year": {"gte": 2024}}``.
    ///         For the operators, see
    ///         https://docs.zeusdb.com/en/latest/vector_database/metadata_filtering.html.
    ///         Defaults to ``None``, which searches every record, as an empty
    ///         ``dict`` does.
    ///     top_k (int, optional): The most hits to return for a query, from 0
    ///         to 65,536. Defaults to ``10``.
    ///     ef_search (int, optional): The number of candidates that the search
    ///         explores in the graph, from 0 to 131,072. A higher value finds
    ///         more of the nearest records, and takes more time. A value below
    ///         ``top_k`` counts as ``top_k``. Defaults to twice ``top_k``, and
    ///         to at least 100 under ``"cosine"`` and ``"dot"``, or 150 under
    ///         ``"l2"`` and ``"l1"``.
    ///     return_vector (bool, optional): ``True`` adds the stored vector to
    ///         each hit, as ``vector``. Defaults to ``False``.
    ///     rerank (int, optional): For an index with the ``storage_mode``
    ///         ``"quantized_with_raw"``, how many candidates to rank by their
    ///         full-precision vectors, as a multiple of ``top_k``, 0 or more.
    ///         ``0`` ranks ``top_k`` candidates by their codes. Defaults to
    ///         ``None``, which lets the index choose the number.
    ///
    /// Returns:
    ///     list[dict] or list[list[dict]]: The hits, nearest first. With
    ///     several queries, one such list for each, in their order. A hit has
    ///     these keys:
    ///
    ///     - ``id`` (str): The ID of the record.
    ///     - ``score`` (float): The distance from the query. A lower score is
    ///       nearer.
    ///     - ``metadata`` (dict): The metadata of the record.
    ///     - ``vector`` (list[float]): The stored vector, with
    ///       ``return_vector=True``, as in ``get_records()``.
    ///
    /// Raises:
    ///     OverflowError: If an integer argument does not fit in 64 bits.
    ///     TypeError: If an argument has another type, an array has a dtype
    ///         other than integer or floating, or ``filter`` holds a value of
    ///         a type that metadata does not take, such as a ``datetime``.
    ///     ValueError: If ``vector`` is empty, is not ``dim`` values wide, or
    ///         holds NaN, infinity, or a number that is too large, an integer
    ///         is outside its range, or ``filter`` holds an unknown operator,
    ///         or a value that its operator does not take.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2, space="l2")
    ///     >>> result = index.add([
    ///     ...     {"id": "a", "values": [1.0, 0.0], "metadata": {"n": 1}},
    ///     ...     {"id": "b", "values": [3.0, 0.0], "metadata": {"n": 2}},
    ///     ... ])
    ///     >>> index.search([1.0, 0.0], top_k=1)
    ///     [{'id': 'a', 'score': 0.0, 'metadata': {'n': 1}}]
    ///     >>> index.search([1.0, 0.0], filter={"n": {"gte": 2}})
    ///     [{'id': 'b', 'score': 2.0, 'metadata': {'n': 2}}]
    // The argument list is the Python signature, so it is not free to be
    // bundled the way the internal batch paths bundle theirs.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (vector, filter=None, top_k=10, ef_search=None, return_vector=false, rerank=None))]
    #[instrument(level = "debug", skip(self, py, vector, filter), fields(
        top_k = top_k,
        ef_search = ef_search,
        return_vector = return_vector,
        rerank = rerank,
        is_quantized = self.peek(Collection::try_is_quantized)
    ), err)]
    pub fn search(
        &self,
        py: Python<'_>,
        vector: Bound<PyAny>,
        filter: Option<&Bound<PyDict>>,
        top_k: i64,
        ef_search: Option<i64>,
        return_vector: bool,
        rerank: Option<i64>,
    ) -> Result<Py<PyAny>, PyEngineError> {
        self.held("search()", |inner| {
            let start_time = Instant::now();
            let top_k = count(top_k, "top_k")?;
            let ef_search = count_if_given(ef_search, "ef_search")?;
            let rerank = count_if_given(rerank, "rerank")?;

            // The two bounds, refused before anything else is read and with no
            // guard taken. The parameters are resolved once, inside the
            // released region below, since the rerank plan reads the graph's
            // guard on a trained quantized index. See `search_params`.
            Collection::check_search_bounds(top_k, ef_search)?;

            // Compiled once per search, however many queries the call carries, and
            // before any record is examined. Rejecting an unrecognised operator or a
            // malformed group per record would make the error depend on the data,
            // because a record that lacks the field never reaches the operator at
            // all. What comes back cannot fail against any record, which is why the
            // traversal predicate has no error channel.
            let filter_conditions = filter
                .map(python_dict_to_value_map)
                .transpose()?
                .as_ref()
                .map(compile_filter)
                .transpose()?;
            let dim = inner.dim();

            // Detect batch vs single query with comprehensive input support.
            //
            // # Why `cast` runs before `extract`
            //
            // `extract::<Items<Items<Real32>>>` succeeds on a 2-D NumPy array, because an
            // array satisfies the sequence protocol and each row satisfies it in
            // turn. Tried first, it would claim exactly the input the arm below it
            // reads out of the array's buffer, and read it one Python float at a
            // time.
            //
            // `Rows::of` is a type check rather than a conversion attempt, so it
            // cannot claim an input that is not a two dimensional array of
            // `float32` or `float64`, and it is safe above `extract` in a way
            // `extract` is not above it. `add` reads a batch through it as well.
            //
            // It takes `float64` as well as `float32`. NumPy's default dtype is
            // `f64`, so `np.random.rand(32, 1536)` is the common shape rather than
            // an unusual one, and read through `extract` it would be read one
            // Python float at a time. The narrowing is the same rounding
            // `extract::<f32>` performs per element, so the values are identical.
            // It takes either byte order, reading a copy in the machine's order
            // of an array in the other, so such a batch is refused and read as
            // one in the machine's order is.
            first_use::numpy(py)?;
            let queries = if let Some(rows) = input::Rows::of(&vector)? {
                // Format: NumPy 2-D array (N, dims), read by rows, in place
                // where it is C-ordered, aligned and in the machine's byte
                // order; see `input::Rows`.
                Self::validate_batch_array_shape(rows.shape(), dim)?;

                let batch: Vec<Vec<f32>> = rows.flat(dim)?.chunks(dim).map(<[f32]>::to_vec).collect();
                match rows {
                    input::Rows::F32(_) => debug!(
                        operation = "batch_search_numpy",
                        batch_size = batch.len(),
                        "Starting NumPy batch search"
                    ),
                    input::Rows::F64(_) => debug!(
                        operation = "batch_search_numpy",
                        batch_size = batch.len(),
                        dtype = "f64",
                        "Starting NumPy batch search"
                    ),
                }
                Queries::Batch(batch)
            } else if let Some(refused) = input::unreal_query(&vector) {
                // An array of a dtype that does not hold real numbers, as the
                // query, the batch or a vector of a batch, is refused before
                // any value is read; see `input::unreal_query`.
                return Err(refused.into());
            } else if let Ok(list_vec) = vector.extract::<Items<Items<Real32>>>().map(Real32::rows) {
                // Format: List of vectors [[0.1, 0.2], [0.3, 0.4]]

                // An empty list, tuple or one dimensional array extracts as a
                // batch of none, and is an empty query. A two dimensional array
                // with no rows of another dtype is an empty batch, as one of
                // `f32` or `f64` is above.
                if list_vec.is_empty() {
                    let batch_of_none = vector
                        .cast::<PyUntypedArray>()
                        .is_ok_and(|array| array.ndim() == 2);
                    if batch_of_none {
                        error!(
                            operation = "search",
                            error = "empty_batch",
                            "Batch cannot be empty"
                        );
                        return Err(Error::BatchEmpty.into());
                    }
                    error!(
                        operation = "search",
                        error = "empty_vector",
                        "Search vector cannot be empty"
                    );
                    return Err(Error::SearchVectorEmpty.into());
                }

                // Check for empty vectors within the batch
                for (i, vec) in list_vec.iter().enumerate() {
                    if vec.is_empty() {
                        error!(
                            operation = "search",
                            error = "empty_vector_in_batch",
                            vector_index = i,
                            "Vector in batch cannot be empty"
                        );
                        return Err(Error::BatchVectorEmpty { position: i }.into());
                    }
                }

                debug!(
                    operation = "batch_search",
                    batch_size = list_vec.len(),
                    "Starting batch search"
                );
                Queries::Batch(list_vec)
            } else {
                // Single vector path, with NumPy 1D support.
                //
                // `cast` runs before `extract` here as on the batch path, and the
                // `f64` arm is here for the same reason: without it a `float64`
                // query, which is what NumPy hands back by default, would be read
                // one Python float at a time.
                #[expect(clippy::cast_possible_truncation, reason = "a value narrowed to the f32 the index stores, not an offset, a count, an index or an id")]
                let query_vector = if let Ok(array1d) = vector.cast::<PyArray1<f32>>() {
                    input::c_ordered(array1d)?.as_slice()?.to_vec()
                } else if let Ok(array1d) = vector.cast::<PyArray1<f64>>() {
                    input::c_ordered(array1d)?
                        .as_slice()?
                        .iter()
                        .map(|&value| value as f32)
                        .collect()
                } else {
                    let read = vector.extract::<Items<Real32>>();
                    Real32::values(read.map_err(|error| input::refused_query(error, &vector))?)
                };

                // The width and value checks, then the processing every stored
                // vector had. See `Collection::validate_query`.
                let processed_query = inner
                    .validate_query(query_vector)
                    .map_err(|error| input::with_given(error, &vector))?;

                trace!(
                    operation = "single_search",
                    query_dim = processed_query.len(),
                    "Starting single vector search"
                );
                Queries::One(processed_query)
            };

            let pages = detach_paused!(py, "search()", || -> Result<Pages, Error> {
                let params = inner.search_params(top_k, ef_search, return_vector, rerank)?;
                Ok(match &queries {
                    Queries::One(query) => {
                        Pages::One(inner.search_one(query, filter_conditions.as_ref(), params)?)
                    }
                    Queries::Batch(batch) => Pages::Batch(inner.search_batch(
                        batch,
                        filter_conditions.as_ref(),
                        params,
                    )?),
                })
            })
            .map_err(|error| input::with_given(error, &vector))?;
            // The hits of every page, counted before the pages become Python
            // objects.
            let results_count: usize = match &pages {
                Pages::One(hits) => hits.len(),
                Pages::Batch(batches) => batches.iter().map(QueryHits::len).sum(),
            };
            let result: Py<PyAny> = match pages {
                Pages::One(hits) => PyList::new(py, hits_to_python(hits, py)?)?.into(),
                Pages::Batch(batches) => {
                    PyList::new(py, batch_hits_to_python(batches, py)?)?.into()
                }
            };

            let duration_ms = start_time.elapsed().as_millis();

            debug!(
                operation = "search_complete",
                results_count = results_count,
                duration_ms = duration_ms,
                "Search completed"
            );

            Ok(result)
        })
    }

    /// Search by vector, text, or sparse vector, alone or combined.
    ///
    /// Each arm is one search. ``query()`` ranks each arm by itself, and fuses
    /// the ranks of several arms into one score. To search text or sparse
    /// vectors, declare a sparse space with the ``sparse`` argument of
    /// ``create()``. For more on these searches, see
    /// https://docs.zeusdb.com/en/latest/vector_database/sparse_and_hybrid_search.html.
    ///
    /// Args:
    ///     arms (list[dict]): From 1 to 8 arms. Each one holds a query, as
    ///         ``vector``, ``text``, or ``sparse``, and any of the other keys:
    ///
    ///         - ``vector`` (list or numpy.ndarray): One query, as in
    ///           ``search()``.
    ///         - ``ef_search`` (int): With ``vector``, as in ``search()``.
    ///           ``fetch`` takes the place of ``top_k``.
    ///         - ``rerank`` (int): With ``vector``, as in ``search()``.
    ///           ``fetch`` takes the place of ``top_k``.
    ///         - ``text`` (str): A text, for a sparse space with a
    ///           ``tokenizer``.
    ///         - ``sparse`` (dict): A sparse vector, for a sparse space
    ///           without a ``tokenizer``, as
    ///           ``{"dims": [...], "values": [...]}``. The ``dims`` are in
    ///           increasing order.
    ///         - ``idf`` (str): With ``text`` or ``sparse``, where ``"bm25"``
    ///           counts the rarity of a term. ``"corpus"`` counts over the
    ///           records that the filter admits, and ``"global"`` over every
    ///           record. Defaults to ``"corpus"``.
    ///
    ///     filter (dict, optional): Searches the records whose metadata
    ///         matches it, as in ``search()``. Defaults to ``None``, which
    ///         searches every record.
    ///     top_k (int, optional): The most hits to return, from 0 to 65,536.
    ///         Defaults to ``10``.
    ///     fetch (int, optional): The number of candidates that each arm gives
    ///         the fusion, from 0 to 65,536. Keep it at ``top_k`` or above.
    ///         Defaults to ``top_k`` for one arm, and for several to five
    ///         times ``top_k``, up to 65,536.
    ///     fusion (str or dict, optional): ``"rrf"`` adds up
    ///         ``1 / (k + rank)`` over the arms that found a record.
    ///         ``{"type": "rrf", "k": 60.0}`` sets ``k``, 0 or more, and shows
    ///         its default. Defaults to ``None``, which takes ``"rrf"``.
    ///
    /// Returns:
    ///     list[dict]: The hits, best match first. A hit has these keys:
    ///
    ///     - ``id`` (str): The ID of the record.
    ///     - ``score`` (float): With several arms, the fused score, highest
    ///       first. With one arm, the score of that arm, which is a distance
    ///       for ``vector``, lowest first, and a similarity for ``text`` and
    ///       ``sparse``, highest first.
    ///     - ``metadata`` (dict): The metadata of the record.
    ///     - ``contributions`` (list[dict]): For each arm that found the
    ///       record, its position in ``arms`` as ``arm``, from 0, and the
    ///       ``rank``, from 1, and the ``score`` that it gave the record.
    ///
    /// Raises:
    ///     OverflowError: If an integer argument does not fit in 64 bits.
    ///     TypeError: If an argument or a key of an arm has another type, or
    ///         ``filter`` holds a value of a type that metadata does not take,
    ///         such as a ``datetime``.
    ///     ValueError: If a number is outside its range, an arm or ``fusion``
    ///         holds an unknown key or a wrong value, an arm holds no query or
    ///         several, the index has no space for a query, or ``filter``
    ///         holds an unknown operator, or a value that its operator does
    ///         not take.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create(
    ///     ...     "hnsw", dim=2, sparse={"tokenizer": "simple"}
    ///     ... )
    ///     >>> result = index.add({
    ///     ...     "ids": ["a", "b"],
    ///     ...     "embeddings": [[0.1, 0.9], [0.2, 0.8]],
    ///     ...     "texts": ["Reset a password", "Pay an invoice"],
    ///     ... })
    ///     >>> arms = [{"vector": [0.1, 0.9]}, {"text": "invoice"}]
    ///     >>> hits = index.query(arms)
    ///     >>> [(hit["id"], round(hit["score"], 4)) for hit in hits]
    ///     [('b', 0.0325), ('a', 0.0164)]
    ///     >>> [(c["arm"], c["rank"]) for c in hits[0]["contributions"]]
    ///     [(0, 2), (1, 1)]
    #[pyo3(signature = (arms, filter=None, top_k=10, fetch=None, fusion=None))]
    #[instrument(level = "debug", skip(self, py, arms, filter, fusion), fields(
        top_k = top_k,
        fetch = fetch
    ), err)]
    pub fn query(
        &self,
        py: Python<'_>,
        arms: &Bound<PyAny>,
        filter: Option<&Bound<PyDict>>,
        top_k: i64,
        fetch: Option<i64>,
        fusion: Option<&Bound<PyAny>>,
    ) -> Result<Py<PyAny>, PyEngineError> {
        self.held("query()", |inner| {
            let start_time = Instant::now();
            let top_k = count(top_k, "top_k")?;
            let fetch = count_if_given(fetch, "fetch")?;
            let parsed = self.parse_query(arms, filter, top_k, fetch, fusion)?;
            let page = release(py, || {
                let arms = parsed.arms();
                inner.query(&parsed.query(&arms))
            })
            .map_err(|error| arm_value_given(error, arms))?;
            let results_count = page.hits.len();
            let result = page_to_python(page.hits, py)?;
            debug!(
                operation = "query_complete",
                arms = page.plan.arms.len(),
                results_count = results_count,
                duration_ms = start_time.elapsed().as_millis(),
                "Query completed"
            );
            Ok(result)
        })
    }

    /// Return the plan of a query, in place of its hits.
    ///
    /// The plan tells how ``query()`` applies the filter, and what each arm
    /// does. For more on it, see
    /// https://docs.zeusdb.com/en/latest/vector_database/sparse_and_hybrid_search.html.
    ///
    /// Args:
    ///     arms (list[dict]): The arms, as in ``query()``.
    ///     filter (dict, optional): Searches the records whose metadata
    ///         matches it, as in ``search()``. Defaults to ``None``, which
    ///         searches every record.
    ///     top_k (int, optional): The ``top_k`` of the query that the plan is
    ///         for, from 0 to 65,536. Defaults to ``10``.
    ///     fetch (int, optional): The number of candidates that each arm gives
    ///         the fusion, as in ``query()``. Defaults to ``top_k`` for one
    ///         arm, and for several to five times ``top_k``, up to 65,536.
    ///     fusion (str or dict, optional): The fusion of several arms, as in
    ///         ``query()``. Defaults to ``None``, which takes ``"rrf"``.
    ///
    /// Returns:
    ///     dict: The plan, with these keys:
    ///
    ///     - ``admit`` (dict): How the query applies the filter. The ``shape``
    ///       ``"all"`` admits every record, and ``"bitmap"`` reads the columns
    ///       of ``indexed_fields``. ``"sorted"``, ``"bounded"``, and
    ///       ``"predicate"`` read the metadata of records, for a filter that
    ///       names a field outside ``indexed_fields``, and for each filter of
    ///       an index without ``indexed_fields``. ``"bitmap"`` and
    ///       ``"sorted"`` come with ``admitted``, the number of records that
    ///       match, and ``"bounded"`` with ``bound``, the most that can match.
    ///     - ``arms`` (list[dict]): One ``dict`` for each arm. ``space`` is
    ///       ``"default"`` for the dense vectors, or the name of the sparse
    ///       space, and ``kind`` is ``"dense"`` or ``"sparse"``. ``fetch`` is
    ///       the number of candidates. ``exact`` is ``True`` where the arm
    ///       scores every record that the filter admits, and ``False`` where
    ///       it searches the graph. ``cost_ns`` estimates the work of the arm,
    ///       to compare the arms of one query.
    ///     - ``fusion`` (dict): The fusion, or ``None`` for one arm.
    ///
    /// Raises:
    ///     OverflowError: If an integer argument does not fit in 64 bits.
    ///     TypeError: If an argument or a key of an arm has another type, or
    ///         ``filter`` holds a value of a type that metadata does not take,
    ///         such as a ``datetime``.
    ///     ValueError: If a number is outside its range, an arm or ``fusion``
    ///         holds an unknown key or a wrong value, an arm holds no query or
    ///         several, the index has no space for a query, or ``filter``
    ///         holds an unknown operator, or a value that its operator does
    ///         not take.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2, indexed_fields=["n"])
    ///     >>> result = index.add([
    ///     ...     {"id": "a", "values": [0.1, 0.9], "metadata": {"n": 1}},
    ///     ...     {"id": "b", "values": [0.2, 0.8], "metadata": {"n": 2}},
    ///     ... ])
    ///     >>> plan = index.explain([{"vector": [0.1, 0.9]}], filter={"n": 1})
    ///     >>> plan["admit"], plan["arms"][0]["exact"]
    ///     ({'shape': 'bitmap', 'admitted': 1}, True)
    #[pyo3(signature = (arms, filter=None, top_k=10, fetch=None, fusion=None))]
    pub fn explain(
        &self,
        py: Python<'_>,
        arms: &Bound<PyAny>,
        filter: Option<&Bound<PyDict>>,
        top_k: i64,
        fetch: Option<i64>,
        fusion: Option<&Bound<PyAny>>,
    ) -> Result<Py<PyDict>, PyEngineError> {
        self.held("explain()", |inner| {
            let top_k = count(top_k, "top_k")?;
            let fetch = count_if_given(fetch, "fetch")?;
            let parsed = self.parse_query(arms, filter, top_k, fetch, fusion)?;
            let plan = release(py, || {
                let arms = parsed.arms();
                inner.explain(&parsed.query(&arms))
            })
            .map_err(|error| arm_value_given(error, arms))?;
            plan_to_python(&plan, py)
        })
    }

    /// Save the index to a directory, which ``load()`` opens.
    ///
    /// A save replaces everything that the directory holds. Give each index a
    /// directory of its own, and keep your other files outside it. Searches
    /// run while ``save()`` writes, and changes wait until it returns.
    ///
    /// A journaled index saves into its own directory, as ``checkpoint()``
    /// does. To write it into another one, call ``backup()``.
    ///
    /// Args:
    ///     path (str): The directory. Pass a new path, an empty folder, or
    ///         the directory of an earlier save. ``save()`` makes any missing
    ///         folder above it.
    ///
    /// Raises:
    ///     RuntimeError: If the index has a journal, and ``path`` is not its
    ///         own directory. Call ``backup()`` to write a copy there. Also if
    ///         ``path`` is a file or a folder of other files, another index
    ///         holds it, ``load()`` opened it read-only, a journal other than
    ///         the index's own is beside it, or the disk refuses a write. If
    ///         the message says that the index is saved, call ``save()`` again
    ///         before the next change. Otherwise, ``path`` keeps what it
    ///         holds, so pass another one. If ``load()`` opened the index
    ///         read-only because of a feature of a later release, upgrade the
    ///         package.
    ///     TypeError: If ``path`` is not a ``str``.
    ///     ValueError: If ``path`` does not name a directory, such as ``""``
    ///         or ``"."``.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> result = index.add({"id": "a", "values": [0.1, 0.2]})
    ///     >>> index.save("notes.zdb")
    ///     >>> len(vdb.load("notes.zdb"))
    ///     1
    #[instrument(level = "info", skip(self, py), fields(
        vector_count = self.peek(Collection::try_vector_count),
        has_quantization = self.peek(|inner| Some(inner.has_quantization())),
        is_quantized = self.peek(Collection::try_is_quantized)
    ), err)]
    pub fn save(&self, py: Python<'_>, path: &str) -> Result<(), PyEngineError> {
        self.released(py, "save()", |inner| inner.save(path))
    }

    /// Save the index to a directory, and journal each later change.
    ///
    /// The journal records each change before its call returns, and ``load()``
    /// replays the changes since the last save. Call ``journal_to()`` once,
    /// when you create the index, and ``load()`` at each later start. For
    /// checkpoints, backups, and repairs, see
    /// https://docs.zeusdb.com/en/latest/vector_database/journaling.html.
    ///
    /// The save replaces everything that the directory holds, as ``save()``
    /// does. The index then holds the directory until Python frees it. The
    /// journal stands beside the directory, as ``PATH.zdbjournal``. Copy or
    /// move the two together, once no index holds them.
    ///
    /// If an error names ``checkpoint()``, call it, and make the change again.
    /// Keep each record below 65 MiB, its metadata included.
    ///
    /// Args:
    ///     path (str): The directory. Pass a new path, an empty folder, or the
    ///         directory of an earlier save. ``journal_to()`` makes any
    ///         missing folder above it.
    ///     durability (str, optional): What the disk holds when a call
    ///         returns, and so what a power loss leaves. If the process alone
    ///         stops, ``load()`` opens the changes of every call that
    ///         returned, under each policy. Defaults to ``"call"``. The
    ///         policies are:
    ///
    ///         - ``"call"``: Every change of the call.
    ///         - ``"interval"``: Every change up to the last flush, which
    ///           comes ``interval_ms`` after the first new change.
    ///         - ``"none"``: Every change up to the last checkpoint.
    ///
    ///     interval_ms (int, optional): For ``"interval"``, the milliseconds
    ///         from a change to its flush, 1 or more. Defaults to ``10``.
    ///
    /// Raises:
    ///     OverflowError: If an integer argument does not fit in 64 bits.
    ///     RuntimeError: If the index has a journal already. Call
    ///         ``checkpoint()`` to save it, or ``backup()`` to write a copy.
    ///         Also if ``load()`` opened the index read-only. If its directory
    ///         is read-only for the process, save the index into another one,
    ///         and load that. Also if ``path`` is a file or a folder of other
    ///         files, another index holds it, a journal is beside it, or the
    ///         disk refuses a write. If the message says that the index is
    ///         saved, call ``checkpoint()`` before the next change. Otherwise,
    ///         ``path`` keeps what it holds, so open it with ``load()`` if it
    ///         has a journal, or pass another one.
    ///     TypeError: If an argument has another type.
    ///     ValueError: If ``durability`` is not one of the three,
    ///         ``interval_ms`` is below 1 or comes with another policy, or
    ///         ``path`` does not name a directory, such as ``""`` or ``"."``.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> index.journal_to("notes.zdb")
    ///     >>> result = index.add({"id": "a", "values": [0.1, 0.2]})
    ///     >>> del index
    ///     >>> len(vdb.load("notes.zdb"))
    ///     1
    #[pyo3(signature = (path, durability = "call", interval_ms = None))]
    #[instrument(level = "info", skip(self, py), fields(
        path = path,
        durability = durability,
        vector_count = self.peek(Collection::try_vector_count)
    ), err)]
    pub fn journal_to(
        &self,
        py: Python<'_>,
        path: &str,
        durability: &str,
        interval_ms: Option<i64>,
    ) -> Result<(), PyEngineError> {
        self.held("journal_to()", |inner| {
            let interval_ms = count_if_given(interval_ms, "interval_ms")?.map(|ms| ms as u64);
            let durability = parse_durability(durability, interval_ms)?;
            Ok(release(py, || inner.journal_to(path, durability))?)
        })
    }

    /// Save a journaled index to its directory, and start its journal again.
    ///
    /// The next ``load()`` then has fewer changes to replay. Call
    /// ``checkpoint()`` at the end of a bulk load, and on a schedule in a
    /// process that runs for long. Searches run while ``checkpoint()`` writes,
    /// and changes wait until it returns.
    ///
    /// If an error names ``checkpoint()``, call it, and make the change again.
    ///
    /// Raises:
    ///     RuntimeError: If the index has no journal, ``load()`` opened it
    ///         read-only, or the disk refuses a write. If the directory is
    ///         read-only for the process, save the index into another one, and
    ///         load that. After a refused write, the index keeps every change,
    ///         so call ``checkpoint()`` again once the disk takes writes.
    #[instrument(level = "info", skip(self, py), fields(
        vector_count = self.peek(Collection::try_vector_count)
    ), err)]
    pub fn checkpoint(&self, py: Python<'_>) -> Result<(), PyEngineError> {
        self.released(py, "checkpoint()", |inner| inner.checkpoint())
    }

    /// str or None: The path of the journal, or ``None`` for an index without
    /// one.
    #[getter]
    pub fn journal_path(&self, py: Python<'_>) -> Result<Option<String>, PyEngineError> {
        let path = self.cheap(py, "journal_path", Collection::try_journal_path, |inner| {
            inner.journal_status().map(|status| status.path)
        })?;
        Ok(path.map(|path| path.display().to_string()))
    }

    /// dict: The identity of the index and of its last save, which tells one
    /// save from another. The keys are:
    ///
    /// - ``collection_id`` (str): The ID of the index, which every save,
    ///   load, backup, and ``clear()`` keeps. If a directory in an earlier
    ///   format holds none, each load makes a new one until you save it.
    /// - ``generation`` (int): The number of saves so far.
    /// - ``snapshot`` (str or None): The ID of the last save, or ``None``
    ///   where there is none.
    /// - ``parent`` (str or None): The ``snapshot`` of the save before it, or
    ///   ``None`` where there is none.
    /// - ``saved_at`` (str or None): The time of the last save, in RFC 3339
    ///   form, or ``None`` where ``snapshot`` is ``None``.
    /// - ``sequence`` (int): The sequence number of the last journal entry
    ///   that the save holds, or ``0`` before the first entry.
    #[getter]
    pub fn identity(&self, py: Python<'_>) -> Result<Py<PyAny>, PyEngineError> {
        let record = self.cheap(
            py,
            "identity",
            Collection::try_identity_record,
            Collection::identity_record,
        )?;
        Ok(Self::identity_dict(py, &record)?)
    }

    /// dict or None: What the ``load()`` of this index did, or ``None`` for
    /// an index from ``create()``. For its keys, see
    /// https://docs.zeusdb.com/en/latest/vector_database/journaling.html.
    #[getter]
    pub fn recovery(&self, py: Python<'_>) -> Result<Option<Py<PyAny>>, PyEngineError> {
        self.held("recovery", |_| {
            Ok(self
                .recovery
                .as_ref()
                .map(|recovery| Self::recovery_dict(py, recovery))
                .transpose()?)
        })
    }

    /// Write a copy of the index to another directory.
    ///
    /// ``load()`` opens the copy as an index without a journal. The index
    /// itself keeps its own directory and journal. A backup replaces
    /// everything that the directory of the copy holds. Searches run while
    /// ``backup()`` writes, and changes wait until it returns.
    ///
    /// Args:
    ///     path (str): The directory. Pass a new path, an empty folder, or the
    ///         directory of an earlier save. ``backup()`` makes any missing
    ///         folder above it.
    ///
    /// Returns:
    ///     dict: The identity of the copy, with the keys of the ``identity``
    ///     property. Its ``parent`` is the ``snapshot`` of the index.
    ///
    /// Raises:
    ///     RuntimeError: If ``path`` is the directory that the index journals,
    ///         a file, or a folder of other files, another index holds it,
    ///         ``load()`` opened it read-only, a journal is beside it, or the
    ///         disk refuses a write. If the message says that the index is
    ///         saved, call ``backup()`` again. Otherwise, ``path`` keeps what
    ///         it holds, so pass another one. If ``load()`` opened the index
    ///         read-only because of a feature of a later release, upgrade the
    ///         package.
    ///     TypeError: If ``path`` is not a ``str``.
    ///     ValueError: If ``path`` does not name a directory, such as ``""``
    ///         or ``"."``.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> index.journal_to("notes.zdb")
    ///     >>> result = index.add({"id": "a", "values": [0.1, 0.2]})
    ///     >>> copy = index.backup("notes-backup.zdb")
    ///     >>> copy["parent"] == index.identity["snapshot"]
    ///     True
    ///     >>> len(vdb.load("notes-backup.zdb"))
    ///     1
    #[instrument(level = "info", skip(self, py), fields(
        vector_count = self.peek(Collection::try_vector_count)
    ), err)]
    pub fn backup(&self, py: Python<'_>, path: &str) -> Result<Py<PyAny>, PyEngineError> {
        let record = self.released(py, "backup()", |inner| inner.backup(path))?;
        Ok(Self::identity_dict(py, &record)?)
    }

    /// int: The number of values in each vector.
    #[getter]
    pub fn dim(&self) -> Result<usize, PyEngineError> {
        self.held("dim", |inner| Ok(inner.dim()))
    }

    /// str: The distance metric, ``"cosine"``, ``"l2"``, ``"l1"``, or
    /// ``"dot"``.
    // PyO3 names the symbol of a getter `get_` and its Rust name, so a getter
    // called `space` meets the method `get_space`.
    #[getter(space)]
    pub fn space_property(&self) -> Result<String, PyEngineError> {
        self.held("space", |inner| Ok(inner.metric().to_string()))
    }

    /// int: The number that sets how many links each record keeps in the
    /// graph. ``rebuild()`` changes it.
    #[getter]
    pub fn m(&self) -> Result<usize, PyEngineError> {
        self.held("m", |inner| Ok(inner.m()))
    }

    /// int: The number of candidates that the index weighs to link a new
    /// record. ``rebuild()`` changes it.
    #[getter]
    pub fn ef_construction(&self) -> Result<usize, PyEngineError> {
        self.held("ef_construction", |inner| Ok(inner.ef_construction()))
    }

    /// int: The number of records that you plan to add, as ``create()`` took
    /// it. ``rebuild()`` changes it, and ``len(index)`` is the number that
    /// the index holds.
    #[getter]
    pub fn expected_size(&self) -> Result<usize, PyEngineError> {
        self.held("expected_size", |inner| Ok(inner.expected_size()))
    }

    // Python writes the docstring of a special method itself, so the class
    // docstring says what `len(index)` gives.
    pub fn __len__(&self, py: Python<'_>) -> Result<usize, PyEngineError> {
        self.cheap(py, "len()", Collection::try_len, Collection::len)
    }

    // Raise `TypeError`, for `pickle` and for `copy`. `save()` writes an
    // index to a directory, and `load()` opens it.
    fn __reduce__(slf: &Bound<'_, Self>) -> PyResult<()> {
        Err(not_pickled(slf))
    }

    // As for `__len__`, the class docstring says what `id in index` gives.
    pub fn __contains__(&self, py: Python<'_>, id: String) -> Result<bool, PyEngineError> {
        self.cheap(
            py,
            "contains()",
            |inner| inner.try_contains(&id),
            |inner| inner.contains(&id),
        )
    }

    /// Count the records, or the ones that match a filter.
    ///
    /// Args:
    ///     filter (dict, optional): Counts the records whose metadata matches
    ///         it, as in ``search()``. Defaults to ``None``, which counts
    ///         every record.
    ///
    /// Returns:
    ///     int: The number of records.
    ///
    /// Raises:
    ///     TypeError: If ``filter`` is not a ``dict``, or holds a value of a
    ///         type that metadata does not take, such as a ``datetime``.
    ///     ValueError: If ``filter`` holds an unknown operator, or a value
    ///         that its operator does not take.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> result = index.add([
    ///     ...     {"id": "a", "values": [0.1, 0.9], "metadata": {"n": 1}},
    ///     ...     {"id": "b", "values": [0.2, 0.8], "metadata": {"n": 2}},
    ///     ... ])
    ///     >>> index.count(), index.count({"n": 1})
    ///     (2, 1)
    #[pyo3(signature = (filter=None))]
    pub fn count(
        &self,
        py: Python<'_>,
        filter: Option<&Bound<PyDict>>,
    ) -> Result<usize, PyEngineError> {
        self.held("count()", |inner| {
            let conditions = filter
                .map(python_dict_to_value_map)
                .transpose()?
                .as_ref()
                .map(compile_filter)
                .transpose()?;

            // The walk runs with the interpreter lock released. It may read
            // every record, and holding the lock for that would stall every
            // Python thread in the process.
            Ok(release(py, || inner.count(conditions.as_ref())))
        })
    }

    /// list[str]: The metadata fields that filters read from columns, in the
    /// order that ``create()`` took them. The list is empty for an index that
    /// declares none.
    #[getter]
    pub fn indexed_fields(&self, py: Python<'_>) -> Result<Vec<String>, PyEngineError> {
        self.cheap(
            py,
            "indexed_fields",
            Collection::try_indexed_fields,
            Collection::indexed_fields,
        )
    }

    /// Release the memory that the index reserves for more records.
    ///
    /// Call it after the last ``add()``. ``get_stats()`` gives that memory as
    /// ``reserved_memory_mb``. A later ``add()`` reserves memory again.
    ///
    /// Returns:
    ///     int: The number of bytes that it released.
    pub fn shrink_to_fit(&self, py: Python<'_>) -> Result<usize, PyEngineError> {
        self.released(py, "shrink_to_fit()", |inner| Ok(inner.shrink_to_fit()))
    }

    /// Return records by ID.
    ///
    /// The records follow the order of the IDs. The index leaves out an ID
    /// that it does not hold, so match the records to your IDs by ``id``.
    ///
    /// Args:
    ///     input (str or list[str]): The ID of one record, or a list of IDs.
    ///     return_vector (bool, optional): ``True`` adds the stored vector to
    ///         each record, as ``vector``. Defaults to ``True``.
    ///     strict (bool, optional): ``True`` raises ``KeyError`` for an ID
    ///         that the index does not hold. Defaults to ``False``.
    ///
    /// Returns:
    ///     list[dict]: One ``dict`` for each record, with these keys:
    ///
    ///     - ``id`` (str): The ID of the record.
    ///     - ``metadata`` (dict): The metadata of the record.
    ///     - ``vector`` (list[float]): The stored vector, with
    ///       ``return_vector=True``. Under ``"cosine"``, the index stores it
    ///       at unit length. Once ``is_quantized()`` returns ``True``, it is
    ///       an approximation, which can have another length, unless the
    ///       ``storage_mode`` is ``"quantized_with_raw"``.
    ///
    /// Raises:
    ///     KeyError: If ``strict`` is ``True``, and the index does not hold an
    ///         ID. The message names up to ten of them.
    ///     TypeError: If an argument has another type.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2, space="l2")
    ///     >>> result = index.add([
    ///     ...     {"id": "a", "values": [0.5, 1.5], "metadata": {"n": 1}},
    ///     ...     {"id": "b", "values": [2.5, 3.5], "metadata": {"n": 2}},
    ///     ... ])
    ///     >>> index.get_records("a")
    ///     [{'id': 'a', 'metadata': {'n': 1}, 'vector': [0.5, 1.5]}]
    ///     >>> index.get_records(["b", "z"], return_vector=False)
    ///     [{'id': 'b', 'metadata': {'n': 2}}]
    #[pyo3(signature = (input, return_vector = true, strict = false))]
    pub fn get_records(
        &self,
        py: Python<'_>,
        input: &Bound<PyAny>,
        return_vector: bool,
        strict: bool,
    ) -> Result<Vec<Py<PyDict>>, PyEngineError> {
        self.held("get_records()", |inner| {
            let ids: Vec<String> = if let Ok(id_str) = input.extract::<String>() {
                vec![id_str]
            } else if let Ok(Items(id_list)) = input.extract::<Items<String>>() {
                id_list
            } else {
                return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                    "Expected a string or a list of strings for ID(s)",
                )
                .into());
            };

            let records = release(py, || inner.records(ids, return_vector, strict))?;

            let mut output = Vec::with_capacity(records.len());
            for record in records {
                let dict = PyDict::new(py);
                dict.set_item("id", record.id)?;
                dict.set_item("metadata", value_map_to_python(&record.metadata, py)?)?;
                if let Some(vec) = record.vector {
                    // A list, matching `search`.
                    dict.set_item("vector", vec)?;
                }
                output.push(dict.into());
            }
            Ok(output)
        })
    }

    /// Return statistics of the index, such as its memory.
    ///
    /// For the keys, see
    /// https://docs.zeusdb.com/en/latest/vector_database/utilities.html.
    ///
    /// Returns:
    ///     dict[str, str]: The value of each key, as a ``str``. Convert a
    ///     number with ``int()`` or ``float()``.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> result = index.add({"id": "a", "values": [0.1, 0.2]})
    ///     >>> stats = index.get_stats()
    ///     >>> stats["total_vectors"], stats["stranded_graph_nodes"]
    ///     ('1', '0')
    pub fn get_stats(&self, py: Python<'_>) -> Result<BTreeMap<String, String>, PyEngineError> {
        self.released(py, "get_stats()", |inner| Ok(inner.stats()))
    }

    /// List the records of the index, one page at a time.
    ///
    /// A page follows the order in which you added the records. A record that
    /// ``add()`` replaces moves to the end, so read every page before you
    /// replace records.
    ///
    /// Args:
    ///     number (int, optional): The most records to return, 0 or more.
    ///         Defaults to ``10``.
    ///     offset (int, optional): The number of records to skip, 0 or more.
    ///         Each removal moves the later records forward, so use ``after``
    ///         where you remove records between two pages. Defaults to ``0``.
    ///     after (str, optional): The ID that the page starts after, which
    ///         the index must still hold. Pass the last ID of a page to read
    ///         the next one. Defaults to ``None``, which starts at
    ///         ``offset``.
    ///
    /// Returns:
    ///     list[tuple[str, dict]]: The ID and the metadata of each record.
    ///     The list is empty after the last record.
    ///
    /// Raises:
    ///     KeyError: If the index does not hold ``after``.
    ///     OverflowError: If an integer argument does not fit in 64 bits.
    ///     TypeError: If an argument has another type.
    ///     ValueError: If ``number`` or ``offset`` is negative, or you pass
    ///         ``after`` with an ``offset`` other than 0.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> result = index.add([
    ///     ...     {"id": "a", "values": [0.1, 0.9], "metadata": {"n": 1}},
    ///     ...     {"id": "b", "values": [0.2, 0.8], "metadata": {"n": 2}},
    ///     ...     {"id": "c", "values": [0.3, 0.7], "metadata": {"n": 3}},
    ///     ... ])
    ///     >>> index.list(number=2)
    ///     [('a', {'n': 1}), ('b', {'n': 2})]
    ///     >>> index.list(number=2, after="b")
    ///     [('c', {'n': 3})]
    // The order is that of the internal IDs, which the index issues in
    // ascending order, and which `compact()`, `rebuild()`, a save, and a load
    // keep. A removal leaves the place that `after` names where it is.
    #[pyo3(signature = (number=10, offset=0, after=None))]
    pub fn list(
        &self,
        py: Python<'_>,
        number: i64,
        offset: i64,
        after: Option<String>,
    ) -> Result<Vec<(String, Py<PyAny>)>, PyEngineError> {
        self.held("list()", |inner| {
            let number = count(number, "number")?;
            let offset = count(offset, "offset")?;
            let page = release(py, || inner.list(number, offset, after.as_deref()))?;

            let mut results = Vec::with_capacity(page.len());
            for (id, metadata) in page {
                results.push((id, value_map_to_python(&metadata, py)?));
            }
            Ok(results)
        })
    }

    /// Return whether the index holds a record.
    ///
    /// ``id in index`` gives the same answer.
    ///
    /// Args:
    ///     id (str): The ID of the record.
    ///
    /// Returns:
    ///     bool: ``True``, or ``False`` if the index does not hold the ID.
    ///
    /// Raises:
    ///     TypeError: If ``id`` is not a ``str``.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> result = index.add({"id": "a", "values": [0.1, 0.2]})
    ///     >>> index.contains("a"), index.contains("b")
    ///     (True, False)
    pub fn contains(&self, py: Python<'_>, id: String) -> Result<bool, PyEngineError> {
        self.cheap(
            py,
            "contains()",
            |inner| inner.try_contains(&id),
            |inner| inner.contains(&id),
        )
    }

    /// Add metadata to the index itself, such as its embedding model.
    ///
    /// A value replaces the one that the index holds under the same key, and
    /// the other keys stay. ``save()`` writes the metadata with the index. For
    /// the metadata of a record, call ``update_metadata()``.
    ///
    /// Args:
    ///     metadata (dict[str, str]): The keys to add, with their values.
    ///
    /// Raises:
    ///     RuntimeError: If ``load()`` opened the index read-only, or the disk
    ///         refuses a write to the journal. The index stays as it was. If
    ///         the directory is read-only for the process, save the index into
    ///         another one, and load that. After a refused write, call
    ///         ``checkpoint()``, and make the call again.
    ///     TypeError: If ``metadata`` is not a ``dict`` with ``str`` keys and
    ///         values.
    ///     ValueError: If ``metadata`` takes more than 65 MiB in the journal,
    ///         so reduce it.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> index.add_metadata({"owner": "search team"})
    ///     >>> index.get_metadata("owner")
    ///     'search team'
    pub fn add_metadata(
        &self,
        py: Python<'_>,
        metadata: HashMap<String, String>,
    ) -> Result<(), PyEngineError> {
        self.released(py, "add_metadata()", |inner| inner.add_metadata(metadata))
    }

    /// Return one value from the metadata of the index.
    ///
    /// Args:
    ///     key (str): A key that ``add_metadata()`` took.
    ///
    /// Returns:
    ///     str or None: The value, or ``None`` if the index does not hold the
    ///     key.
    ///
    /// Raises:
    ///     TypeError: If ``key`` is not a ``str``.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> index.add_metadata({"owner": "search team"})
    ///     >>> index.get_metadata("owner"), index.get_metadata("model")
    ///     ('search team', None)
    pub fn get_metadata(
        &self,
        py: Python<'_>,
        key: String,
    ) -> Result<Option<String>, PyEngineError> {
        self.cheap(
            py,
            "get_metadata()",
            |inner| inner.try_metadata(&key),
            |inner| inner.metadata(&key),
        )
    }

    /// Return the metadata of the index, which ``add_metadata()`` stores.
    ///
    /// Returns:
    ///     dict[str, str]: Each key with its value, sorted by key.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> index.add_metadata({"owner": "search team", "model": "small"})
    ///     >>> index.get_all_metadata()
    ///     {'model': 'small', 'owner': 'search team'}
    pub fn get_all_metadata(
        &self,
        py: Python<'_>,
    ) -> Result<BTreeMap<String, String>, PyEngineError> {
        self.cheap(
            py,
            "get_all_metadata()",
            Collection::try_all_metadata,
            Collection::all_metadata,
        )
    }

    /// Return a line that describes the index.
    ///
    /// Returns:
    ///     str: The settings of the index, the number of its records, its
    ///     quantization, and the policy of its journal if it has one. To use
    ///     one of them in your code, read a property of the index, or
    ///     ``get_stats()``.
    pub fn info(&self, py: Python<'_>) -> Result<String, PyEngineError> {
        self.cheap(py, "info()", Collection::try_info, Collection::info)
    }

    /// Remove one record.
    ///
    /// Args:
    ///     id (str): The ID of the record.
    ///
    /// Returns:
    ///     bool: ``True``, or ``False`` if the index does not hold the ID.
    ///
    /// Raises:
    ///     RuntimeError: If ``load()`` opened the index read-only, or the disk
    ///         refuses a write to the journal. The index stays as it was. If
    ///         the directory is read-only for the process, save the index into
    ///         another one, and load that. After a refused write, call
    ///         ``checkpoint()``, and make the call again.
    ///     TypeError: If ``id`` is not a ``str``.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> result = index.add({"id": "a", "values": [0.1, 0.2]})
    ///     >>> index.remove_point("a"), index.remove_point("a")
    ///     (True, False)
    pub fn remove_point(&self, py: Python<'_>, id: String) -> Result<bool, PyEngineError> {
        // `id` arrives already converted, and the removal is entirely Rust. The
        // removal itself is short, but the wait for the mutation guard is not,
        // because `add` can hold it for a long insert with the lock released.
        // Waiting here with the lock held would stall every Python thread.
        self.released(py, "remove_point()", |inner| inner.remove_point(id))
    }

    /// Remove several records in one step.
    ///
    /// A search that runs at the same time sees all of them or none of them.
    /// After many removals, call ``compact()`` to reclaim their memory.
    ///
    /// Args:
    ///     ids (list[str]): The IDs of the records.
    ///
    /// Returns:
    ///     list[str]: The IDs that the index does not hold, each one once, in
    ///     the order of ``ids``.
    ///
    /// Raises:
    ///     RuntimeError: If ``load()`` opened the index read-only, or the disk
    ///         refuses a write to the journal. The index stays as it was. If
    ///         the directory is read-only for the process, save the index into
    ///         another one, and load that. After a refused write, call
    ///         ``checkpoint()``, and make the call again.
    ///     TypeError: If ``ids`` is not a list of ``str``. For one ID, call
    ///         ``remove_point()``.
    ///     ValueError: If the IDs of the records take more than 65 MiB in the
    ///         journal, so remove them in several calls.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> result = index.add([
    ///     ...     {"id": "a", "values": [0.1, 0.9]},
    ///     ...     {"id": "b", "values": [0.2, 0.8]},
    ///     ... ])
    ///     >>> index.remove_points(["a", "z"]), len(index)
    ///     (['z'], 1)
    pub fn remove_points(
        &self,
        py: Python<'_>,
        ids: Items<String>,
    ) -> Result<Vec<String>, PyEngineError> {
        self.released(py, "remove_points()", |inner| inner.remove_points(&ids.0))
    }

    /// Remove records by ID or by filter.
    ///
    /// Pass either ``ids`` or ``where``. To remove every record, call
    /// ``clear()``. After many removals, call ``compact()`` to reclaim their
    /// memory.
    ///
    /// Args:
    ///     ids (str or list[str], optional): The ID of one record, or a list
    ///         of IDs. Defaults to ``None``, for a call with ``where``.
    ///     where (dict, optional): Removes the records whose metadata matches
    ///         it, as the ``filter`` of ``search()``. Defaults to ``None``,
    ///         for a call with ``ids``.
    ///
    /// Returns:
    ///     int: The number of records removed.
    ///
    /// Raises:
    ///     RuntimeError: If ``load()`` opened the index read-only, or the disk
    ///         refuses a write to the journal. The index stays as it was. If
    ///         the directory is read-only for the process, save the index into
    ///         another one, and load that. After a refused write, call
    ///         ``checkpoint()``, and make the call again.
    ///     TypeError: If an argument has another type, or ``where`` holds a
    ///         value of a type that metadata does not take, such as a
    ///         ``datetime``.
    ///     ValueError: If you pass both arguments or neither, or ``where`` is
    ///         empty, holds an unknown operator, or holds a value that its
    ///         operator does not take. Also if the IDs of the records take
    ///         more than 65 MiB in the journal, so remove them in several
    ///         calls.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> result = index.add([
    ///     ...     {"id": "a", "values": [0.1, 0.9], "metadata": {"n": 1}},
    ///     ...     {"id": "b", "values": [0.2, 0.8], "metadata": {"n": 2}},
    ///     ...     {"id": "c", "values": [0.3, 0.7], "metadata": {"n": 3}},
    ///     ... ])
    ///     >>> index.delete(ids=["a", "z"])
    ///     1
    ///     >>> index.delete(where={"n": {"gte": 2}})
    ///     2
    #[pyo3(signature = (ids=None, r#where=None))]
    pub fn delete(
        &self,
        py: Python<'_>,
        ids: Option<&Bound<PyAny>>,
        r#where: Option<&Bound<PyDict>>,
    ) -> Result<usize, PyEngineError> {
        self.held("delete()", |inner| match (ids, r#where) {
            (Some(_), Some(_)) => Err(Error::DeleteBothSelectors.into()),
            (None, None) => Err(Error::DeleteNoSelector.into()),
            (Some(ids), None) => {
                let requested: Vec<String> = if let Ok(single) = ids.extract::<String>() {
                    vec![single]
                } else if let Ok(Items(many)) = ids.extract::<Items<String>>() {
                    many
                } else {
                    return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                        "delete(ids=) expects a string or a list of strings",
                    )
                    .into());
                };

                Ok(release(py, || inner.delete_ids(&requested))?)
            }
            (None, Some(filter)) => Self::remove_matching(py, inner, filter),
        })
    }

    /// Remove the records that match a filter.
    ///
    /// To remove every record, call ``clear()``. After many removals, call
    /// ``compact()`` to reclaim their memory.
    ///
    /// Args:
    ///     filter (dict): Removes the records whose metadata matches it, as in
    ///         ``search()``.
    ///
    /// Returns:
    ///     int: The number of records removed.
    ///
    /// Raises:
    ///     RuntimeError: If ``load()`` opened the index read-only, or the disk
    ///         refuses a write to the journal. The index stays as it was. If
    ///         the directory is read-only for the process, save the index into
    ///         another one, and load that. After a refused write, call
    ///         ``checkpoint()``, and make the call again.
    ///     TypeError: If ``filter`` is not a ``dict``, or holds a value of a
    ///         type that metadata does not take, such as a ``datetime``.
    ///     ValueError: If ``filter`` is empty, holds an unknown operator, or
    ///         holds a value that its operator does not take. Also if the IDs
    ///         of the records take more than 65 MiB in the journal, so remove
    ///         them in several calls.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> result = index.add([
    ///     ...     {"id": "a", "values": [0.1, 0.9], "metadata": {"n": 1}},
    ///     ...     {"id": "b", "values": [0.2, 0.8], "metadata": {"n": 2}},
    ///     ... ])
    ///     >>> index.remove_where({"n": 1}), len(index)
    ///     (1, 1)
    pub fn remove_where(
        &self,
        py: Python<'_>,
        filter: &Bound<PyDict>,
    ) -> Result<usize, PyEngineError> {
        self.held("remove_where()", |inner| {
            Self::remove_matching(py, inner, filter)
        })
    }

    /// Remove every record, and keep the index.
    ///
    /// The index keeps its settings, the metadata from ``add_metadata()``, and
    /// its quantization training. The IDs that it generates go on from the
    /// last one.
    ///
    /// Returns:
    ///     int: The number of records removed.
    ///
    /// Raises:
    ///     RuntimeError: If ``load()`` opened the index read-only, or the disk
    ///         refuses a write to the journal. The index stays as it was. If
    ///         the directory is read-only for the process, save the index into
    ///         another one, and load that. After a refused write, call
    ///         ``checkpoint()``, and make the call again.
    pub fn clear(&self, py: Python<'_>) -> Result<usize, PyEngineError> {
        self.released(py, "clear()", |inner| inner.clear())
    }

    /// Replace the metadata of a record, and keep its vector.
    ///
    /// To change one key, pass the other keys again beside it.
    ///
    /// Args:
    ///     id (str): The ID of the record.
    ///     metadata (dict): The new metadata, with ``str`` keys. For the
    ///         values that it takes, see
    ///         https://docs.zeusdb.com/en/latest/vector_database/metadata_filtering.html.
    ///
    /// Returns:
    ///     bool: ``True``, or ``False`` if the index does not hold the ID.
    ///
    /// Raises:
    ///     RuntimeError: If ``load()`` opened the index read-only, or the disk
    ///         refuses a write to the journal. The index stays as it was. If
    ///         the directory is read-only for the process, save the index into
    ///         another one, and load that. After a refused write, call
    ///         ``checkpoint()``, and make the call again.
    ///     TypeError: If an argument has another type, or ``metadata`` holds a
    ///         value of a type that metadata does not take, such as a
    ///         ``datetime``.
    ///     ValueError: If ``metadata`` holds a number out of range, such as
    ///         NaN or an ``int`` above 2^63 - 1. Also if it takes more than
    ///         65 MiB in the journal, so reduce it.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> result = index.add(
    ///     ...     {"id": "a", "values": [0.1, 0.2], "metadata": {"n": 1}}
    ///     ... )
    ///     >>> index.update_metadata("a", {"n": 1, "status": "reviewed"})
    ///     True
    ///     >>> index.get_records("a", return_vector=False)
    ///     [{'id': 'a', 'metadata': {'n': 1, 'status': 'reviewed'}}]
    pub fn update_metadata(
        &self,
        py: Python<'_>,
        id: String,
        metadata: &Bound<PyDict>,
    ) -> Result<bool, PyEngineError> {
        self.held("update_metadata()", |inner| {
            let fields = python_dict_to_value_map(metadata)?;
            Ok(release(py, || inner.update_metadata(&id, fields))?)
        })
    }

    /// Rebuild the graph with other settings.
    ///
    /// Pass one setting or more. The index keeps every record. A new
    /// ``expected_size`` leaves ``m`` as it is, so pass both for an index that
    /// outgrew its ``expected_size``.
    ///
    /// Call it with memory free for a second copy of the graph and its
    /// vectors. Searches run while ``rebuild()`` works, and changes wait until
    /// it returns.
    ///
    /// Args:
    ///     m (int, optional): Sets how many links each record keeps in the
    ///         graph, from 2 to 256. Defaults to ``None``, which keeps the
    ///         present value.
    ///     expected_size (int, optional): The number of records that you plan
    ///         to add, with those that the index holds, from 1 to 100,000,000.
    ///         The index accepts more. Defaults to ``None``, which keeps the
    ///         present value.
    ///     ef_construction (int, optional): The number of candidates that the
    ///         index weighs to link a new record, from 1 to 4,096. Keep it
    ///         above twice ``m``. Defaults to ``None``, which keeps the
    ///         present value.
    ///
    /// Returns:
    ///     int: The number of records.
    ///
    /// Raises:
    ///     OverflowError: If an integer argument does not fit in 64 bits.
    ///     RuntimeError: If ``load()`` opened the index read-only, or the disk
    ///         refuses a write to the journal. The index stays as it was. If
    ///         the directory is read-only for the process, save the index into
    ///         another one, and load that. After a refused write, call
    ///         ``checkpoint()``, and make the call again.
    ///     TypeError: If an argument has another type.
    ///     ValueError: If you pass no setting, or one outside its range.
    ///
    /// Warns:
    ///     UserWarning: If ``ef_construction`` is at or below twice ``m``.
    ///         Raise ``ef_construction``, or lower ``m``.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> result = index.add({"id": "a", "values": [0.1, 0.2]})
    ///     >>> index.rebuild(m=32, expected_size=50000)
    ///     1
    ///     >>> index.m, index.expected_size, index.ef_construction
    ///     (32, 50000, 200)
    #[pyo3(signature = (m=None, expected_size=None, ef_construction=None))]
    pub fn rebuild(
        &self,
        py: Python<'_>,
        m: Option<i64>,
        expected_size: Option<i64>,
        ef_construction: Option<i64>,
    ) -> Result<usize, PyEngineError> {
        self.held("rebuild()", |inner| {
            let m = count_if_given(m, "m")?;
            let expected_size = count_if_given(expected_size, "expected_size")?;
            let ef_construction = count_if_given(ef_construction, "ef_construction")?;
            let plan = inner.plan_rebuild(m, expected_size, ef_construction)?;
            // Before the interpreter lock is released, because a Python warning
            // needs it. The pair is what decides it, exactly as at `create()`, and
            // **both of the remedies it names are reachable from here**: this takes
            // `ef_construction` as well as `m`, so a caller told to raise one or
            // lower the other can do either.
            construct::warn_if_selection_disabled(py, plan.m, plan.ef_construction)?;
            Ok(release(py, || inner.rebuild(plan))?)
        })
    }

    /// Reclaim the memory of removed and replaced records.
    ///
    /// A removed or replaced record leaves a node in the graph, which
    /// ``get_stats()`` counts in ``stranded_graph_nodes``. ``compact()``
    /// builds the graph again without those nodes, and drops the postings of
    /// those records from a sparse space.
    ///
    /// Call it after many removals or replacements, with memory free for a
    /// second copy of the graph and its vectors. Searches run while
    /// ``compact()`` works, and changes wait until it returns.
    ///
    /// Returns:
    ///     int: The number of nodes that it removed.
    ///
    /// Raises:
    ///     RuntimeError: If ``load()`` opened the index read-only, or the disk
    ///         refuses a write to the journal. The index stays as it was. If
    ///         the directory is read-only for the process, save the index into
    ///         another one, and load that. After a refused write, call
    ///         ``checkpoint()``, and make the call again.
    pub fn compact(&self, py: Python<'_>) -> Result<usize, PyEngineError> {
        self.released(py, "compact()", |inner| inner.compact())
    }

    /// Return notes on the performance of the index.
    ///
    /// The two notes on quantization come with a ``quantization_config``. To
    /// time searches, call ``benchmark_concurrent_reads()``. For the memory,
    /// call ``get_stats()``.
    ///
    /// Returns:
    ///     dict: The notes, with these keys:
    ///
    ///     - ``search_speedup_expected`` (str): How the rate of searches grows
    ///       with the number of threads.
    ///     - ``search_bottleneck`` (str): What limits that rate.
    ///     - ``insertion_path`` (str): How ``add()`` links the records of a
    ///       call.
    ///     - ``benefits`` (str): What helps many searches at once.
    ///     - ``quantization_compression`` (str): The size of a vector over the
    ///       size of its code, such as ``"32.0x"``.
    ///     - ``quantization_accuracy_impact`` (str): What the codes do to
    ///       recall.
    pub fn get_performance_info(&self) -> Result<BTreeMap<String, String>, PyEngineError> {
        self.held("get_performance_info()", |inner| {
            Ok(inner.performance_info())
        })
    }

    /// Compare searches in one thread with searches in several.
    ///
    /// The call times random queries on your own index, first in one thread,
    /// and then in several.
    ///
    /// Args:
    ///     query_count (int): The number of queries, 1 or more.
    ///     max_threads (int, optional): The most threads to search with, 1 or
    ///         more. Defaults to ``None``, which takes every thread that the
    ///         engine has.
    ///
    /// Returns:
    ///     dict: The times and the rates, with these keys:
    ///
    ///     - ``sequential_time`` (float): The seconds in one thread.
    ///     - ``sequential_qps`` (float): The queries per second in one thread.
    ///     - ``parallel_time`` (float): The seconds in several threads.
    ///     - ``parallel_qps`` (float): The queries per second in several
    ///       threads.
    ///     - ``speedup`` (float): ``sequential_time`` over ``parallel_time``.
    ///     - ``threads_used`` (float): The number of threads behind
    ///       ``parallel_time``.
    ///
    /// Raises:
    ///     OverflowError: If an integer argument does not fit in 64 bits.
    ///     TypeError: If an argument has another type.
    ///     ValueError: If an argument is negative.
    ///
    /// Example:
    ///     >>> from zeusdb_vector_database import VectorDatabase
    ///     >>> vdb = VectorDatabase()
    ///     >>> index = vdb.create("hnsw", dim=2)
    ///     >>> result = index.add({"id": "a", "values": [0.1, 0.2]})
    ///     >>> rates = index.benchmark_concurrent_reads(100, max_threads=4)
    ///     >>> rates["sequential_qps"] > 0, rates["parallel_qps"] > 0
    ///     (True, True)
    #[pyo3(signature = (query_count, max_threads=None))]
    pub fn benchmark_concurrent_reads(
        &self,
        py: Python<'_>,
        query_count: i64,
        max_threads: Option<i64>,
    ) -> Result<BTreeMap<String, f64>, PyEngineError> {
        self.held("benchmark_concurrent_reads()", |inner| {
            let query_count = count(query_count, "query_count")?;
            let max_threads = count_if_given(max_threads, "max_threads")?;
            Ok(release(py, || {
                inner.benchmark_reads(query_count, max_threads)
            })?)
        })
    }
}
