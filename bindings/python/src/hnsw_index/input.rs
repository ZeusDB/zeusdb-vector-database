//! Reading records out of Python.
//!
//! `add` accepts five input shapes and everything that turns any of them into
//! owned Rust lives here. What leaves this file is a list of [`Parsed`]
//! records, which hold no Python object, which is what lets insertion
//! release the interpreter lock. Every vector is held finite and, under l2,
//! dot or l1, to the bound on its norm by `Collection::screen_vector`, and
//! then processed for the space on the way through, by the collection's own
//! rule, so a record is stored as the engine expects it. What a query vector
//! is checked against once it is
//! out of Python is the engine's half of this module,
//! `Collection::validate_query`, and its records carry this module's target.
//!
//! # The sparse half of a record
//!
//! A record may fill the collection's sparse space as well as the dense
//! one, under one of two keys. `sparse` is a dict `{"dims": [...],
//! "values": [...]}` of term ids and weights, parallel and sorted by id,
//! and `text` is a string the space's text layer counts into term ids. In
//! the single object and list shapes each record carries its own; in the
//! batch shapes `sparse` and `texts` are parallel arrays beside `ids`,
//! with `None` for a record that fills the dense space alone, and they are
//! held to the length rule the other parallel arrays are held to. A record
//! carries one or the other. Which of the two the space takes is the
//! space's rule and is applied in `add` after parsing, where a text is
//! tokenized with the interpreter lock held; see the crate's `tokenizer`
//! module. A record that carries neither fills the dense space alone.
//!
//! A record's vector is read by `extract_single_vector_safe`, or as a row of
//! a two dimensional array, and its refusal is worded against the record it
//! belongs to, so a bad vector in any shape is that record's error and the
//! records around it go in. A two dimensional array whose rows are not the
//! index's width raises instead, before any record is parsed.
//!
//! # A record's metadata
//!
//! Every shape reads a record's metadata entry by one rule, `metadata_entry`.
//! A dict is converted key by key, a string is kept under `text`, any other
//! value is kept under `value`, and `None` or an absent entry is no
//! metadata. Every value is a metadata value by `conversion::metadata_value`,
//! being what JSON holds, so it comes back as the value it was. A record
//! whose entry does not convert, through a key that is not a string, a value
//! nested past `conversion::MAX_VALUE_DEPTH` levels, counting the record's
//! mapping as level one, or a value of any other kind, is that record's
//! error, named `Metadata error` with the conversion's own words, and is
//! found before the record takes a generated id.
//!
//! # The keys of a dict
//!
//! A record dict is read by the keys that `RecordItems` finds, and a batch
//! dict by those of its vector field and its parallel arrays. `UnreadKeys`
//! collects every other key of the dicts of one call, and `add` names them
//! in one warning before it tokenizes a text or stores a record.
//!
//! # Input that changes while it is read
//!
//! Reading a value can run its own code, as `__index__` and `__float__` do,
//! and another thread can run then, so what the caller gave can change before
//! all of it is read. `add` reads a dict given alone, the lists of a batch and
//! a list of records from copies of them, which hold the items themselves. A
//! record dict in a list is not copied: `add` takes what it holds under each
//! key at once, before it reads any value of it. An array is read into vectors
//! of its own before any other value. So each is read as it was when the call
//! came to it.

use super::HNSWIndex;
use crate::conversion::{copy_of, metadata_value, python_dict_to_value_map, Items, Real, Real32};
use crate::{first_use, names, PyEngineError};
use numpy::{
    PyArray, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray,
    PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PySequence, PyString, PyTuple};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use tracing::{error, trace};
use zeusdb_vector_core::{not_finite_words, past_bound_words, Error, Screen, SparseVector};

/// A record's sparse half as it arrived: nothing, a vector of term ids and
/// weights, or a text the space's text layer counts.
pub(super) enum SparseInput {
    None,
    Vector(SparseVector),
    Text(String),
}

/// One record out of Python, with the vector processed for the space and
/// the sparse half not yet counted. `name` is what `errors` names the
/// record by: the id the caller gave, or, where `generated` is set, the
/// record's place in the input. Parsing generates no id. `add` gives a
/// record with `generated` set a generated id once its sparse half has
/// passed as well, so a record refused before then takes none, and the
/// insert moves that id past a held or a named id under the mutation
/// guard; see `Collection::add_generated_records`.
pub(super) struct Parsed {
    pub(super) name: String,
    pub(super) vector: Vec<f32>,
    pub(super) metadata: HashMap<String, Value>,
    pub(super) sparse: SparseInput,
    pub(super) generated: bool,
}

impl Parsed {
    /// A record of the dense space alone, with no metadata, at the place
    /// `name` in the input, which takes a generated id in `add`.
    fn generated_dense(name: String, vector: Vec<f32>) -> Self {
        Parsed {
            name,
            vector,
            metadata: HashMap::new(),
            sparse: SparseInput::None,
            generated: true,
        }
    }
}

/// The id a record carries as `item`: none where it carries none or `None`,
/// the string where it is one, and the words of its refusal where it is not a
/// `str` or is one holding a lone surrogate, which no id can hold.
fn record_id(item: Option<Bound<PyAny>>) -> Result<Option<String>, String> {
    let Some(item) = item.filter(|item| !item.is_none()) else {
        return Ok(None);
    };
    if !item.is_instance_of::<PyString>() {
        return Err(format!(
            "TypeError: the id is of type {}, and an id is a str, so convert it to one.",
            type_name(&item)
        ));
    }
    item.extract::<String>().map(Some).map_err(|_| {
        "ValueError: the id is a str holding a lone surrogate, which an id cannot hold, so \
         remove it."
            .to_string()
    })
}

/// The two keys a sparse vector mapping carries.
const SPARSE_VECTOR_KEYS: [&str; 2] = ["dims", "values"];

/// A sparse vector out of a dict `{"dims": [...], "values": [...]}`.
///
/// The dims are read as integers and held to the width of a term id, the
/// values as numbers, from a list or a one dimensional array of either. The
/// rules the vector itself has to satisfy, being parallel slices, strictly
/// increasing dims and finite values at most 2^40 in magnitude, are the
/// engine's and are applied where the vector is used, so a malformed vector
/// is refused with the engine's message wherever it arrives, except one
/// holding a finite value a float32 holds only as an infinity, which is
/// refused here, naming the value given and the infinity.
pub(super) fn extract_sparse_vector(value: &Bound<PyAny>) -> Result<SparseVector, String> {
    let dict = value.cast::<PyDict>().map_err(|_| {
        format!(
            "'sparse' must be a dict {{'dims': [...], 'values': [...]}}, got {}",
            value
                .get_type()
                .name()
                .map(|name| name.to_string())
                .unwrap_or_default()
        )
    })?;
    for key in dict.keys() {
        let key = key
            .extract::<String>()
            .map_err(|_| "'sparse' keys must be strings".to_string())?;
        if !SPARSE_VECTOR_KEYS.contains(&key.as_str()) {
            return Err(format!(
                "'sparse' carries '{}', and a sparse vector is {{'dims': [...], 'values': [...]}}",
                key
            ));
        }
    }
    let dims = dict.get_item("dims").ok().flatten().ok_or_else(|| {
        "'sparse' is missing 'dims', the term ids in increasing order".to_string()
    })?;
    let values = dict
        .get_item("values")
        .ok()
        .flatten()
        .ok_or_else(|| "'sparse' is missing 'values', one weight per dim".to_string())?;
    let Items(dims) = dims
        .extract::<Items<i64>>()
        .map_err(|_| "'sparse' dims must be a list of non-negative integers".to_string())?;
    let dims: Vec<u32> = dims
        .into_iter()
        .map(|dim| {
            u32::try_from(dim).map_err(|_| {
                format!(
                    "'sparse' dim {} is outside 0 to {}, which is the width of a term id",
                    dim,
                    u32::MAX
                )
            })
        })
        .collect::<Result<Vec<u32>, String>>()?;
    // Weights given as an array of a dtype that does not hold real numbers
    // are refused before any is read; see `unreal_dtype`.
    if let Some(dtype) = unreal_dtype(&values) {
        return Err(format!(
            "'sparse' values must be a list of numbers or a one dimensional array of an \
             integer or floating dtype, got an array of dtype {}",
            dtype
        ));
    }
    let given = values
        .extract::<Items<Real>>()
        .map_err(|_| "'sparse' values must be a list of numbers".to_string())?;
    let given = Real::values(given);
    let values = narrowed_finite(&given).map_err(|(index, given, held)| {
        format!(
            "'sparse' value at index {} is {:e}, which a float32 holds as {}",
            index, given, held
        )
    })?;
    Ok(SparseVector { dims, values })
}

/// The text `value` holds, or what is wrong with it, in the words a refusal
/// gives after the name of the field: a value that is not a `str`, or a `str`
/// holding a lone surrogate, which no text can hold.
pub(super) fn text_of(value: &Bound<PyAny>) -> Result<String, String> {
    if !value.is_instance_of::<PyString>() {
        return Err(format!("must be a str, got {}", type_name(value)));
    }
    value.extract::<String>().map_err(|_| {
        "is a str holding a lone surrogate, which a text cannot hold, so remove it".to_string()
    })
}

/// The sparse half a record carries under `sparse` and `text`, given the
/// two values where present. `None` under either is the key left out.
fn sparse_input(
    sparse: Option<&Bound<PyAny>>,
    text: Option<&Bound<PyAny>>,
) -> Result<SparseInput, String> {
    let sparse = sparse.filter(|value| !value.is_none());
    let text = text.filter(|value| !value.is_none());
    match (sparse, text) {
        (None, None) => Ok(SparseInput::None),
        (Some(_), Some(_)) => Err(
            "a record fills the sparse space with 'sparse' or with 'text', not both".to_string(),
        ),
        (Some(vector), None) => extract_sparse_vector(vector).map(SparseInput::Vector),
        (None, Some(text)) => text_of(text)
            .map(SparseInput::Text)
            .map_err(|words| format!("'text' {}", words)),
    }
}

/// The sparse half at position `i` of a batch, from the `sparse` and
/// `texts` arrays where the batch carries them. Both are lists by the time
/// this runs, since `check_batch_lengths` refused anything else.
fn sparse_input_at(
    sparse_list: Option<&Bound<PyList>>,
    texts_list: Option<&Bound<PyList>>,
    i: usize,
) -> Result<SparseInput, String> {
    let sparse = sparse_list.and_then(|list| list.get_item(i).ok());
    let text = texts_list.and_then(|list| list.get_item(i).ok());
    sparse_input(sparse.as_ref(), text.as_ref())
}

/// Put a copy of each list that `batch` holds in the list's place. `batch` is
/// itself a copy of the caller's dict.
fn copy_lists(batch: &Bound<PyDict>) -> PyResult<()> {
    for key in BATCH_KEYS
        .into_iter()
        .chain(["values", "metadata", "sparse"])
    {
        if let Some(Ok(list)) = batch.get_item(key)?.map(Bound::cast_into::<PyList>) {
            batch.set_item(key, list.get_slice(0, list.len()))?;
        }
    }
    Ok(())
}

/// A batch's parallel array under `key`, where it is a list.
fn parallel_list<'py>(dict: &Bound<'py, PyDict>, key: &str) -> Option<Bound<'py, PyList>> {
    dict.get_item(key)
        .ok()
        .flatten()
        .and_then(|item| item.cast::<PyList>().ok().cloned())
}

/// A two dimensional array of `f32` or of `f64`, as `add` and `search` read
/// one, held C-ordered, aligned and in the machine's byte order. An `f64`
/// array is narrowed to `f32` in one pass, and the narrowing is the rounding
/// `extract::<f32>` applies to each element.
pub(super) enum Rows<'py> {
    F32(PyReadonlyArray2<'py, f32>),
    F64(PyReadonlyArray2<'py, f64>),
}

impl<'py> Rows<'py> {
    /// The array `value` is, where it is a two dimensional array of
    /// `float32` or `float64` in either byte order: `value` itself where it
    /// is C-ordered, aligned and in the machine's byte order, and NumPy's
    /// copy of it otherwise; see [`in_native_order`] and [`c_ordered`].
    pub(super) fn of(value: &Bound<'py, PyAny>) -> PyResult<Option<Rows<'py>>> {
        let Ok(array) = value.cast::<PyUntypedArray>() else {
            return Ok(None);
        };
        if array.ndim() != 2 {
            return Ok(None);
        }
        let array = in_native_order(array)?;
        if let Ok(array) = array.cast::<PyArray2<f32>>() {
            return Ok(Some(Rows::F32(c_ordered(array)?)));
        }
        if let Ok(array) = array.cast::<PyArray2<f64>>() {
            return Ok(Some(Rows::F64(c_ordered(array)?)));
        }
        Ok(None)
    }

    pub(super) fn shape(&self) -> &[usize] {
        match self {
            Rows::F32(array) => array.shape(),
            Rows::F64(array) => array.shape(),
        }
    }

    /// The value the caller gave at `component` of row `row`, where the
    /// array is of `float64`, which [`Rows::flat`] narrows to the `f32` the
    /// index stores, and `None` where it is of `float32`.
    fn given(&self, row: usize, component: usize) -> Option<f64> {
        match self {
            Rows::F32(_) => None,
            Rows::F64(array) => {
                let width = array.shape().get(1).copied()?;
                array.as_slice().ok()?.get(row * width + component).copied()
            }
        }
    }

    /// Every value, row after row, refusing an array whose rows are not
    /// `dim` wide with `BatchArrayShape`. The array is read in place, since
    /// [`Rows::of`] holds it C-ordered and aligned.
    pub(super) fn flat(&self, dim: usize) -> Result<Cow<'_, [f32]>, PyEngineError> {
        let shape = self.shape();
        if shape.len() != 2 || shape[1] != dim {
            // The array can change while a record is written.
            let shape = shape.to_vec();
            error!(
                operation = "parse_numpy",
                error = "shape_mismatch",
                expected_shape = format!("(N, {})", dim),
                actual_shape = format!("{:?}", shape),
                "NumPy array shape validation failed"
            );
            return Err(Error::BatchArrayShape { dim, shape }.into());
        }
        Ok(match self {
            Rows::F32(array) => Cow::Borrowed(array.as_slice()?),
            Rows::F64(array) => Cow::Owned(narrowed(array.as_slice()?)),
        })
    }
}

/// A row of an array as a vector of its own, what the screen says of it, and,
/// where that refuses a value of a `float64` array, the value the caller gave.
type ScreenedRow = (Vec<f32>, Screen, Option<f64>);

/// `array` as a C-ordered and aligned array of the same values, borrowed for
/// reading: `array` itself where it is one, and otherwise NumPy's copy of it
/// through `numpy.require` with the requirements `C`, `A` and `E`, an `ndarray`
/// that is C-ordered and aligned, so its slice holds its values in row
/// order whatever its layout in memory, a Fortran-ordered, a strided, a
/// reversed or an unaligned array among them. `ascontiguousarray` hands back
/// a C-ordered array that is not aligned as it is, and its buffer cannot be
/// read as a slice. `add`, `search` and `query` read an array's buffer only
/// where it is C-ordered and aligned, and read this copy of it where it is
/// not. An array that another extension module has borrowed for writing cannot
/// be borrowed for reading, and raises `RuntimeError`.
pub(super) fn c_ordered<'py, T: numpy::Element, D: numpy::ndarray::Dimension>(
    array: &Bound<'py, PyArray<T, D>>,
) -> PyResult<PyReadonlyArray<'py, T, D>> {
    let py = array.py();
    let array = if array.is_c_contiguous() && array.is_aligned() {
        array.clone()
    } else {
        py.import(names::numpy(py))?
            .call_method1(names::require(py), (array, py.None(), ["C", "A", "E"]))?
            .cast_into::<PyArray<T, D>>()?
    };
    array.try_readonly().map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
            "the array is borrowed for writing by another extension module, so call again once \
             that module has released it, or pass a copy of the array",
        )
    })
}

/// `array` itself, where its values are not floating point values in the
/// byte order that is not the machine's, and NumPy's C-ordered copy of it in
/// the machine's byte order where they are, so that `add` reads a `float32`
/// or `float64` array in either byte order, as `search` reads one.
fn in_native_order<'py>(array: &Bound<'py, PyUntypedArray>) -> PyResult<Bound<'py, PyAny>> {
    let dtype = array.dtype();
    if dtype.kind() != b'f' || dtype.is_native_byteorder() != Some(false) {
        return Ok(array.clone().into_any());
    }
    let py = array.py();
    let native = dtype.call_method1(names::newbyteorder(py), ("=",))?;
    py.import(names::numpy(py))?
        .call_method1(names::ascontiguousarray(py), (array, native))
}

/// The dtype of `value`, as NumPy writes it, where `value` is an array whose
/// dtype does not hold real numbers, and `None` where it is no array or its
/// dtype does.
///
/// The dtypes that hold real numbers are the signed and the unsigned integer
/// dtypes and the floating point dtypes, of any width and in either byte
/// order. An array of any other dtype, complex, boolean, object, bytes,
/// string, date, time span, structured or one another library defines, is
/// refused wherever `add`, `search`, `query` and `explain` read a vector or
/// sparse weights, before any of its values is read. An array these read
/// other than in place is read value by value through `conversion::Real` or
/// `conversion::Real32`, which read each value through Python's float
/// protocol and refuse a NumPy complex value.
pub(super) fn unreal_dtype(value: &Bound<PyAny>) -> Option<String> {
    let dtype = value.cast::<PyUntypedArray>().ok()?.dtype();
    match dtype.kind() {
        b'i' | b'u' | b'f' => None,
        _ => Some(dtype.to_string()),
    }
}

/// The refusal of `vector`, the query `search` takes, where it is an array
/// whose dtype does not hold real numbers, or a sequence of vectors one of
/// which is such an array, named by its position; see [`unreal_dtype`] and
/// [`unreal_row`]. A sequence is any value other than a `str` that PyO3
/// reads as one, since `search` reads a batch through PyO3.
pub(super) fn unreal_query(vector: &Bound<PyAny>) -> Option<PyErr> {
    if let Some(dtype) = unreal_dtype(vector) {
        return Some(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
            "search expected 'vector' to be an array of an integer or floating dtype, got an \
             array of dtype {}",
            dtype
        )));
    }
    let row = if let Ok(list) = vector.cast::<PyList>() {
        unreal_row(list.iter())
    } else if let Ok(tuple) = vector.cast::<PyTuple>() {
        unreal_row(tuple.iter())
    } else if vector.cast::<PyUntypedArray>().is_ok() {
        // Every vector of an array holds the array's dtype, held above.
        None
    } else {
        vector
            .extract::<Items<Bound<PyAny>>>()
            .ok()
            .and_then(|Items(items)| unreal_row(items.into_iter()))
    };
    row.map(|(position, dtype)| {
        PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
            "search expected vector {} of the batch to be an array of an integer or floating \
             dtype, got an array of dtype {}",
            position, dtype
        ))
    })
}

/// The position and the dtype of the first of `items`, the items of a
/// sequence, that is an array of one or more dimensions whose dtype does not
/// hold real numbers, where the first item can be a vector of a batch, so
/// that the items are the vectors of a batch; see [`stands_as_a_row`]. Where
/// it cannot, the items are the values of one vector, each read as a number,
/// and none is read as a vector.
fn unreal_row<'py>(items: impl Iterator<Item = Bound<'py, PyAny>>) -> Option<(usize, String)> {
    let mut items = items.peekable();
    if !items.peek().is_some_and(stands_as_a_row) {
        return None;
    }
    items.enumerate().find_map(|(position, item)| {
        if !stands_as_a_row(&item) {
            return None;
        }
        unreal_dtype(&item).map(|dtype| (position, dtype))
    })
}

/// Whether `item` of a sequence can be one vector of a batch: an array of
/// one or more dimensions, or a value other than an array or a `str` that
/// PyO3 reads as a sequence, as `search` reads each vector of a batch.
fn stands_as_a_row(item: &Bound<PyAny>) -> bool {
    if item.is_instance_of::<PyList>() || item.is_instance_of::<PyTuple>() {
        return true;
    }
    match item.cast::<PyUntypedArray>() {
        Ok(array) => array.ndim() > 0,
        Err(_) => item.extract::<Items<Bound<PyAny>>>().is_ok(),
    }
}

/// Every value of `values` narrowed to `f32`, the rounding `extract::<f32>`
/// applies to each element.
#[expect(
    clippy::cast_possible_truncation,
    reason = "a value narrowed to the f32 the index stores, not an offset, a count, an index or an id"
)]
fn narrowed(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&value| value as f32).collect()
}

/// Every value of `values` narrowed to `f32`, or the first, by index, that
/// is finite and that a float32 holds as an infinity, with the value given
/// and the infinity.
pub(super) fn narrowed_finite(values: &[f64]) -> Result<Vec<f32>, (usize, f64, f32)> {
    let held = narrowed(values);
    match held
        .iter()
        .zip(values)
        .position(|(held, given)| given.is_finite() && !held.is_finite())
    {
        Some(index) => Err((index, values[index], held[index])),
        None => Ok(held),
    }
}

/// The refusal of `vector`, the query `search` takes, which reads neither as
/// a batch nor as one vector; see [`refused_vector`].
pub(super) fn refused_query(error: PyErr, vector: &Bound<PyAny>) -> PyErr {
    let batch = is_list_or_tuple(vector)
        && vector
            .get_item(0)
            .is_ok_and(|first| stands_as_a_row(&first));
    refused_vector(
        error,
        vector,
        "search expected 'vector' to be a list of numbers, a list of vectors or an array of one \
         or two dimensions",
        if batch { 2 } else { 1 },
    )
}

/// The refusal of `vector`, a query that does not read. `expected` names the
/// argument and what it takes, and `depth` is 1 for one vector and 2 for a
/// batch of them. `error` is what reading it raised, and one that is not a
/// `TypeError` is returned as it is.
pub(super) fn refused_vector(
    error: PyErr,
    vector: &Bound<PyAny>,
    expected: &str,
    depth: usize,
) -> PyErr {
    if !error.is_instance_of::<pyo3::exceptions::PyTypeError>(vector.py()) {
        return error;
    }
    PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
        "{}, got {}",
        expected,
        is_list_or_tuple(vector)
            .then(|| unread_part(vector, depth))
            .flatten()
            .unwrap_or_else(|| array_or_type(vector))
    ))
}

/// Whether `value` is a list or a tuple. The refusal of a query asks no other
/// value for its items, since asking can change it, as indexing a
/// `defaultdict` adds the key.
fn is_list_or_tuple(value: &Bound<PyAny>) -> bool {
    value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>()
}

/// What in `value` does not read, in the words of a refusal, and none where
/// all of it reads: as a number where `depth` is 0, as a vector where it is 1
/// and as a batch of vectors where it is 2. A list or a tuple is named by the
/// first of its items that does not read, and any other value by
/// [`array_or_type`]. An array whose dimensions are not `depth` does not
/// read, and none of its values is asked for.
fn unread_part(value: &Bound<PyAny>, depth: usize) -> Option<String> {
    let array = value.cast::<PyUntypedArray>();
    if array.is_ok_and(|array| array.ndim() != depth) {
        return Some(array_or_type(value));
    }
    if depth == 0 {
        let read = value.extract::<Real32>();
        return read.is_err().then(|| array_or_type(value));
    }
    let Ok(Items(items)) = value.extract::<Items<Bound<PyAny>>>() else {
        return Some(array_or_type(value));
    };
    let (position, part) = items
        .iter()
        .enumerate()
        .find_map(|(position, item)| Some((position, unread_part(item, depth - 1)?)))?;
    Some(if value.is_instance_of::<PyList>() {
        format!("a list whose item {} is {}", position, part)
    } else if value.is_instance_of::<PyTuple>() {
        format!("a tuple whose item {} is {}", position, part)
    } else {
        array_or_type(value)
    })
}

/// The value the caller gave at `index` of `vector`, a list, a tuple or a
/// one dimensional array, read as a float64, where it reads as one and is not
/// finite as a float32.
pub(super) fn given_at(vector: &Bound<PyAny>, index: usize) -> Option<f64> {
    let given = vector.get_item(index).ok()?.extract::<f64>().ok()?;
    (!narrowed(&[given])[0].is_finite()).then_some(given)
}

/// `error` with the value the caller gave where it is a refusal of a query
/// value that is not finite, read from `vector`, the query or the batch the
/// caller handed over, for its words to name. Any other error is returned as
/// it is.
pub(super) fn with_given(mut error: Error, vector: &Bound<PyAny>) -> Error {
    match &mut error {
        Error::SearchVectorNotFinite { index, given, .. } => *given = given_at(vector, *index),
        Error::BatchVectorNotFinite {
            position,
            index,
            given,
            ..
        } => {
            *given = vector
                .get_item(*position)
                .ok()
                .and_then(|row| given_at(&row, *index));
        }
        _ => {}
    }
    error
}

/// The value the caller gave at `index` of the first dense arm of `arms`
/// whose value there is not finite as a float32. The check of a query's
/// arms takes them in order and stops at the first it refuses, so that is
/// the arm a refusal at `index` names. The vector is read from what an arm
/// stores. Indexing a `defaultdict` adds the key.
pub(super) fn refused_arm_value(arms: &Bound<PyAny>, index: usize) -> Option<f64> {
    arms.try_iter().ok()?.flatten().find_map(|arm| {
        let vector = arm.cast::<PyDict>().ok()?.get_item("vector").ok()??;
        given_at(&vector, index)
    })
}

/// Whether `value` is shaped as one vector: a sequence other than a string,
/// or a NumPy array. What `add` reads as a vector, so a value of this shape
/// that is not one is that record's error, and a value of any other shape is
/// not a record at all.
fn shaped_as_a_vector(value: &Bound<PyAny>) -> bool {
    if value.is_instance_of::<PyString>() || value.is_instance_of::<PyBytes>() {
        return false;
    }
    value.cast::<PySequence>().is_ok() || value.cast::<PyUntypedArray>().is_ok()
}

/// The refusal of `value`, a record's vector, where it is no vector whatever
/// the values it holds: an array of other than one dimension, or a value that
/// is not [`shaped_as_a_vector`]. `error` is what reading it raised, and there
/// is no such refusal where that is not a `TypeError`.
fn no_vector(value: &Bound<PyAny>, error: &PyErr) -> Option<String> {
    if !error.is_instance_of::<pyo3::exceptions::PyTypeError>(value.py()) {
        return None;
    }
    if let Ok(array) = value.cast::<PyUntypedArray>() {
        return (array.ndim() != 1).then(|| {
            format!(
                "TypeError: the vector is an array of {} dimensions, and a vector has one, so \
                 pass an array of one dimension.",
                array.ndim()
            )
        });
    }
    (!shaped_as_a_vector(value)).then(|| {
        format!(
            "TypeError: the vector is of type {}, and a vector is a list of numbers or an array \
             of one dimension.",
            type_name(value)
        )
    })
}

/// The refusal of `value`, given to `add` by itself, where it is an array of
/// two or more dimensions. Called for a value that neither [`Rows::of`] takes
/// nor `extract_single_vector_safe` reads.
fn refused_rows(value: &Bound<PyAny>) -> Option<String> {
    let array = value.cast::<PyUntypedArray>().ok()?;
    (array.ndim() > 1).then(|| {
        format!(
            "TypeError: the array has {} dimensions and dtype {}, and add() reads a two \
             dimensional array of float32 or float64, so convert it to one.",
            array.ndim(),
            array.dtype()
        )
    })
}

/// What `value` is, for a refusal: an array by its dimensions and its dtype,
/// and any other value by its type.
fn array_or_type(value: &Bound<PyAny>) -> String {
    match value.cast::<PyUntypedArray>() {
        Ok(array) => format!(
            "an array of {} dimension{} and dtype {}",
            array.ndim(),
            if array.ndim() == 1 { "" } else { "s" },
            array.dtype()
        ),
        Err(_) => type_name(value),
    }
}

/// What a record dict holds under each key that `add` reads.
struct RecordItems<'py> {
    id: Option<Bound<'py, PyAny>>,
    /// The vector, with the key it is under.
    vector: Option<(&'static str, Bound<'py, PyAny>)>,
    metadata: Option<Bound<'py, PyAny>>,
    sparse: Option<Bound<'py, PyAny>>,
    text: Option<Bound<'py, PyAny>>,
}

impl<'py> RecordItems<'py> {
    /// The items of `dict`, its vector under the first of `vector_keys` that
    /// it holds.
    fn of(dict: &Bound<'py, PyDict>, vector_keys: [&'static str; 2]) -> Self {
        let item = |key: &str| dict.get_item(key).ok().flatten();
        RecordItems {
            id: item("id"),
            vector: vector_keys
                .into_iter()
                .find_map(|key| Some((key, item(key)?))),
            metadata: item("metadata"),
            sparse: item("sparse"),
            text: item("text"),
        }
    }

    /// The keys the items were found under, for [`UnreadKeys::collect`].
    fn keys(&self) -> [Option<&'static str>; 5] {
        [
            self.id.as_ref().map(|_| "id"),
            self.vector.as_ref().map(|(key, _)| *key),
            self.metadata.as_ref().map(|_| "metadata"),
            self.sparse.as_ref().map(|_| "sparse"),
            self.text.as_ref().map(|_| "text"),
        ]
    }

    /// The record's metadata, read by `metadata_entry`, and none where the
    /// key is absent.
    fn metadata(&self) -> Result<HashMap<String, Value>, String> {
        match &self.metadata {
            Some(entry) => metadata_entry(entry),
            None => Ok(HashMap::new()),
        }
    }

    /// The record's sparse half.
    fn sparse(&self) -> Result<SparseInput, String> {
        sparse_input(self.sparse.as_ref(), self.text.as_ref())
    }
}

/// How many keys the warning of [`UnreadKeys`] names.
const UNREAD_KEYS_NAMED: usize = 5;

/// The keys that `add` does not read in the dicts of one call.
#[derive(Default)]
pub(super) struct UnreadKeys {
    /// Each key once, as Python writes it.
    keys: BTreeSet<String>,
    /// Whether the call's dict is a batch rather than a record.
    of_batch: bool,
}

impl UnreadKeys {
    /// Collect each key of `dict` that is not one of `read`, the keys of it
    /// that `add` reads. A key whose own words raise is named by its type.
    fn collect(&mut self, dict: &Bound<PyDict>, read: [Option<&str>; 5]) {
        if dict.len() == read.iter().flatten().count() {
            return;
        }
        for key in dict.keys() {
            let is_read = key
                .cast::<PyString>()
                .is_ok_and(|key| key.to_str().is_ok_and(|key| read.contains(&Some(key))));
            if !is_read {
                self.keys.insert(match key.repr() {
                    Ok(written) => written.to_string_lossy().into_owned(),
                    Err(_) => format!("of type {}", type_name(&key)),
                });
            }
        }
    }

    /// Give the call's one warning, at the caller's line, where a dict holds
    /// a key that `add` does not read. It names the first
    /// `UNREAD_KEYS_NAMED` keys in order and counts the others.
    pub(super) fn warn(&self, py: Python<'_>) -> PyResult<()> {
        if self.keys.is_empty() {
            return Ok(());
        }
        let mut named: Vec<String> = self.keys.iter().take(UNREAD_KEYS_NAMED).cloned().collect();
        let others = self.keys.len() - named.len();
        if others > 0 {
            named.push(format!("{} more", others));
        }
        let (keys, under) = if self.keys.len() == 1 {
            ("key", "it")
        } else {
            ("keys", "them")
        };
        let (dict, fields, metadata) = if self.of_batch {
            (
                "batch",
                "'ids', one of 'vectors', 'embeddings' and 'values', one of 'metadatas' and \
                 'metadata', 'sparse' and 'texts'",
                "metadatas",
            )
        } else {
            (
                "record",
                "'id', one of 'vector' and 'values', 'metadata', 'sparse' and 'text'",
                "metadata",
            )
        };
        let message = format!(
            "add() does not read the {} {} of a {}, so nothing under {} is stored. The keys of \
             a {} are {}. Use one of these names, or put the data in '{}'.",
            keys,
            joined(&named),
            dict,
            under,
            dict,
            fields,
            metadata
        );
        // A key's own words can hold a nul, which a warning cannot.
        let message = std::ffi::CString::new(message.replace('\0', "\\x00"))
            .expect("every nul of the message is replaced");
        PyErr::warn(
            py,
            &py.get_type::<pyo3::exceptions::PyUserWarning>(),
            &message,
            1,
        )
    }
}

/// `names` as a sentence lists them, being `a`, `a and b` or `a, b and c`.
fn joined(names: &[String]) -> String {
    match names.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{} and {}", rest.join(", "), last),
        Some((last, _)) => last.clone(),
        None => String::new(),
    }
}

/// The keys a batch dict carries and a record dict does not.
const BATCH_KEYS: [&str; 5] = ["ids", "vectors", "embeddings", "metadatas", "texts"];

/// Whether `dict` is one record rather than a batch. A dict that carries
/// `id` is one record where it carries `values` or `vector` as well. A dict
/// that carries no `id` is one record where it carries none of the keys only
/// a batch carries, and its `values` holds one vector, or it carries
/// `vector` and no `values`. A batch's `values` is a list of vectors, so a
/// dict whose `values` holds one vector is read as no batch.
fn is_one_record(dict: &Bound<PyDict>) -> bool {
    let has = |key: &str| dict.contains(key).unwrap_or(false);
    if has("id") {
        return has("values") || has("vector");
    }
    if BATCH_KEYS.iter().any(|key| has(key)) {
        return false;
    }
    match dict.get_item("values").ok().flatten() {
        Some(values) => holds_one_vector(&values),
        None => has("vector"),
    }
}

/// Whether `value` is one vector rather than a list of vectors: a one
/// dimensional array, or a value other than an array or a `str` that PyO3
/// reads as a sequence, as the vector of a record with an `id` is read,
/// whose first item is not shaped as a vector.
fn holds_one_vector(value: &Bound<PyAny>) -> bool {
    if let Ok(array) = value.cast::<PyUntypedArray>() {
        return array.ndim() == 1;
    }
    let first = if let Ok(list) = value.cast::<PyList>() {
        list.get_item(0).ok()
    } else if let Ok(tuple) = value.cast::<PyTuple>() {
        tuple.get_item(0).ok()
    } else {
        value
            .extract::<Items<Bound<PyAny>>>()
            .ok()
            .and_then(|Items(items)| items.into_iter().next())
    };
    first.is_some_and(|item| !shaped_as_a_vector(&item))
}

/// The name of `value`'s type, for a refusal.
fn type_name(value: &Bound<PyAny>) -> String {
    value
        .get_type()
        .name()
        .map(|name| name.to_string())
        .unwrap_or_default()
}

/// The words `errors` names a record's metadata with where it does not
/// convert, after the record's label.
fn metadata_error(e: PyErr) -> String {
    format!("Metadata error: {}", e)
}

/// A record's metadata entry, read by the one rule every shape keeps: a
/// dict converted key by key, a string kept under `text`, any other value
/// kept under `value`, and `None` as no metadata. Every value is held to
/// `conversion::metadata_value`'s rule, so the converted value is a string
/// exactly where the entry is one. An entry that does not convert, through a
/// key that is not a string, a value nested past
/// `conversion::MAX_VALUE_DEPTH` levels, counting the record's mapping as
/// level one, or a value the rule refuses, is the record's error.
fn metadata_entry(entry: &Bound<PyAny>) -> Result<HashMap<String, Value>, String> {
    if entry.is_none() {
        return Ok(HashMap::new());
    }
    let converted = match entry.cast::<PyDict>() {
        Ok(mapping) => python_dict_to_value_map(mapping),
        Err(_) => metadata_value(entry).map(|value| {
            let key = if value.is_string() { "text" } else { "value" };
            HashMap::from([(key.to_string(), value)])
        }),
    };
    converted.map_err(metadata_error)
}

/// What a batch dict carries its vectors under, and as what.
enum BatchVectors<'py> {
    List(Bound<'py, PyList>),
    Rows(Rows<'py>),
}

impl BatchVectors<'_> {
    /// How many records the batch holds.
    fn count(&self) -> usize {
        match self {
            BatchVectors::List(list) => list.len(),
            BatchVectors::Rows(rows) => rows.shape().first().copied().unwrap_or(0),
        }
    }
}

impl HNSWIndex {
    /// Parse input data into records with error collection
    ///
    /// Two error channels, and which one a mistake takes is the distinction
    /// this function exists to draw. A bad record is collected into `errors`
    /// and reported through `AddResult`, because the other records in the
    /// batch are still what the caller asked for. Each refused record is
    /// named once, so the records parsed and the errors collected number the
    /// records the input holds, which is the count `vector_shape` reports. A
    /// malformed call raises before anything is inserted, because there is no
    /// record set to report against: an input that is none of the formats, a
    /// list holding an item that is neither a record dict nor a vector, a
    /// batch dict with no vector field or with one of the wrong type, a
    /// parallel array that is not a list or not the vectors' length, and a
    /// two dimensional array whose rows are not the index's width.
    ///
    /// The keys that no field reads come back beside the two, for `add` to
    /// name in its warning; see [`UnreadKeys`].
    pub(super) fn parse_input_data(
        &self,
        data: &Bound<PyAny>,
    ) -> PyResult<(Vec<Parsed>, Vec<String>, UnreadKeys)> {
        let mut parsed_vectors = Vec::new();
        let mut errors = Vec::new();
        let mut unread = UnreadKeys::default();

        first_use::numpy(data.py())?;
        if let Ok(dict) = data.cast::<PyDict>() {
            self.parse_dict_input_safe(dict, &mut parsed_vectors, &mut errors, &mut unread)?;
        } else if let Ok(list) = data.cast::<PyList>() {
            let list = list.get_slice(0, list.len());
            self.parse_list_input_safe(&list, &mut parsed_vectors, &mut errors, &mut unread)?;
        } else if let Some(rows) = Rows::of(data)? {
            self.parse_numpy_input_safe(&rows, &mut parsed_vectors, &mut errors)?;
        } else if shaped_as_a_vector(data) {
            // Single vector
            match self.extract_single_vector_safe(data) {
                Ok(vector) => {
                    parsed_vectors
                        .push(Parsed::generated_dense("single_vector".to_string(), vector));
                }
                Err(e) => {
                    let refused = refused_rows(data).unwrap_or(e);
                    errors.push(format!("Single vector error: {}", refused));
                }
            }
        } else {
            error!(
                operation = "add_vectors",
                error = "unrecognised_input",
                input_type = %type_name(data),
                "Input is none of the formats add takes"
            );
            return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                "add() takes a record dict, a list of records, a dict of parallel arrays, a \
                 two dimensional array or one vector, and got {}",
                type_name(data)
            )));
        }

        Ok((parsed_vectors, errors, unread))
    }

    /// Safe dictionary parsing that collects errors
    ///
    /// Returns `Err` for the rules a batch dict is held to as a whole, being
    /// its vector field and its parallel arrays. Every failure of one record
    /// is collected.
    fn parse_dict_input_safe(
        &self,
        dict: &Bound<PyDict>,
        parsed_vectors: &mut Vec<Parsed>,
        errors: &mut Vec<String>,
        unread: &mut UnreadKeys,
    ) -> PyResult<()> {
        let dict = &copy_of(dict)?;
        // A record dict alone, read as one record; see `is_one_record`.
        if is_one_record(dict) {
            let record = RecordItems::of(dict, ["values", "vector"]);
            unread.collect(dict, record.keys());
            // Single object format
            let vector_result = match &record.vector {
                Some((_, item)) => self.extract_single_vector_safe(item),
                None => Err("Missing 'vector' or 'values' key".to_string()),
            };

            match vector_result {
                Ok(vector) => {
                    let provided = match record_id(record.id.clone()) {
                        Ok(provided) => provided,
                        Err(e) => {
                            errors.push(format!("Vector single_object: {}", e));
                            return Ok(());
                        }
                    };

                    let generated = provided.is_none();
                    let name = provided.unwrap_or_else(|| "single_object".to_string());
                    let metadata = match record.metadata() {
                        Ok(metadata) => metadata,
                        Err(e) => {
                            errors.push(format!("Vector {}: {}", name, e));
                            return Ok(());
                        }
                    };

                    match record.sparse() {
                        Ok(sparse) => parsed_vectors.push(Parsed {
                            name,
                            vector,
                            metadata,
                            sparse,
                            generated,
                        }),
                        Err(e) => errors.push(format!("Vector {}: {}", name, e)),
                    }
                }
                Err(e) => {
                    let id = record
                        .id
                        .and_then(|id_item| id_item.extract::<String>().ok())
                        .unwrap_or_else(|| "single_object".to_string());

                    errors.push(format!("Vector {}: {}", id, e));
                }
            }
        } else {
            // Batch format. The vector field and the parallel arrays are held
            // to their rules before any record is parsed, and a breach raises
            // rather than being collected. Everything else the batch can get
            // wrong is a property of one record and is reported per record.
            copy_lists(dict)?;
            let (vector_field, vectors) = Self::batch_vectors(dict)?;
            self.check_batch_lengths(dict, vector_field, vectors.count())?;
            let held = |key: &'static str| dict.contains(key).unwrap_or(false).then_some(key);
            unread.of_batch = true;
            unread.collect(
                dict,
                [
                    held("ids"),
                    Some(vector_field),
                    held("metadatas").or_else(|| held("metadata")),
                    held("sparse"),
                    held("texts"),
                ],
            );
            match vectors {
                BatchVectors::List(list) => {
                    self.process_vector_list(&list, dict, parsed_vectors, errors)?
                }
                BatchVectors::Rows(rows) => {
                    self.parse_numpy_with_context(&rows, dict, parsed_vectors, errors)?
                }
            }
        }

        Ok(())
    }

    /// The field a batch dict carries its vectors under, and the vectors.
    ///
    /// The first of `vectors`, `embeddings` and `values` the dict holds is the
    /// field. Under `vectors` or `embeddings` it is a list of vectors or a two
    /// dimensional array of `f32` or `f64`, and under `values` a list. A dict
    /// holding none of the three raises `ValueError`, a field of any other
    /// type under the first two raises `TypeError` naming the field, and one
    /// under `values` raises `ValueError`.
    fn batch_vectors<'py>(
        dict: &Bound<'py, PyDict>,
    ) -> PyResult<(&'static str, BatchVectors<'py>)> {
        for field in ["vectors", "embeddings", "values"] {
            let Some(item) = dict.get_item(field)? else {
                continue;
            };
            if let Ok(list) = item.cast::<PyList>() {
                return Ok((field, BatchVectors::List(list.clone())));
            }
            if field == "values" {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "values field must be a list in batch format",
                ));
            }
            if let Some(rows) = Rows::of(&item)? {
                return Ok((field, BatchVectors::Rows(rows)));
            }
            return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                "add expected '{}' to be a list of vectors or a two dimensional array of \
                 float32 or float64, got {}",
                field,
                array_or_type(&item)
            )));
        }
        Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Missing vector data. A record holds its vector under 'vector' or 'values', and a \
             batch holds its vectors under 'vectors', 'embeddings' or 'values'.",
        ))
    }

    /// The rule on a batch's parallel arrays, which raises rather than
    /// counting an error
    ///
    /// A batch dict pairs its arrays by position, so `ids[i]` names `vectors[i]`
    /// and `metadatas[i]` describes it. Nothing in the shape says how long each
    /// is, so arrays of two lengths raise here rather than being paired as far
    /// as the shorter one reaches.
    ///
    /// It raises rather than rejecting a record, because which record the caller
    /// meant is unrecoverable. A short `ids` does not say whether the trailing
    /// vectors were surplus or the ids were, and a per-record rejection would
    /// have to guess. Every other mistake `add` reports is a property of one
    /// record, and the surrounding records are still what the caller asked for.
    ///
    /// A parallel array that is not a list loses the pairing by another route,
    /// and raises `TypeError` naming the field, under every field. Only a list
    /// keeps the pairing by position, so a tuple or an `ndarray` under any
    /// field is refused whole, before any record takes an id or loses its
    /// metadata.
    fn check_batch_lengths(
        &self,
        dict: &Bound<PyDict>,
        vector_field: &str,
        vector_count: usize,
    ) -> PyResult<()> {
        // 'metadata' is read as a spelling of 'metadatas' by both batch parsers,
        // and only where 'metadatas' is absent, so it is checked under the same
        // rule and only in the same case.
        let metadata_field = if dict.get_item("metadatas")?.is_some() {
            "metadatas"
        } else {
            "metadata"
        };

        // `sparse` and `texts` are the sparse half's parallel arrays, held to
        // the same rule.
        for (field, singular) in [
            ("ids", "id"),
            (metadata_field, "metadata entry"),
            ("sparse", "sparse vector"),
            ("texts", "text"),
        ] {
            let Some(item) = dict.get_item(field)? else {
                continue;
            };
            let Ok(list) = item.cast::<PyList>() else {
                let tail = if field == "ids" {
                    "and with 'ids' left out every record takes a generated id".to_string()
                } else if field == metadata_field {
                    "with None for a record that carries no metadata".to_string()
                } else {
                    "with None for a record that fills the dense space alone".to_string()
                };
                return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                    "add expected '{}' to be a list, got {}. A batch pairs '{}' with '{}' \
                     by position and reads only a list that way, {}.",
                    field,
                    item.get_type().name()?,
                    field,
                    vector_field,
                    tail
                )));
            };
            if list.len() != vector_count {
                let short = if list.len() < vector_count {
                    field
                } else {
                    vector_field
                };
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "add received {} entries under '{}' and {} under '{}'. A batch pairs \
                     them by position, so the two must be the same length, and '{}' is \
                     the short one. Supply one {} per vector, or omit '{}' entirely.",
                    list.len(),
                    field,
                    vector_count,
                    vector_field,
                    short,
                    singular,
                    field
                )));
            }
        }

        Ok(())
    }

    /// The id a batch's `ids` give the record at position `i`, read as a
    /// record dict's `id` is read: none where they give none or `None`
    /// there, and the words of the record's refusal where the entry is not a
    /// `str` or does not encode. See `record_id`.
    fn provided_id(
        ids: Option<&Bound<PyList>>,
        i: usize,
    ) -> PyResult<Result<Option<String>, String>> {
        Ok(match ids {
            Some(ids) if i < ids.len() => record_id(Some(ids.get_item(i)?)),
            _ => Ok(None),
        })
    }

    /// The batch's metadata list, under `metadatas` or else `metadata`, a
    /// list by the time this runs, since `check_batch_lengths` refused any
    /// other type.
    fn batch_metadatas<'py>(dict: &Bound<'py, PyDict>) -> PyResult<Option<Bound<'py, PyList>>> {
        Ok(dict
            .get_item("metadatas")?
            .or_else(|| dict.get_item("metadata").ok().flatten())
            .and_then(|item| item.cast::<PyList>().ok().cloned()))
    }

    /// The metadata a batch gives the record at position `i`, under its list
    /// of vectors or its array alike: its entry as `metadata_entry` reads it,
    /// and none for a record past the list.
    fn batch_metadata(
        metadatas: Option<&Bound<PyList>>,
        i: usize,
    ) -> Result<HashMap<String, Value>, String> {
        let Some(metadatas) = metadatas.filter(|metadatas| i < metadatas.len()) else {
            return Ok(HashMap::new());
        };
        metadata_entry(&metadatas.get_item(i).map_err(metadata_error)?)
    }

    /// Every record of a batch whose vectors are a list, each parsed on its
    /// own, so a refused record is named, by its id or by its position as
    /// `item_N`, and the records after it are parsed as the records before
    /// it were. A record given no id takes a generated id in `add`, once these
    /// checks and its sparse half have passed; see `Parsed`.
    fn process_vector_list(
        &self,
        vectors: &Bound<PyList>,
        dict: &Bound<PyDict>,
        parsed_vectors: &mut Vec<Parsed>,
        errors: &mut Vec<String>,
    ) -> PyResult<()> {
        let ids_list = parallel_list(dict, "ids");
        let metadatas_list = Self::batch_metadatas(dict)?;
        let sparse_list = parallel_list(dict, "sparse");
        let texts_list = parallel_list(dict, "texts");

        for (i, vector_item) in vectors.iter().enumerate() {
            let provided = match Self::provided_id(ids_list.as_ref(), i)? {
                Ok(provided) => provided,
                Err(e) => {
                    errors.push(format!("Vector item_{}: {}", i, e));
                    continue;
                }
            };
            let label = || provided.clone().unwrap_or_else(|| format!("item_{}", i));
            let vector = match self.extract_single_vector_safe(&vector_item) {
                Ok(vector) => vector,
                Err(e) => {
                    errors.push(format!("Vector {}: {}", label(), e));
                    continue;
                }
            };
            let metadata = match Self::batch_metadata(metadatas_list.as_ref(), i) {
                Ok(metadata) => metadata,
                Err(e) => {
                    errors.push(format!("Vector {}: {}", label(), e));
                    continue;
                }
            };
            let sparse = match sparse_input_at(sparse_list.as_ref(), texts_list.as_ref(), i) {
                Ok(sparse) => sparse,
                Err(e) => {
                    errors.push(format!("Vector {}: {}", label(), e));
                    continue;
                }
            };
            let generated = provided.is_none();
            parsed_vectors.push(Parsed {
                name: label(),
                vector,
                metadata,
                sparse,
                generated,
            });
        }

        Ok(())
    }

    /// Each row of an array. The array can change while a record is written, so
    /// all of it is read here.
    fn screened_rows(&self, rows: &Rows<'_>) -> Result<Vec<ScreenedRow>, PyEngineError> {
        let dim = self.inner.dim();
        let flat = rows.flat(dim)?;
        let screened = flat.chunks(dim).enumerate().map(|(i, row)| {
            let screen = self.inner.screen_vector(row);
            let given = match screen {
                Screen::NotFinite { index, .. } => rows.given(i, index),
                _ => None,
            };
            (row.to_vec(), screen, given)
        });
        Ok(screened.collect())
    }

    /// Every record of a batch whose vectors are a two dimensional array,
    /// with the ids, the metadata and the sparse half from the dict, each
    /// parsed on its own as a list batch's record is.
    fn parse_numpy_with_context(
        &self,
        rows: &Rows<'_>,
        dict: &Bound<PyDict>,
        parsed_vectors: &mut Vec<Parsed>,
        errors: &mut Vec<String>,
    ) -> Result<(), PyEngineError> {
        let screened = self.screened_rows(rows)?;
        let num_vectors = screened.len();

        let ids_list = parallel_list(dict, "ids");
        let metadatas_list = Self::batch_metadatas(dict)?;
        // The sparse half's parallel arrays, where the batch carries them.
        let sparse_list = parallel_list(dict, "sparse");
        let texts_list = parallel_list(dict, "texts");

        trace!(
            operation = "parse_numpy_context",
            num_vectors = num_vectors,
            has_ids = ids_list.is_some(),
            has_metadata = metadatas_list.is_some(),
            "Processing vectors with context"
        );

        let mut rejected = 0usize;

        for (i, (raw_vector, screen, given)) in screened.into_iter().enumerate() {
            // The caller's id, which names a rejected row, or the row's
            // position where the batch gives it none.
            let provided_id = match Self::provided_id(ids_list.as_ref(), i)? {
                Ok(provided) => provided,
                Err(e) => {
                    errors.push(format!("Vector row_{}: {}", i, e));
                    rejected += 1;
                    continue;
                }
            };
            let label = || provided_id.clone().unwrap_or_else(|| format!("row_{}", i));

            match screen {
                Screen::Admitted => {}
                Screen::NotFinite {
                    index: component,
                    value,
                } => {
                    error!(
                        operation = "parse_numpy_context",
                        error = "invalid_value",
                        vector_id = %label(),
                        index = component,
                        value = value,
                        "NumPy row contains a non-finite value"
                    );
                    errors.push(format!(
                        "Vector {}: contains invalid value at index {}: {} (must be finite)",
                        label(),
                        component,
                        not_finite_words(value, given)
                    ));
                    rejected += 1;
                    continue;
                }
                Screen::PastBound { norm } => {
                    error!(
                        operation = "parse_numpy_context",
                        error = "past_bound",
                        vector_id = %label(),
                        norm = norm,
                        "NumPy row's norm is past the bound"
                    );
                    errors.push(format!("Vector {}: {}", label(), past_bound_words(norm)));
                    rejected += 1;
                    continue;
                }
            }

            // The record's metadata, read as a list batch reads it.
            let metadata = match Self::batch_metadata(metadatas_list.as_ref(), i) {
                Ok(metadata) => metadata,
                Err(e) => {
                    errors.push(format!("Vector {}: {}", label(), e));
                    rejected += 1;
                    continue;
                }
            };

            let processed_vector = self.inner.process_vector_for_space(raw_vector);

            let generated = provided_id.is_none();
            let name = label();

            trace!(
                operation = "parse_numpy_vector",
                vector_index = i,
                vector_id = %name,
                metadata_keys = metadata.keys().len(),
                "Parsed NumPy vector with context"
            );

            match sparse_input_at(sparse_list.as_ref(), texts_list.as_ref(), i) {
                Ok(sparse) => parsed_vectors.push(Parsed {
                    name,
                    vector: processed_vector,
                    metadata,
                    sparse,
                    generated,
                }),
                Err(e) => {
                    errors.push(format!("Vector {}: {}", name, e));
                    rejected += 1;
                }
            }
        }

        trace!(
            operation = "parse_numpy_context_complete",
            parsed_count = num_vectors - rejected,
            rejected_count = rejected,
            "NumPy parsing completed"
        );
        Ok(())
    }

    /// Safe list parsing that collects errors instead of failing immediately
    ///
    /// Each item is a record dict or a vector. An item of any other shape
    /// raises `TypeError` naming its position, before any item is parsed or
    /// takes a generated id. A list whose first item is a number is one vector,
    /// so the refusal says how to give one.
    fn parse_list_input_safe(
        &self,
        list: &Bound<PyList>,
        parsed_vectors: &mut Vec<Parsed>,
        errors: &mut Vec<String>,
        unread: &mut UnreadKeys,
    ) -> PyResult<()> {
        for (item_index, item) in list.iter().enumerate() {
            if item.cast::<PyDict>().is_err() && !shaped_as_a_vector(&item) {
                let one_vector = if item_index == 0 && item.extract::<Real32>().is_ok() {
                    ". To add one vector, put it in a list of its own."
                } else {
                    ""
                };
                return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                    "add() takes a list whose items are record dicts or vectors, and item {} \
                     is {}{}",
                    item_index,
                    type_name(&item),
                    one_vector
                )));
            }
        }
        for (item_index, item) in list.iter().enumerate() {
            if let Ok(item_dict) = item.cast::<PyDict>() {
                let record = RecordItems::of(item_dict, ["vector", "values"]);
                unread.collect(item_dict, record.keys());
                // Extract vector safely
                let vector_result = match &record.vector {
                    Some((_, item)) => self.extract_single_vector_safe(item),
                    None => Err("Missing 'vector' or 'values' key in item".to_string()),
                };

                match vector_result {
                    Ok(vector) => {
                        let provided = match record_id(record.id.clone()) {
                            Ok(provided) => provided,
                            Err(e) => {
                                errors.push(format!("Vector item_{}: {}", item_index, e));
                                continue;
                            }
                        };

                        let generated = provided.is_none();
                        let name = provided.unwrap_or_else(|| format!("item_{}", item_index));
                        let metadata = match record.metadata() {
                            Ok(metadata) => metadata,
                            Err(e) => {
                                errors.push(format!("Vector {}: {}", name, e));
                                continue;
                            }
                        };

                        match record.sparse() {
                            Ok(sparse) => parsed_vectors.push(Parsed {
                                name,
                                vector,
                                metadata,
                                sparse,
                                generated,
                            }),
                            Err(e) => errors.push(format!("Vector {}: {}", name, e)),
                        }
                    }
                    Err(e) => {
                        // The id where it extracts as a `String`, else `item_N`
                        let id = record
                            .id
                            .and_then(|id_item| id_item.extract::<String>().ok())
                            .unwrap_or_else(|| format!("item_{}", item_index));

                        errors.push(format!("Vector {}: {}", id, e));
                    }
                }
            } else {
                // Direct vector item
                match self.extract_single_vector_safe(&item) {
                    Ok(vector) => {
                        parsed_vectors.push(Parsed::generated_dense(
                            format!("item_{}", item_index),
                            vector,
                        ));
                    }
                    Err(e) => {
                        errors.push(format!("Item {}: {}", item_index, e));
                    }
                }
            }
        }
        Ok(())
    }

    /// A bare two dimensional array, one record a row, each under a generated
    /// id. A row holding a value that is not finite, or under l2, dot or l1 a
    /// row whose norm passes the bound, is that row's error, named by its
    /// position, and takes no id.
    fn parse_numpy_input_safe(
        &self,
        rows: &Rows<'_>,
        parsed_vectors: &mut Vec<Parsed>,
        errors: &mut Vec<String>,
    ) -> Result<(), PyEngineError> {
        for (i, (raw_vector, screen, given)) in self.screened_rows(rows)?.into_iter().enumerate() {
            // A bare array carries no ids, so a rejected row is named by its
            // position and no id is generated for it.
            match screen {
                Screen::Admitted => {}
                Screen::NotFinite {
                    index: component,
                    value,
                } => {
                    error!(
                        operation = "parse_numpy",
                        error = "invalid_value",
                        row = i,
                        index = component,
                        value = value,
                        "NumPy row contains a non-finite value"
                    );
                    errors.push(format!(
                        "Vector row_{}: contains invalid value at index {}: {} (must be finite)",
                        i,
                        component,
                        not_finite_words(value, given)
                    ));
                    continue;
                }
                Screen::PastBound { norm } => {
                    error!(
                        operation = "parse_numpy",
                        error = "past_bound",
                        row = i,
                        norm = norm,
                        "NumPy row's norm is past the bound"
                    );
                    errors.push(format!("Vector row_{}: {}", i, past_bound_words(norm)));
                    continue;
                }
            }

            let processed_vector = self.inner.process_vector_for_space(raw_vector);
            parsed_vectors.push(Parsed::generated_dense(
                format!("row_{}", i),
                processed_vector,
            ));
        }

        Ok(())
    }

    /// One record's vector, checked and processed for the space, with a
    /// failure returned as words `add` reports against the record.
    ///
    /// The NumPy branch reads the values out of the array's buffer, or out of
    /// a C-ordered and aligned copy where the array is not one, and every
    /// branch holds the vector to the same `Collection::screen_vector`, since
    /// a NaN that reaches the graph degrades every later query rather than
    /// only the one that carried it.
    fn extract_single_vector_safe(&self, data: &Bound<PyAny>) -> Result<Vec<f32>, String> {
        let vector = if let Ok(array1d) = data.cast::<PyArray1<f32>>() {
            c_ordered(array1d)
                .map_err(|e| format!("NumPy access error: {}", e))?
                .as_slice()
                .map_err(|e| format!("NumPy access error: {}", e))?
                .to_vec()
        } else if let Ok(list) = data.cast::<PyList>() {
            list.iter()
                .map(|item| {
                    item.extract::<Real32>()
                        .map(|Real32(value)| value)
                        .map_err(|e| format!("List item error: {}", e))
                })
                .collect::<Result<Vec<f32>, String>>()?
        } else {
            // An array of a dtype that does not hold real numbers is refused
            // before any value is read; see `unreal_dtype`.
            if let Some(dtype) = unreal_dtype(data) {
                return Err(format!(
                    "TypeError: the vector is an array of dtype {}, and a vector holds real \
                     numbers, so convert it to an array of an integer or floating dtype.",
                    dtype
                ));
            }
            let read = data.extract::<Items<Real32>>();
            Real32::values(read.map_err(|e| {
                no_vector(data, &e).unwrap_or_else(|| format!("Vector extraction error: {}", e))
            })?)
        };

        if vector.is_empty() {
            return Err("Vector cannot be empty".to_string());
        }
        if vector.len() != self.inner.dim() {
            return Err(format!(
                "Vector dimension mismatch: expected {}, got {}",
                self.inner.dim(),
                vector.len()
            ));
        }
        match self.inner.screen_vector(&vector) {
            Screen::Admitted => {}
            Screen::NotFinite { index, value } => {
                return Err(format!(
                    "Vector contains invalid value at index {}: {}",
                    index,
                    not_finite_words(value, given_at(data, index))
                ));
            }
            Screen::PastBound { norm } => {
                return Err(format!("Vector {}", past_bound_words(norm)));
            }
        }

        Ok(self.inner.process_vector_for_space(vector))
    }
}
