//! Conversion between Python objects and the `serde_json::Value` tree the
//! index stores metadata in, and of a search page into the list of dicts
//! Python receives.
//!
//! The index reads Python metadata on the way in, and writes it back on the
//! way out, through the functions here. A load reads no Python object.
//!
//! These are free functions rather than methods. Nothing here reads any field
//! of an index, so nothing here needs one.

use crate::{first_use, names};
use pyo3::conversion::FromPyObjectOwned;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PyString, PyType};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use zeusdb_vector_core::Error;
use zeusdb_vector_hnsw::{FieldRef, QueryHits};

/// A count or a size a call takes, read from a Python integer, with a
/// negative one refused naming the argument. The signatures take `i64`,
/// which is the index-sized integer Python itself reads, so PyO3 refuses an
/// integer past what it holds with `OverflowError` before this runs.
pub(crate) fn count(value: i64, name: &'static str) -> Result<usize, Error> {
    if value < 0 {
        return Err(Error::ArgumentNegative { name, value });
    }
    Ok(usize::try_from(value).unwrap_or(usize::MAX))
}

/// [`count`] for an argument that may be left out.
pub(crate) fn count_if_given(
    value: Option<i64>,
    name: &'static str,
) -> Result<Option<usize>, Error> {
    value.map(|value| count(value, name)).transpose()
}

/// A number a caller gives where the binding reads one through Python's
/// float protocol, read as `f64` extraction reads it, with a NumPy complex
/// number refused as that protocol refuses Python's own `complex`; see
/// [`refuse_numpy_complex`].
pub(crate) struct Real(pub(crate) f64);

impl Real {
    /// The numbers of `read`.
    pub(crate) fn values(read: Items<Real>) -> Vec<f64> {
        read.0.into_iter().map(|Real(value)| value).collect()
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Real {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        refuse_numpy_complex(&obj)?;
        f64::extract(obj).map(Real)
    }
}

/// [`Real`] narrowed to `f32`, as `f32` extraction narrows the `f64` it
/// reads.
pub(crate) struct Real32(pub(crate) f32);

impl Real32 {
    /// The numbers of `read`.
    pub(crate) fn values(read: Items<Real32>) -> Vec<f32> {
        read.0.into_iter().map(|Real32(value)| value).collect()
    }

    /// The numbers of each vector of `read`.
    pub(crate) fn rows(read: Items<Items<Real32>>) -> Vec<Vec<f32>> {
        read.0.into_iter().map(Real32::values).collect()
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Real32 {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        refuse_numpy_complex(&obj)?;
        f32::extract(obj).map(Real32)
    }
}

/// The items of a sequence, read as `Vec` extraction reads them.
///
/// `Vec` extraction takes the room of as many items as the sequence says it
/// has before it reads the first. The room is asked for here first, and a
/// length that memory does not hold raises `MemoryError`, and one that no
/// index reaches `OverflowError`, as Python's `list` does.
pub struct Items<T>(pub(crate) Vec<T>);

impl<'a, 'py, T: FromPyObjectOwned<'py>> FromPyObject<'a, 'py> for Items<T> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let length = match obj.len() {
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyOverflowError>(obj.py()) => {
                return Err(error);
            }
            length => length.unwrap_or(0),
        };
        if Vec::<T>::new().try_reserve_exact(length).is_err() {
            return Err(PyErr::new::<pyo3::exceptions::PyMemoryError, _>(format!(
                "there is no room for the {} items of the sequence",
                length
            )));
        }
        obj.extract().map(Items)
    }
}

/// The refusal of `value` where it is a NumPy complex number, an instance of
/// `numpy.complexfloating`, in the words Python's float protocol refuses its
/// own `complex` in, naming the value's type by its module and its qualified
/// name, which for NumPy's types is the name that protocol gives, such as
/// `must be real number, not numpy.complex128`.
///
/// That protocol, `PyFloat_AsDouble`, refuses a Python `complex` and reads a
/// NumPy complex number by its real part with NumPy's `ComplexWarning`. A
/// place that reads a number through [`Real`] or [`Real32`] therefore
/// refuses a NumPy complex number where it refuses a Python `complex`, in
/// the same words with the NumPy type's name. A Python `float` or `int` is
/// passed on after the test of its exact type, and any other value after the
/// test of its type against `numpy.complexfloating`.
fn refuse_numpy_complex(value: &Bound<PyAny>) -> PyResult<()> {
    if value.is_exact_instance_of::<PyFloat>() || value.is_exact_instance_of::<PyInt>() {
        return Ok(());
    }
    first_use::numpy(value.py())?;
    let kind = value.get_type();
    if kind.is_subclass(numpy_complex(value.py())?.as_any())? {
        return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
            "must be real number, not {}",
            kind.fully_qualified_name()?
        )));
    }
    Ok(())
}

/// `numpy.complexfloating`, which the process keeps.
pub(crate) fn numpy_complex(py: Python<'_>) -> PyResult<&Bound<'_, PyType>> {
    static COMPLEX: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    COMPLEX.import(py, "numpy", "complexfloating")
}

/// How deeply a Python object may nest on the way in.
///
/// **This is a stack guard.** The conversion below recurses once per level of
/// a nested mapping or list, so a recursion without a bound would overflow
/// the stack, which is a crash rather than an error and takes the
/// interpreter with it. Deeper input raises `ValueError` from the level that
/// would have been the next frame.
///
/// The number is the engine's `METADATA_MAX_DEPTH`, the depth to which the
/// read of `metadata.json` and the journal's read of a record's metadata take
/// a value, so anything this accepts comes back after a save, a load and a
/// replay, and a value one level past it is refused where it is written
/// rather than by the load that would read it.
///
/// The filter language has a second, much smaller limit,
/// `filter::MAX_FILTER_DEPTH`, which bounds how far `$and`, `$or` and `$not`
/// nest. That one is a contract about the language. This one is about the
/// stack, and it applies to metadata values too, since they arrive through the
/// same function.
pub(crate) const MAX_VALUE_DEPTH: usize = zeusdb_vector_core::METADATA_MAX_DEPTH;

/// The entries of `dict` as it is now. Reading a key or a value can run its
/// own code, as `__index__` and `__repr__` do, and that code can change the
/// dict, and PyO3's iterator of a dict reads one that does not change, so
/// every entry is taken before the first is read.
fn entries<'py>(dict: &Bound<'py, PyDict>) -> Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    dict.iter().collect()
}

/// A dict that holds the entries of `dict` as it is now. Python copies a
/// subclass that has an `__iter__` of its own through the methods of that
/// class, which can give other entries than it stores, so the entries of a
/// subclass are put into the copy one by one.
pub(crate) fn copy_of<'py>(dict: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    if dict.is_exact_instance_of::<PyDict>() {
        return dict.copy();
    }
    let copy = PyDict::new(dict.py());
    for (key, value) in entries(dict) {
        copy.set_item(key, value)?;
    }
    Ok(copy)
}

/// A Python dict as a metadata map, held to the metadata rule.
///
/// A record's metadata, the metadata `update_metadata` replaces and every
/// filter come through here. Each value is a metadata value, by
/// [`metadata_value`]'s rule, and a refusal names the key it sits under. Each
/// dict and each list is read as it is when the walk comes to it.
pub(crate) fn python_dict_to_value_map(
    py_dict: &Bound<PyDict>,
) -> PyResult<HashMap<String, Value>> {
    let mut map = HashMap::new();

    for (key, value) in entries(py_dict) {
        let string_key =
            key_of(&key, Rule::Metadata).map_err(|refused| refused.into_error(Rule::Metadata))?;
        // The mapping itself is level one, so its values start at two.
        let json_value = convert_value(&value, 2, Rule::Metadata).map_err(|refused| {
            refused
                .under(Step::Key(string_key.clone()))
                .into_error(Rule::Metadata)
        })?;
        map.insert(string_key, json_value);
    }

    Ok(map)
}

/// A record's metadata entry that is not a dict, as the `Value` the record
/// keeps under `text` or `value`. That field is level two of the record's
/// mapping, so the entry is held to the depth of a field's value.
///
/// A metadata value is `None`, a `bool`, an integer from -2^63 to 2^63 - 1,
/// a finite float, a `str` holding no lone surrogate, a list of metadata
/// values or a dict of `str` keys to metadata values, nested at most
/// [`MAX_VALUE_DEPTH`] levels, counting the record's mapping as level one.
/// Each comes back as the value it was, so any other value is refused: a
/// type JSON does not hold or a key that is not a `str` with `TypeError`,
/// and a float that is not finite, an integer outside that range, a float a
/// float64 holds only rounded, or a `str` or a key holding a lone surrogate
/// with `ValueError`, each naming where it sits, and a value nested past the
/// bound with `ValueError` naming the bound. A `numpy` integer, float or bool
/// and a `str` subclass are read by their value, which comes back exact.
pub(crate) fn metadata_value(py_obj: &Bound<PyAny>) -> PyResult<Value> {
    convert_value(py_obj, 2, Rule::Metadata).map_err(|refused| refused.into_error(Rule::Metadata))
}

/// The value of a sparse space declaration at `place` as a `Value`, for the
/// parser of the declaration to hold to its own rules. `place` names the
/// keys from the declaration in, as a refusal names where a value sits.
///
/// The order the arms are tried in is the behaviour. `bool` comes before the
/// integer arm because Python's `bool` extracts as an integer, and the integer
/// arm comes before the float arm so a whole number stays exact rather than
/// becoming an f64. A value with a float value, as a `Decimal` or a `numpy`
/// float has, is read by that value through [`Real`], and a NumPy complex
/// number, whose float value is its real part, is a value of a type none of
/// the arms reads, as a Python `complex` is. A value the parser could read
/// only as something it is not is refused here with `ValueError`, naming
/// where it sits: an integer outside -2^63 to 2^63 - 1, a float that is not
/// finite, and a value of a type none of the arms reads. A `str` holding a
/// lone surrogate keeps its own characters, with what UTF-8 cannot encode
/// replaced, for the parser to refuse.
pub(crate) fn python_object_to_value(py_obj: &Bound<PyAny>, place: &[&str]) -> PyResult<Value> {
    convert_value(py_obj, 1, Rule::Declaration).map_err(|refused| {
        place
            .iter()
            .rev()
            .fold(refused, |refused, key| {
                refused.under(Step::Key(key.to_string()))
            })
            .into_error(Rule::Declaration)
    })
}

/// Which values a conversion keeps, and the words it refuses the rest in:
/// the metadata rule of [`metadata_value`], or a declaration's, of
/// [`python_object_to_value`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rule {
    Metadata,
    Declaration,
}

/// One step into what the caller handed over, from the outside in.
enum Step {
    Key(String),
    Item(usize),
}

/// A value a rule refuses, and why. The declaration rule gives `Type`,
/// `NotFinite` and `OutOfRange` alone.
enum Kind {
    /// A type the rule does not read, by its Python name: one JSON does not
    /// hold under the metadata rule, and one none of the arms reads under a
    /// declaration's.
    Type(String),
    /// A float that is not finite, as Python writes the value under the
    /// metadata rule, and as Python writes a float of its value under a
    /// declaration's.
    NotFinite(String),
    /// An integer outside -2^63 to 2^63 - 1, as Python writes it, or by its
    /// count of bits where writing it raises `ValueError`, as Python's limit
    /// on the digits of an integer string makes it.
    OutOfRange(String),
    /// A float of a type other than Python's own that a float64 holds only
    /// rounded, as Python writes it, with its type's Python name.
    Rounded { value: String, type_name: String },
    /// A `str` holding a lone surrogate, which UTF-8 does not encode.
    Surrogate,
    /// A mapping's key that is not a `str`, as Python writes it, or `None`
    /// where writing it raises `ValueError`, as Python's limit on the digits
    /// of an integer string makes it for a key holding such an integer, with
    /// its type's Python name. The steps lead to the mapping.
    Key {
        key: Option<String>,
        type_name: String,
    },
    /// A mapping's key that is a `str` holding a lone surrogate, as Python
    /// writes it. The steps lead to the mapping.
    KeySurrogate(String),
}

/// Why a conversion stopped: an error whose words are settled, or a value
/// a rule refuses, with the steps to it gathered on the way out.
enum Refused {
    Settled(PyErr),
    Value { kind: Kind, steps: Vec<Step> },
}

impl From<PyErr> for Refused {
    fn from(error: PyErr) -> Self {
        Refused::Settled(error)
    }
}

impl Refused {
    /// The refusal one step further out.
    fn under(mut self, step: Step) -> Self {
        if let Refused::Value { steps, .. } = &mut self {
            steps.push(step);
        }
        self
    }

    /// The exception a caller reads, naming where the value sits, in the
    /// words of `rule`.
    fn into_error(self, rule: Rule) -> PyErr {
        let (kind, steps) = match self {
            Refused::Settled(error) => return error,
            Refused::Value { kind, steps } => (kind, steps),
        };
        let place = if steps.is_empty() {
            "the entry".to_string()
        } else {
            steps
                .iter()
                .rev()
                .map(|step| match step {
                    Step::Key(key) => format!("key '{}'", key),
                    Step::Item(item) => format!("item {}", item),
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        match kind {
            // A declaration's parser could read each of these only as
            // something it is not, so the declaration refuses it in words of
            // its own.
            Kind::OutOfRange(value) if rule == Rule::Declaration => declaration_error(
                &place,
                &format!(
                    "{}, outside the integers from -2^63 to 2^63 - 1 that a sparse space \
                     declaration reads",
                    value
                ),
            ),
            Kind::NotFinite(value) if rule == Rule::Declaration => declaration_error(
                &place,
                &format!(
                    "{}, a float that is not finite, which a sparse space declaration does not \
                     read",
                    value
                ),
            ),
            Kind::Type(name) if rule == Rule::Declaration => declaration_error(
                &place,
                &format!(
                    "of type {}, which a sparse space declaration does not read",
                    name
                ),
            ),
            Kind::Type(name) => PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                "the value at {} is of type {}, and a metadata value is None, a bool, an int, \
                 a float, a str, a list or a dict, so convert it to one of those.",
                place, name
            )),
            Kind::NotFinite(value) => PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "the value at {} is {}, a float that is not finite, and a metadata value is a \
                 finite float, so give None or a string in its place.",
                place, value
            )),
            Kind::OutOfRange(value) => PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "the value at {} is {}, outside the integers from -2^63 to 2^63 - 1 that a \
                 metadata value holds, so give it as a string.",
                place, value
            )),
            Kind::Rounded { value, type_name } => {
                PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "the value at {} is {}, of type {}, which a float64 holds only rounded, so \
                     give it as a float or a string.",
                    place, value, type_name
                ))
            }
            Kind::Surrogate => PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "the value at {} is a str holding a lone surrogate, which a metadata value \
                 cannot hold, so remove it.",
                place
            )),
            Kind::Key {
                key: Some(key),
                type_name,
            } => PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                "the mapping at {} holds the key {}, of type {}, and a metadata key is a str, so \
                 convert it to one.",
                place, key, type_name
            )),
            Kind::Key {
                key: None,
                type_name,
            } => PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                "the mapping at {} holds a key of type {}, and a metadata key is a str, so \
                 convert it to one.",
                place, type_name
            )),
            Kind::KeySurrogate(key) => PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "the mapping at {} holds the key {}, a str holding a lone surrogate, which a \
                 metadata key cannot hold, so remove it.",
                place, key
            )),
        }
    }
}

/// A value a rule refuses, of `kind`, with no step taken yet.
fn refused(kind: Kind) -> Refused {
    Refused::Value {
        kind,
        steps: Vec::new(),
    }
}

/// A sparse space declaration's refusal of the value at `place`, which
/// `what` describes.
fn declaration_error(place: &str, what: &str) -> PyErr {
    PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
        "The sparse space declaration could not be read: the value at {} is {}, so give a \
         value that field takes.",
        place, what
    ))
}

/// A mapping's key as a `String` under `rule`. Under the metadata rule a key
/// that is not a `str`, or a `str` holding a lone surrogate, is refused with
/// the key as Python writes it, or by its type alone where writing it raises
/// `ValueError`, and a declaration's key is read as PyO3 reads a `str`.
fn key_of(key: &Bound<PyAny>, rule: Rule) -> Result<String, Refused> {
    if rule == Rule::Declaration {
        return Ok(key.extract::<String>()?);
    }
    if !key.is_instance_of::<PyString>() {
        let written = match key.repr() {
            Ok(text) => Some(text.to_string()),
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyValueError>(key.py()) => None,
            Err(error) => return Err(error.into()),
        };
        return Err(refused(Kind::Key {
            key: written,
            type_name: key.get_type().name()?.to_string(),
        }));
    }
    match key.extract::<String>() {
        Ok(key) => Ok(key),
        Err(_) => Err(refused(Kind::KeySurrogate(key.repr()?.to_string()))),
    }
}

/// Whether `py_obj` is a float of a type other than Python's own, being one
/// `numbers.Real` holds and `numbers.Rational` does not, which is how
/// `numpy`'s float types register, and which leaves out `Fraction`.
fn is_other_float(py_obj: &Bound<PyAny>) -> PyResult<bool> {
    let py = py_obj.py();
    let numbers = py.import(names::numbers(py))?;
    Ok(py_obj.is_instance(&numbers.getattr(names::real(py))?)?
        && !py_obj.is_instance(&numbers.getattr(names::rational(py))?)?)
}

/// A float as a `Value` under `rule`. A float that is not finite is refused
/// under either rule, named as Python writes the value under the metadata
/// rule, and as Python writes a float of its value under a declaration's,
/// which reads any value with a float value by that value.
fn float_value(py_obj: &Bound<PyAny>, f: f64, rule: Rule) -> Result<Value, Refused> {
    match serde_json::Number::from_f64(f) {
        Some(num) => Ok(Value::Number(num)),
        None if rule == Rule::Metadata => Err(refused(Kind::NotFinite(py_obj.str()?.to_string()))),
        None => Err(refused(Kind::NotFinite(
            PyFloat::new(py_obj.py(), f).str()?.to_string(),
        ))),
    }
}

/// An integer as a refusal names it: as Python writes it, or by its count of
/// bits where writing it raises `ValueError`, as Python's limit on the digits
/// of an integer string makes it, so the refusal names the value's place
/// whatever its size.
pub(crate) fn integer_text(py_obj: &Bound<PyAny>) -> PyResult<String> {
    let py = py_obj.py();
    match py_obj.str() {
        Ok(text) => Ok(text.to_string()),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyValueError>(py) => {
            let bits: u64 = py
                .import(names::operator(py))?
                .call_method1(names::index(py), (py_obj,))?
                .call_method0(names::bit_length(py))?
                .extract()?;
            Ok(format!("an integer of {} bits", bits))
        }
        Err(error) => Err(error),
    }
}

/// The recursion the entry points above share, carrying the level it is at
/// and the rule it keeps.
fn convert_value(py_obj: &Bound<PyAny>, depth: usize, rule: Rule) -> Result<Value, Refused> {
    if depth > MAX_VALUE_DEPTH {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Nested value is deeper than {} levels, which is as far as mappings and lists nest.",
            MAX_VALUE_DEPTH
        ))
        .into());
    }

    if py_obj.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = py_obj.extract::<bool>() {
        return Ok(Value::Bool(b));
    }
    match py_obj.extract::<i64>() {
        Ok(i) => return Ok(Value::Number(serde_json::Number::from(i))),
        // An integer outside -2^63 to 2^63 - 1, which each rule refuses: no
        // metadata value holds one, and no field of a declaration takes one.
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyOverflowError>(py_obj.py()) => {
            return Err(refused(Kind::OutOfRange(integer_text(py_obj)?)));
        }
        Err(_) => {}
    }
    match rule {
        Rule::Metadata => {
            if py_obj.is_instance_of::<PyFloat>() {
                return float_value(py_obj, py_obj.extract::<f64>()?, rule);
            }
        }
        Rule::Declaration => {
            if let Ok(Real(f)) = py_obj.extract::<Real>() {
                return float_value(py_obj, f, rule);
            }
        }
    }
    if let Ok(s) = py_obj.extract::<String>() {
        return Ok(Value::String(s));
    }
    if rule == Rule::Metadata && py_obj.is_instance_of::<PyString>() {
        // A `str` that does not extract holds a lone surrogate.
        return Err(refused(Kind::Surrogate));
    }
    if let Ok(py_list) = py_obj.cast::<PyList>() {
        let mut vec = Vec::new();
        // Taken before the first is read, as the entries of a dict are.
        let items: Vec<Bound<PyAny>> = py_list.iter().collect();
        for (item, value) in items.iter().enumerate() {
            vec.push(convert_value(value, depth + 1, rule).map_err(|r| r.under(Step::Item(item)))?);
        }
        return Ok(Value::Array(vec));
    }
    if let Ok(py_dict) = py_obj.cast::<PyDict>() {
        let mut map = serde_json::Map::new();
        for (key, value) in entries(py_dict) {
            let string_key = key_of(&key, rule)?;
            let json_value = convert_value(&value, depth + 1, rule)
                .map_err(|r| r.under(Step::Key(string_key.clone())))?;
            map.insert(string_key, json_value);
        }
        return Ok(Value::Object(map));
    }
    match rule {
        Rule::Metadata if is_other_float(py_obj)? => {
            // Kept as a float64, so taken where that is its value and
            // refused where a float64 holds it only rounded, as it may a
            // `numpy.longdouble` wider than float64. A NaN equals nothing,
            // so it goes on to the refusal of a float that is not finite.
            let f = py_obj.extract::<f64>()?;
            if !f.is_nan() && !py_obj.eq(f)? {
                return Err(refused(Kind::Rounded {
                    value: py_obj.str()?.to_string(),
                    type_name: py_obj.get_type().name()?.to_string(),
                }));
            }
            float_value(py_obj, f, rule)
        }
        Rule::Metadata => Err(refused(Kind::Type(py_obj.get_type().name()?.to_string()))),
        // A `str` reaches here where it holds a lone surrogate, and keeps its
        // own characters, with what UTF-8 cannot encode replaced, for the
        // parser to refuse. A value of any other type is one no arm reads.
        Rule::Declaration => match py_obj.cast::<PyString>() {
            Ok(text) => Ok(Value::String(text.to_string_lossy().into_owned())),
            Err(_) => Err(refused(Kind::Type(py_obj.get_type().name()?.to_string()))),
        },
    }
}

/// A metadata map as a Python dict, its keys in the map's order, which is
/// code point order.
pub(crate) fn value_map_to_python(
    value_map: &BTreeMap<String, Value>,
    py: Python<'_>,
) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);

    for (key, value) in value_map {
        let py_value = value_to_python_object(value, py)?;
        dict.set_item(key, py_value)?;
    }

    Ok(dict.into_pyobject(py)?.to_owned().unbind().into_any())
}

/// One `Value` as a Python object.
///
/// An integer comes back as that integer, read as an `i64` and, past it,
/// as a `u64`, before any number is read as an `f64`. A number that is
/// none of the three comes back as its decimal string.
pub(crate) fn value_to_python_object(value: &Value, py: Python<'_>) -> PyResult<Py<PyAny>> {
    let py_obj = match value {
        Value::Null => py.None(),
        Value::Bool(b) => b.into_pyobject(py)?.to_owned().unbind().into_any(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.into_pyobject(py)?.to_owned().unbind().into_any()
            } else if let Some(u) = n.as_u64() {
                u.into_pyobject(py)?.to_owned().unbind().into_any()
            } else if let Some(f) = n.as_f64() {
                f.into_pyobject(py)?.to_owned().unbind().into_any()
            } else {
                n.to_string()
                    .into_pyobject(py)?
                    .to_owned()
                    .unbind()
                    .into_any()
            }
        }
        Value::String(s) => s.clone().into_pyobject(py)?.unbind().into_any(),
        Value::Array(arr) => {
            let py_list = PyList::empty(py);
            for item in arr {
                py_list.append(value_to_python_object(item, py)?)?;
            }
            py_list.unbind().into_any()
        }
        Value::Object(obj) => {
            let py_dict = PyDict::new(py);
            for (k, v) in obj {
                py_dict.set_item(k, value_to_python_object(v, py)?)?;
            }
            py_dict.unbind().into_any()
        }
    };

    Ok(py_obj)
}

/// One query's hits as the list of dicts Python receives.
///
/// Each dict carries `id`, `score`, `metadata` and, where the search returned
/// vectors, `vector`, in that order. The four keys are interned for the
/// process and each field name is made once for the page, so a hit makes
/// Python strings for its id and its string values alone. A value that is not
/// a string goes through `value_to_python_object`, which is what
/// `value_map_to_python` applies to the same value.
///
/// Each hit's metadata keys go in in code point order, as every other call
/// hands metadata over. The page's names are ranked once, and each hit's
/// fields are put in rank order before its dict is built.
pub(crate) fn hits_to_python(hits: QueryHits, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
    let id_key = names::id(py);
    let score_key = names::score(py);
    let metadata_key = names::metadata(py);
    let vector_key = names::vector(py);
    let page_names: Vec<&str> = hits.names().collect();
    let names: Vec<Bound<'_, PyString>> = page_names
        .iter()
        .map(|name| PyString::new(py, name))
        .collect();
    // Each name's place in code point order, by the page's number for it.
    let mut by_name: Vec<usize> = (0..page_names.len()).collect();
    by_name.sort_unstable_by_key(|&number| page_names[number]);
    let mut rank = vec![0usize; page_names.len()];
    for (place, &number) in by_name.iter().enumerate() {
        rank[number] = place;
    }
    let mut fields: Vec<(usize, FieldRef<'_>)> = Vec::new();
    let mut output = Vec::with_capacity(hits.len());
    for hit in hits.iter() {
        fields.clear();
        fields.extend(hit.fields());
        fields.sort_unstable_by_key(|&(name, _)| rank[name]);
        let metadata = PyDict::new(py);
        for &(name, value) in &fields {
            match value {
                FieldRef::Text(text) => metadata.set_item(&names[name], PyString::new(py, text))?,
                FieldRef::Other(value) => {
                    metadata.set_item(&names[name], value_to_python_object(value, py)?)?
                }
            }
        }
        let dict = PyDict::new(py);
        dict.set_item(id_key, hit.id())?;
        dict.set_item(score_key, hit.score())?;
        dict.set_item(metadata_key, metadata)?;
        if let Some(vector) = hit.vector() {
            // A list of Python floats. Both adapters read it as a list, and one
            // of them tests for it.
            dict.set_item(vector_key, vector)?;
        }
        output.push(dict.unbind());
    }
    Ok(output)
}

/// A batch's hits as one list of dicts per query, in query order.
pub(crate) fn batch_hits_to_python(
    batches: Vec<QueryHits>,
    py: Python<'_>,
) -> PyResult<Vec<Vec<Py<PyDict>>>> {
    let mut output = Vec::with_capacity(batches.len());
    for hits in batches {
        output.push(hits_to_python(hits, py)?);
    }
    Ok(output)
}
