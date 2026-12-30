//! Reading a query out of Python, and writing its page and its plan back.
//!
//! A query is a list of arms, each a dict naming one query on one space,
//! a filter every arm shares, the page size, the candidates each arm
//! contributes and the fusion. What leaves `parse_query` is owned Rust
//! holding no Python object, so the search runs with the interpreter lock
//! released. A text arm's tokenizer has already run by then, with the lock
//! held and no engine guard taken, and what the arm carries into the engine
//! is its terms; see the crate's `tokenizer` module.

use super::input::{extract_sparse_vector, text_of};
use super::HNSWIndex;
use crate::conversion::{
    copy_of, count_if_given, integer_text, python_dict_to_value_map, value_map_to_python, Items,
    Real, Real32,
};
use crate::{first_use, PyEngineError};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use zeusdb_vector_core::{compile_filter, Error, Filter, Fusion, IdfScope, SparseVector};
use zeusdb_vector_hnsw::{AdmitShape, Arm, Plan, Query, QueryHit, DEFAULT_RRF_K};

/// The keys an arm may carry, by the query it names.
const DENSE_KEYS: [&str; 3] = ["vector", "ef_search", "rerank"];
const SPARSE_KEYS: [&str; 2] = ["sparse", "idf"];
const TEXT_KEYS: [&str; 2] = ["text", "idf"];
const FUSION_KEYS: [&str; 2] = ["type", "k"];

/// The one fusion this build has, as a query names it.
const RRF: &str = "rrf";

/// One arm, owned.
pub(super) enum ParsedArm {
    Dense {
        vector: Vec<f32>,
        ef: Option<usize>,
        rerank: Option<usize>,
    },
    Sparse {
        vector: SparseVector,
        idf: IdfScope,
    },
    /// A text arm, tokenized already.
    Terms {
        terms: Vec<String>,
        idf: IdfScope,
    },
}

/// A query, owned, holding no Python object.
pub(super) struct ParsedQuery {
    arms: Vec<ParsedArm>,
    filter: Option<Filter>,
    k: usize,
    fetch: Option<usize>,
    fusion: Fusion,
}

impl ParsedQuery {
    /// The arms as the engine borrows them.
    pub(super) fn arms(&self) -> Vec<Arm<'_>> {
        self.arms
            .iter()
            .map(|arm| match arm {
                ParsedArm::Dense { vector, ef, rerank } => Arm::Dense {
                    vector: vector.as_slice(),
                    ef: *ef,
                    rerank: *rerank,
                },
                ParsedArm::Sparse { vector, idf } => Arm::Sparse {
                    vector: vector.as_ref(),
                    idf: *idf,
                },
                ParsedArm::Terms { terms, idf } => Arm::Terms {
                    terms: terms.as_slice(),
                    idf: *idf,
                },
            })
            .collect()
    }

    /// The query as the engine takes it, over arms borrowed above.
    pub(super) fn query<'a>(&'a self, arms: &'a [Arm<'a>]) -> Query<'a> {
        Query {
            arms,
            filter: self.filter.as_ref(),
            k: self.k,
            fetch: self.fetch,
            fusion: self.fusion,
        }
    }
}

fn value_error(message: String) -> PyEngineError {
    PyErr::new::<pyo3::exceptions::PyValueError, _>(message).into()
}

fn type_error(message: String) -> PyEngineError {
    PyErr::new::<pyo3::exceptions::PyTypeError, _>(message).into()
}

/// The Python type's name, for a message.
fn type_name(value: &Bound<PyAny>) -> String {
    value
        .get_type()
        .name()
        .map(|name| name.to_string())
        .unwrap_or_else(|_| "an object".to_string())
}

/// The first key of `dict` that is none of `read`, as Python writes it. A key
/// that is not a `str` is refused with `TypeError`, naming the mapping as
/// `place`.
fn unread_key(dict: &Bound<PyDict>, read: &[&str], place: &str) -> PyResult<Option<String>> {
    for key in dict.keys() {
        if !key.is_instance_of::<PyString>() {
            return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                "{} keys must be strings, got {}",
                place,
                type_name(&key)
            )));
        }
        // A key that does not extract holds a lone surrogate, which none of
        // `read` holds.
        if !key
            .extract::<String>()
            .is_ok_and(|key| read.contains(&key.as_str()))
        {
            return Ok(Some(key.repr()?.to_string()));
        }
    }
    Ok(None)
}

/// A value under `key`, treating `None` as absent.
fn present<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(dict.get_item(key)?.filter(|value| !value.is_none()))
}

/// The count an arm carries under `key`, where it carries one, refused by
/// name where it is not an integer or 64 bits do not hold it.
fn arm_count(
    dict: &Bound<PyDict>,
    position: usize,
    key: &'static str,
) -> Result<Option<usize>, PyEngineError> {
    let Some(value) = present(dict, key)? else {
        return Ok(None);
    };
    let py = value.py();
    match value.extract::<i64>() {
        Ok(given) => Ok(count_if_given(Some(given), key)?),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyTypeError>(py) => {
            Err(type_error(format!(
                "arms[{}]['{}'] must be an integer, got {}",
                position,
                key,
                type_name(&value)
            )))
        }
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyOverflowError>(py) => {
            Err(PyErr::new::<pyo3::exceptions::PyOverflowError, _>(format!(
                "arms[{}]['{}'] must be an integer that fits in 64 bits, got {}",
                position,
                key,
                integer_text(&value)?
            ))
            .into())
        }
        Err(error) => Err(error.into()),
    }
}

impl HNSWIndex {
    /// Read every argument of `query` and `explain` into owned Rust.
    ///
    /// A text arm is tokenized here, with the interpreter lock held and no
    /// engine guard taken, so the callable a caller declared runs under the
    /// lock it already holds and the search that follows runs without it.
    pub(super) fn parse_query(
        &self,
        arms: &Bound<PyAny>,
        filter: Option<&Bound<PyDict>>,
        top_k: usize,
        fetch: Option<usize>,
        fusion: Option<&Bound<PyAny>>,
    ) -> Result<ParsedQuery, PyEngineError> {
        let Items(arms) = arms.extract::<Items<Bound<PyAny>>>().map_err(|_| {
            type_error(format!(
                "arms must be a list of dicts, one per arm, got {}",
                type_name(arms)
            ))
        })?;
        let arms = arms
            .iter()
            .enumerate()
            .map(|(position, arm)| self.parse_arm(arm, position))
            .collect::<Result<Vec<ParsedArm>, PyEngineError>>()?;
        // Compiled once, before any record is examined, as `search` does.
        let filter = filter
            .map(python_dict_to_value_map)
            .transpose()?
            .as_ref()
            .map(compile_filter)
            .transpose()?;
        Ok(ParsedQuery {
            arms,
            filter,
            k: top_k,
            fetch,
            fusion: parse_fusion(fusion)?,
        })
    }

    /// One arm: a dict naming exactly one of `vector`, `sparse` or
    /// `text`, with the options that query takes and nothing else. It is read
    /// from a copy, since reading a value can run code that changes the dict.
    fn parse_arm(&self, arm: &Bound<PyAny>, position: usize) -> Result<ParsedArm, PyEngineError> {
        let dict = arm.cast::<PyDict>().map_err(|_| {
            type_error(format!(
                "arms[{}] must be a dict naming one of 'vector', 'sparse' or 'text', \
                 got {}",
                position,
                type_name(arm)
            ))
        })?;
        let dict = &copy_of(dict)?;
        let named: Vec<(&str, Bound<PyAny>)> = ["vector", "sparse", "text"]
            .into_iter()
            .filter_map(|key| Some((key, present(dict, key).ok().flatten()?)))
            .collect();
        let (kind, value) = match named.as_slice() {
            [(kind, value)] => (*kind, value),
            [] => {
                return Err(value_error(format!(
                    "arms[{}] names none of 'vector', 'sparse' or 'text'. An arm asks one \
                     space with one query: a dense vector, a sparse vector of term ids and \
                     weights, or a text.",
                    position
                )))
            }
            several => {
                return Err(value_error(format!(
                    "arms[{}] names {}, and an arm asks one space with one query. Put each \
                     in an arm of its own.",
                    position,
                    several
                        .iter()
                        .map(|(key, _)| format!("'{}'", key))
                        .collect::<Vec<String>>()
                        .join(" and ")
                )))
            }
        };
        let allowed: &[&str] = match kind {
            "vector" => &DENSE_KEYS,
            "sparse" => &SPARSE_KEYS,
            _ => &TEXT_KEYS,
        };
        if let Some(key) = unread_key(dict, allowed, &format!("arms[{}]", position))? {
            return Err(value_error(format!(
                "arms[{}] carries {}, which a '{}' arm does not take. It takes {}.",
                position,
                key,
                kind,
                allowed
                    .iter()
                    .map(|key| format!("'{}'", key))
                    .collect::<Vec<String>>()
                    .join(", ")
            )));
        }
        if kind != "text" {
            first_use::numpy(arm.py())?;
        }
        match kind {
            "vector" => Ok(ParsedArm::Dense {
                vector: dense_vector(value, position)?,
                ef: arm_count(dict, position, "ef_search")?,
                rerank: arm_count(dict, position, "rerank")?,
            }),
            "sparse" => {
                let vector = extract_sparse_vector(value)
                    .map_err(|detail| value_error(format!("arms[{}] {}", position, detail)))?;
                let idf = parse_idf(dict, position)?;
                // A space with a text layer takes text alone, since its
                // term ids are the dictionary's to issue. The arm's own
                // rules come first, the vector's as the engine applies
                // them, so a malformed arm reads the same message on
                // either kind of space, and then the space's, which is
                // read with no guard taken.
                if self.inner.takes_text() {
                    vector.as_ref().validate_bounded()?;
                    return Err(Error::SparseVectorOnTextSpace.into());
                }
                Ok(ParsedArm::Sparse { vector, idf })
            }
            _ => {
                let text = text_of(value).map_err(|words| {
                    let words = format!("arms[{}]['text'] {}", position, words);
                    if value.is_instance_of::<PyString>() {
                        value_error(words)
                    } else {
                        type_error(words)
                    }
                })?;
                // The tokenizer runs here, under the interpreter lock the
                // caller holds and under no engine guard. Its own failure
                // comes back as the exception it raised.
                let terms = self.inner.tokenize(&text)?;
                Ok(ParsedArm::Terms {
                    terms,
                    idf: parse_idf(dict, position)?,
                })
            }
        }
    }
}

/// A dense arm's vector: a list of numbers or a one dimensional array of an
/// integer or floating dtype.
fn dense_vector(value: &Bound<PyAny>, position: usize) -> Result<Vec<f32>, PyEngineError> {
    if let Ok(array) = value.cast::<PyArray1<f32>>() {
        return Ok(super::input::c_ordered(array)?.as_slice()?.to_vec());
    }
    if let Ok(array) = value.cast::<PyArray1<f64>>() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a value narrowed to the f32 the index stores, not an offset, a count, an index or an id"
        )]
        return Ok(super::input::c_ordered(array)?
            .as_slice()?
            .iter()
            .map(|&component| component as f32)
            .collect());
    }
    // An array of a dtype that does not hold real numbers is refused before
    // any value is read; see `input::unreal_dtype`.
    if let Some(dtype) = super::input::unreal_dtype(value) {
        return Err(type_error(format!(
            "arms[{}]['vector'] must be a list of numbers or a one dimensional array of an \
             integer or floating dtype, got an array of dtype {}",
            position, dtype
        )));
    }
    value
        .extract::<Items<Real32>>()
        .map(Real32::values)
        .map_err(|error| {
            let expected = format!(
                "arms[{}]['vector'] must be a list of numbers or a one dimensional array",
                position
            );
            super::input::refused_vector(error, value, &expected, 1).into()
        })
}

/// The corpus a term's rarity is measured over: the admitted records, which
/// is the default, or every live record.
fn parse_idf(dict: &Bound<PyDict>, position: usize) -> Result<IdfScope, PyEngineError> {
    let Some(value) = present(dict, "idf")? else {
        return Ok(IdfScope::Corpus);
    };
    let spelled = value.extract::<String>().map_err(|_| {
        type_error(format!(
            "arms[{}]['idf'] must be 'corpus' or 'global', got {}",
            position,
            type_name(&value)
        ))
    })?;
    match spelled.as_str() {
        "corpus" => Ok(IdfScope::Corpus),
        "global" => Ok(IdfScope::Global),
        other => Err(value_error(format!(
            "arms[{}]['idf'] is '{}', and it is 'corpus' or 'global'.",
            position, other
        ))),
    }
}

/// The fusion a query names: nothing, the name, or a dict with the name
/// and the constant.
fn parse_fusion(value: Option<&Bound<PyAny>>) -> Result<Fusion, PyEngineError> {
    let Some(value) = value.filter(|value| !value.is_none()) else {
        return Ok(Fusion::default());
    };
    let (kind, k) = if let Ok(name) = value.extract::<String>() {
        (name, None)
    } else if let Ok(dict) = value.cast::<PyDict>() {
        if let Some(key) = unread_key(dict, &FUSION_KEYS, "fusion")? {
            return Err(value_error(format!(
                "fusion carries {}, and a fusion is {{'type': 'rrf', 'k': 60.0}}.",
                key
            )));
        }
        let kind = present(dict, "type")?.ok_or_else(|| {
            value_error(
                "fusion is missing 'type', which names the rule; 'rrf' is the one this build has."
                    .to_string(),
            )
        })?;
        let Ok(kind) = kind.cast::<PyString>() else {
            return Err(type_error(format!(
                "fusion['type'] must be a str, got {}",
                type_name(&kind)
            )));
        };
        // A name holding a lone surrogate is the name of no fusion, and is
        // refused below with what UTF-8 cannot encode replaced.
        let kind = kind.to_string_lossy().into_owned();
        let k = present(dict, "k")?
            .map(|k| {
                k.extract::<Real>().map(|Real(k)| k).map_err(|_| {
                    type_error(format!(
                        "fusion['k'] must be a number, got {}",
                        type_name(&k)
                    ))
                })
            })
            .transpose()?
            .map(|k| {
                super::input::narrowed_finite(&[k])
                    .map(|held| held[0])
                    .map_err(|(_, given, held)| {
                        value_error(format!(
                            "fusion['k'] is {given:e}, which a float32 holds as {held}"
                        ))
                    })
            })
            .transpose()?;
        (kind, k)
    } else {
        return Err(type_error(format!(
            "fusion must be 'rrf' or a dict {{'type': 'rrf', 'k': 60.0}}, got {}",
            type_name(value)
        )));
    };
    if kind != RRF {
        return Err(value_error(format!(
            "fusion type '{}' is not one this build has. 'rrf' fuses the arms' pages by \
             reciprocal rank, being 1 / (k + rank) summed over the pages a record appears on.",
            kind
        )));
    }
    Ok(Fusion::ReciprocalRank {
        k: k.unwrap_or(DEFAULT_RRF_K),
    })
}

/// A page as the list of dicts Python receives, each hit carrying its id,
/// its score, its metadata and its place on every arm's page it appeared on.
pub(super) fn page_to_python(
    hits: Vec<QueryHit>,
    py: Python<'_>,
) -> Result<Py<PyAny>, PyEngineError> {
    let page = PyList::empty(py);
    for hit in hits {
        let dict = PyDict::new(py);
        dict.set_item("id", hit.id)?;
        dict.set_item("score", hit.score)?;
        dict.set_item("metadata", value_map_to_python(&hit.metadata, py)?)?;
        let contributions = PyList::empty(py);
        for contribution in hit.contributions {
            let entry = PyDict::new(py);
            entry.set_item("arm", contribution.arm)?;
            entry.set_item("rank", contribution.rank)?;
            entry.set_item("score", contribution.score)?;
            contributions.append(entry)?;
        }
        dict.set_item("contributions", contributions)?;
        page.append(dict)?;
    }
    Ok(page.into())
}

/// A plan as the dict Python receives.
pub(super) fn plan_to_python(plan: &Plan, py: Python<'_>) -> Result<Py<PyDict>, PyEngineError> {
    let dict = PyDict::new(py);
    let admit = PyDict::new(py);
    match plan.admit {
        AdmitShape::All => admit.set_item("shape", "all")?,
        AdmitShape::Bitmap { admitted } => {
            admit.set_item("shape", "bitmap")?;
            admit.set_item("admitted", admitted)?;
        }
        AdmitShape::Sorted { admitted } => {
            admit.set_item("shape", "sorted")?;
            admit.set_item("admitted", admitted)?;
        }
        AdmitShape::Bounded { bound } => {
            admit.set_item("shape", "bounded")?;
            admit.set_item("bound", bound)?;
        }
        AdmitShape::Predicate => admit.set_item("shape", "predicate")?,
    }
    dict.set_item("admit", admit)?;
    let arms = PyList::empty(py);
    for arm in &plan.arms {
        let entry = PyDict::new(py);
        entry.set_item("space", arm.space.as_str())?;
        entry.set_item("kind", arm.kind.name())?;
        entry.set_item("fetch", arm.fetch)?;
        entry.set_item("cost_ns", arm.cost.work_ns)?;
        entry.set_item("exact", arm.cost.exact)?;
        arms.append(entry)?;
    }
    dict.set_item("arms", arms)?;
    match plan.fusion {
        Some(fusion) => dict.set_item("fusion", fusion_to_python(fusion, py)?)?,
        None => dict.set_item("fusion", py.None())?,
    }
    Ok(dict.unbind())
}

fn fusion_to_python(fusion: Fusion, py: Python<'_>) -> Result<Bound<'_, PyDict>, PyEngineError> {
    let dict = PyDict::new(py);
    match fusion {
        Fusion::ReciprocalRank { k } => {
            dict.set_item("type", RRF)?;
            dict.set_item("k", k)?;
        }
        _ => {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "The plan carries a fusion this binding does not name",
            )
            .into())
        }
    }
    Ok(dict)
}
