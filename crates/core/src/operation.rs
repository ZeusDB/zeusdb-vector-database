//! What a journal record carries, and the codec that holds every length
//! inside a payload to what the payload has earned.
//!
//! [`crate::journal`] frames a record and knows nothing of its payload.
//! This module is the payload: one [`Operation`] a kind, encoded as
//! fixed-width little-endian fields whose order is stated here, and decoded
//! with every count checked against the bytes remaining before anything is
//! sized from it. Applying an operation to an index is the index's own
//! business, as are the rules that need the index's state, being the
//! internal id the counter would issue, the term id the dictionary would
//! issue, the rebuild parameters' ranges, a vector's finiteness and the
//! rules a sparse vector has to meet under the space's weighting. Those
//! run when the operation is applied, with the refusals the ordinary paths
//! raise.
//!
//! # Layouts
//!
//! ```text
//! Insert
//!    u32 id_len, id             UTF-8, at least one byte
//!    u64 internal_id            the id the record took, checked on replay
//!    u8  level                  the graph level drawn, below NB_LAYER_MAX
//!    u32 width, f32 × width     the vector, width equal to the index's dim
//!    u32 metadata_len, bytes    a JSON object
//!    u32 nnz                    u32::MAX for no sparse vector, else
//!    u32 × nnz dims, f32 × nnz values
//!
//! Remove
//!    u32 count, then count × (u32 len, id)
//!
//! UpdateMetadata
//!    u32 id_len, id
//!    u32 metadata_len, bytes    a JSON object
//!
//! Clear, Compact, RebuildQuantized
//!    empty
//!
//! Rebuild
//!    u64 m, u64 expected_size, u64 ef_construction
//!
//! Intern
//!    u32 term_id, then the term, UTF-8, at least one byte, to the end
//!
//! Train, in a journal of format version 2
//!    u32 stamp_len, stamp       UTF-8, 1 to STAMP_CEILING bytes
//!    u8  scheme                 1 a codebook, 2 scales
//!    a codebook
//!      u32 subvectors, u32 centroids, u32 width
//!                               subvectors × width is the index's dim, and
//!                               centroids is 1 to MOST_CENTROIDS
//!      f32 × subvectors × centroids × width
//!                               subvector, then centroid, then value
//!    scales
//!      u32 width                the index's dim
//!      f32 × width
//!    u32 calibration_len, bytes the rerank calibration as JSON, 0 for none,
//!                               and 0 beside scales
//!
//! Train, in a journal of format version 1
//!    the completion stamp, UTF-8, at least one byte, to the end
//!
//! AddMetadata
//!    u32 count, then count × (u32 key_len, key, u32 value_len, value)
//!
//! Commit
//!    u64 first                  the first sequence of the call it closes
//!
//! Abort
//!    u64 first                  the first sequence of the call it withdraws
//!    u8  reason                 AbortReason
//! ```
//!
//! `Commit` and `Abort` are framing. The journal's writer appends them and its
//! reader settles what they say, and neither is ever handed to a collection
//! as a mutation.
//!
//! `Commit` and `Abort` are kinds of version 2 alone, and every other kind
//! but `Train` lays out the same at both journal versions.
//! [`Operation::decode`] reads a record of a journal of segments, at format
//! version 2, and [`Operation::decode_legacy`] one of a journal held in one
//! file, at format version 1. A version 2 `Train` record carries what the
//! training fitted, which a replay installs. A version 1 one carries the
//! stamp alone, and its replay trains where the insert that filled the set
//! is applied.
//!
//! A payload ends where its last field ends, and trailing bytes fail it.
//! The encoder writes every length as a `u32`; a field wider than that
//! would make a payload wider than [`crate::journal::JOURNAL_MAX_PAYLOAD`],
//! which the writer refuses to append, so no such record reaches a file.
//!
//! An insert is encoded twice over. [`Operation::encode`] takes a whole
//! operation, which is what a caller holding one has. The insert path holds
//! the record's parts borrowed and sizes the record against the ceiling
//! before it draws the record's level, so [`Operation::encode_insert`]
//! encodes from the parts with the internal id and the level left at zero,
//! and [`Operation::stamp_insert`] writes the two values in once they are
//! known. The metadata is written with its keys in order either way, so the
//! bytes do not depend on the order a hash map hands its entries out.

use crate::error::Error;
use crate::graph::dump::NB_LAYER_MAX;
use crate::journal::{JournalRecord, OperationKind, MOST_CENTROIDS};
use crate::space::{SparseRef, SparseVector};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap};

/// The value `nnz` carries for a record with no sparse vector.
const NO_SPARSE: u32 = u32::MAX;

/// The longest stamp a version 2 `Train` record carries. An RFC 3339 time
/// with nanoseconds and an offset is 35 bytes.
pub const STAMP_CEILING: usize = 64;

/// The scheme byte of a version 2 `Train` record that carries a codebook.
const SCHEME_CODEBOOK: u8 = 1;

/// The scheme byte of a version 2 `Train` record that carries scales.
const SCHEME_SCALES: u8 = 2;

/// One mutation, as the journal records it.
#[derive(Clone, Debug, PartialEq)]
pub enum Operation {
    /// One record inserted, with its whole content.
    Insert {
        id: String,
        /// The internal id the record took, carried as a check: replay
        /// asserts it is the one the counter would issue next.
        internal_id: u64,
        /// The graph level the record was installed at, so replay
        /// installs at the same level rather than drawing a fresh one.
        level: u8,
        vector: Vec<f32>,
        metadata: Map<String, Value>,
        sparse: Option<SparseVector>,
    },
    /// Records removed, by resolved id. Never a filter, because a filter's
    /// answer depends on the state it was asked against.
    Remove { ids: Vec<String> },
    /// One record's metadata replaced wholesale.
    UpdateMetadata {
        id: String,
        metadata: Map<String, Value>,
    },
    /// Every record removed and every counter reset.
    Clear,
    /// The graph rebuilt over the live records.
    Compact,
    /// The graph rebuilt under these parameters.
    Rebuild {
        m: u64,
        expected_size: u64,
        ef_construction: u64,
    },
    /// A term interned at the id the dictionary issued, appended at the
    /// moment of issue so log order is id order.
    Intern { term_id: u32, term: String },
    /// The quantizer trained, with the stamp it took, injected on replay
    /// rather than read from the clock.
    Train {
        completed_at: String,
        /// What the training fitted, which a replay installs. Present in
        /// every record of a journal of format version 2, and absent from a
        /// record of format version 1, whose replay trains at the insert
        /// that fills the set.
        fitted: Option<Fitted>,
    },
    /// Pairs added to the index's own metadata.
    AddMetadata { pairs: Vec<(String, String)> },
    /// The graph rebuilt over the quantized codes.
    RebuildQuantized,
    /// The records from `first` to this record's own sequence less one are
    /// one call's, made durable together.
    Commit { first: u64 },
    /// The records from `first` to this record's own sequence less one are
    /// withdrawn, being a call whose commit failed or one of whose records
    /// could not be appended once its admission was over.
    Abort { first: u64, reason: AbortReason },
}

/// Why an [`Operation::Abort`] withdrew a call, at byte 8 of its payload.
///
/// **The numbers are on disk for ever. Never reuse one and never change
/// one.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbortReason {
    /// The sync that was to make the call's records durable failed.
    SyncFailed = 1,
    /// A write of one of the call's records, its commit record among them,
    /// failed.
    WriteFailed = 2,
}

impl AbortReason {
    /// The number on disk.
    pub fn code(self) -> u8 {
        self as u8
    }

    /// The reason a number names, or none.
    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(AbortReason::SyncFailed),
            2 => Some(AbortReason::WriteFailed),
            _ => None,
        }
    }
}

/// What a training fitted, as a `Train` record of journal format version 2
/// carries it.
#[derive(Clone, Debug, PartialEq)]
pub enum Fitted {
    /// A product quantizer's codebook, `subvectors × centroids × width`
    /// values, subvector, then centroid, then value, with the rerank
    /// calibration measured on it as JSON, where one was measured.
    Codebook {
        subvectors: u32,
        centroids: u32,
        width: u32,
        values: Vec<f32>,
        calibration: Option<String>,
    },
    /// A scalar quantizer's scales, one a dimension.
    Scales { values: Vec<f32> },
}

impl Fitted {
    /// The state borrowed, which is what the encoder writes from.
    pub fn as_ref(&self) -> FittedRef<'_> {
        match self {
            Fitted::Codebook {
                subvectors,
                centroids,
                width,
                values,
                calibration,
            } => FittedRef::Codebook {
                subvectors: *subvectors,
                centroids: *centroids,
                width: *width,
                values: Values::Flat(values),
                calibration: calibration.as_deref(),
            },
            Fitted::Scales { values } => FittedRef::Scales(values),
        }
    }
}

/// A training's fitted state borrowed from where the training holds it, so
/// the record is encoded with no copy of the codebook made for it.
#[derive(Clone, Copy, Debug)]
pub enum FittedRef<'a> {
    Codebook {
        subvectors: u32,
        centroids: u32,
        width: u32,
        values: Values<'a>,
        calibration: Option<&'a str>,
    },
    Scales(&'a [f32]),
}

/// A codebook's values, flat as a record carries them or nested as the
/// quantizer holds them, being one list a subvector of one list a centroid.
#[derive(Clone, Copy, Debug)]
pub enum Values<'a> {
    Flat(&'a [f32]),
    Nested(&'a [Vec<Vec<f32>>]),
}

impl Values<'_> {
    /// Every value, subvector, then centroid, then value.
    fn for_each(self, mut write: impl FnMut(f32)) {
        match self {
            Values::Flat(values) => values.iter().copied().for_each(write),
            Values::Nested(subvectors) => {
                for centroids in subvectors {
                    for centroid in centroids {
                        for &value in centroid {
                            write(value);
                        }
                    }
                }
            }
        }
    }
}

impl Operation {
    /// The kind the record header carries for this operation.
    pub fn kind(&self) -> OperationKind {
        match self {
            Operation::Insert { .. } => OperationKind::Insert,
            Operation::Remove { .. } => OperationKind::Remove,
            Operation::UpdateMetadata { .. } => OperationKind::UpdateMetadata,
            Operation::Clear => OperationKind::Clear,
            Operation::Compact => OperationKind::Compact,
            Operation::Rebuild { .. } => OperationKind::Rebuild,
            Operation::Intern { .. } => OperationKind::Intern,
            Operation::Train { .. } => OperationKind::Train,
            Operation::AddMetadata { .. } => OperationKind::AddMetadata,
            Operation::RebuildQuantized => OperationKind::RebuildQuantized,
            Operation::Commit { .. } => OperationKind::Commit,
            Operation::Abort { .. } => OperationKind::Abort,
        }
    }

    /// Encode the payload into `out`, which is cleared first.
    pub fn encode(&self, out: &mut Vec<u8>) {
        out.clear();
        match self {
            Operation::Insert {
                id,
                internal_id,
                level,
                vector,
                metadata,
                sparse,
            } => {
                let json = serde_json::to_vec(metadata).unwrap_or_default();
                write_insert(
                    out,
                    id,
                    *internal_id,
                    *level,
                    vector,
                    &json,
                    sparse.as_ref().map(SparseVector::as_ref),
                );
            }
            Operation::Remove { ids } => write_remove(out, ids),
            Operation::UpdateMetadata { id, metadata } => {
                put_bytes(out, id.as_bytes());
                put_json(out, metadata);
            }
            Operation::Clear | Operation::Compact | Operation::RebuildQuantized => {}
            Operation::Rebuild {
                m,
                expected_size,
                ef_construction,
            } => {
                out.extend_from_slice(&m.to_le_bytes());
                out.extend_from_slice(&expected_size.to_le_bytes());
                out.extend_from_slice(&ef_construction.to_le_bytes());
            }
            Operation::Intern { term_id, term } => {
                out.extend_from_slice(&term_id.to_le_bytes());
                out.extend_from_slice(term.as_bytes());
            }
            Operation::Train {
                completed_at,
                fitted: Some(fitted),
            } => write_train(out, completed_at, fitted.as_ref()),
            Operation::Train {
                completed_at,
                fitted: None,
            } => out.extend_from_slice(completed_at.as_bytes()),
            Operation::AddMetadata { pairs } => {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "a field's count inside a payload, held by the payload ceiling, since the writer refuses a longer payload"
                )]
                out.extend_from_slice(&(pairs.len() as u32).to_le_bytes());
                for (key, value) in pairs {
                    put_bytes(out, key.as_bytes());
                    put_bytes(out, value.as_bytes());
                }
            }
            Operation::Commit { first } => out.extend_from_slice(&first.to_le_bytes()),
            Operation::Abort { first, reason } => {
                out.extend_from_slice(&first.to_le_bytes());
                out.push(reason.code());
            }
        }
    }

    /// Encode an insert from its borrowed parts, with the internal id and
    /// the level left at zero for [`Operation::stamp_insert`] to write once
    /// they are issued. `out` is cleared first.
    ///
    /// The bytes are what [`Operation::encode`] writes for the same insert,
    /// so a caller can size the record against the ceiling and refuse it
    /// before the level is drawn, then stamp and append the same buffer.
    pub fn encode_insert(parts: &InsertParts<'_>, out: &mut Vec<u8>) {
        out.clear();
        // The keys in order, which is the order a `Map` holds them in, so
        // the bytes are the ones `encode` writes for the same insert.
        let sorted: BTreeMap<&String, &Value> = parts.metadata.iter().collect();
        let json = serde_json::to_vec(&sorted).unwrap_or_default();
        write_insert(out, parts.id, 0, 0, parts.vector, &json, parts.sparse);
    }

    /// An upper bound on the bytes [`Operation::encode_insert`] writes for
    /// `parts`, found without serialising the metadata: every string at six
    /// bytes a byte, the longest escape JSON writes for one, every number at
    /// the longest form it is written in, and a separator after every entry.
    /// A record whose bound is within the journal's ceiling is within it
    /// encoded, so a caller holds a record to the ceiling by the bound and
    /// encodes only where the bound does not settle it.
    pub fn insert_size_bound(parts: &InsertParts<'_>) -> usize {
        let metadata = parts.metadata.iter().fold(2usize, |sum, (key, value)| {
            sum.saturating_add(text_bound(key))
                .saturating_add(json_bound(value))
                .saturating_add(2)
        });
        let sparse = parts.sparse.map_or(0, |sparse| {
            (sparse.dims.len().saturating_add(sparse.values.len())).saturating_mul(4)
        });
        // The id's length, the internal id, the level, the vector's length,
        // the metadata's length and the sparse half's count.
        let fixed: usize = 4 + 8 + 1 + 4 + 4 + 4;
        fixed
            .saturating_add(parts.id.len())
            .saturating_add(parts.vector.len().saturating_mul(4))
            .saturating_add(metadata)
            .saturating_add(sparse)
    }

    /// The bytes [`Operation::encode_remove`] writes for `count` ids whose
    /// text takes `text` bytes together, so a caller that gathers a removal
    /// holds it to the journal's ceiling before it encodes one.
    pub fn remove_size(count: usize, text: usize) -> usize {
        count
            .saturating_mul(4)
            .saturating_add(text)
            .saturating_add(4)
    }

    /// Encode a removal of `ids`, borrowed, writing the bytes
    /// [`Operation::encode`] writes for an `Operation::Remove` of the same
    /// ids, so a caller records a removal without cloning the ids it names.
    /// `out` is cleared first.
    pub fn encode_remove(ids: &[String], out: &mut Vec<u8>) {
        out.clear();
        write_remove(out, ids);
    }

    /// Encode a training's record at journal format version 2 from the
    /// stamp and the fitted state, borrowed, writing the bytes
    /// [`Operation::encode`] writes for the same `Train`. `out` is cleared
    /// first.
    pub fn encode_train(completed_at: &str, fitted: FittedRef<'_>, out: &mut Vec<u8>) {
        out.clear();
        write_train(out, completed_at, fitted);
    }

    /// Write the internal id and the level into a payload
    /// [`Operation::encode_insert`] built, at the place the layout puts
    /// them, being after the id's length and its bytes.
    pub fn stamp_insert(payload: &mut [u8], internal_id: u64, level: u8) {
        let id_len = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
        let at = 4 + id_len;
        payload[at..at + 8].copy_from_slice(&internal_id.to_le_bytes());
        payload[at + 8] = level;
    }

    /// Decode a record of a journal of format version 2, holding every
    /// length to what remains of the payload before anything is sized.
    /// `dim` is the index's vector width, and `file` names the journal in a
    /// message.
    pub fn decode(record: &JournalRecord<'_>, dim: usize, file: &str) -> Result<Operation, Error> {
        Self::decode_at(record, dim, file, false)
    }

    /// Decode a record of a journal of format version 1, the journal held in
    /// one file. Every kind reads as at version 2 but `Train`, which carries
    /// the stamp alone.
    pub fn decode_legacy(
        record: &JournalRecord<'_>,
        dim: usize,
        file: &str,
    ) -> Result<Operation, Error> {
        Self::decode_at(record, dim, file, true)
    }

    fn decode_at(
        record: &JournalRecord<'_>,
        dim: usize,
        file: &str,
        legacy: bool,
    ) -> Result<Operation, Error> {
        let mut cursor = Cursor {
            bytes: record.payload,
            at: 0,
        };
        let decoded = decode_fields(&mut cursor, record.kind, dim, legacy);
        let decoded = decoded.and_then(|op| {
            if cursor.remaining() == 0 {
                Ok(op)
            } else {
                Err(format!(
                    "{} bytes follow the last field of the {} payload",
                    cursor.remaining(),
                    record.kind.label()
                ))
            }
        });
        decoded.map_err(|detail| Error::JournalRecordInvalid {
            file: file.to_string(),
            sequence: record.sequence,
            at: record.offset,
            detail,
        })
    }
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a field's count inside a payload, held by the payload ceiling, since the writer refuses a longer payload"
    )]
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn put_json(out: &mut Vec<u8>, metadata: &Map<String, Value>) {
    let json = serde_json::to_vec(metadata).unwrap_or_default();
    put_bytes(out, &json);
}

/// An insert's parts, borrowed from the caller, so the insert path encodes
/// its record without building an [`Operation`] from clones of the record.
///
/// The internal id and the level are not here. The level is drawn after the
/// record is sized, so [`Operation::encode_insert`] leaves both at zero and
/// [`Operation::stamp_insert`] writes them once they are known.
pub struct InsertParts<'a> {
    pub id: &'a str,
    pub vector: &'a [f32],
    pub metadata: &'a HashMap<String, Value>,
    pub sparse: Option<SparseRef<'a>>,
}

/// The removal layout, written once for both encoders.
fn write_remove(out: &mut Vec<u8>, ids: &[String]) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a field's count inside a payload, held by the payload ceiling, since the writer refuses a longer payload"
    )]
    out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    for id in ids {
        put_bytes(out, id.as_bytes());
    }
}

/// An upper bound on the bytes JSON writes for `text` as a string, its
/// quotes included: six a byte, the longest escape it writes for one.
fn text_bound(text: &str) -> usize {
    text.len().saturating_mul(6).saturating_add(2)
}

/// An upper bound on the bytes JSON writes for `value`: a number at the
/// longest form an integer or a double takes, and a separator after every
/// element and every entry.
fn json_bound(value: &Value) -> usize {
    match value {
        Value::Null => 4,
        Value::Bool(_) => 5,
        Value::Number(_) => 25,
        Value::String(text) => text_bound(text),
        Value::Array(items) => items.iter().fold(2usize, |sum, item| {
            sum.saturating_add(json_bound(item)).saturating_add(1)
        }),
        Value::Object(fields) => fields.iter().fold(2usize, |sum, (key, value)| {
            sum.saturating_add(text_bound(key))
                .saturating_add(json_bound(value))
                .saturating_add(2)
        }),
    }
}

/// The insert layout, written once for both encoders. `json` is the
/// metadata already serialised, with its keys in order.
fn write_insert(
    out: &mut Vec<u8>,
    id: &str,
    internal_id: u64,
    level: u8,
    vector: &[f32],
    json: &[u8],
    sparse: Option<SparseRef<'_>>,
) {
    put_bytes(out, id.as_bytes());
    out.extend_from_slice(&internal_id.to_le_bytes());
    out.push(level);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a field's count inside a payload, held by the payload ceiling, since the writer refuses a longer payload"
    )]
    out.extend_from_slice(&(vector.len() as u32).to_le_bytes());
    for value in vector {
        out.extend_from_slice(&value.to_le_bytes());
    }
    put_bytes(out, json);
    match sparse {
        None => out.extend_from_slice(&NO_SPARSE.to_le_bytes()),
        Some(sparse) => {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a field's count inside a payload, held by the payload ceiling, since the writer refuses a longer payload"
            )]
            out.extend_from_slice(&(sparse.dims.len() as u32).to_le_bytes());
            for dim in sparse.dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            for value in sparse.values {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
}

/// The version 2 `Train` layout, written once for both encoders. The caller
/// holds the stamp to [`STAMP_CEILING`] and the state to its shape, which
/// the training it comes from guarantees.
fn write_train(out: &mut Vec<u8>, completed_at: &str, fitted: FittedRef<'_>) {
    debug_assert!(!completed_at.is_empty() && completed_at.len() <= STAMP_CEILING);
    put_bytes(out, completed_at.as_bytes());
    let calibration = match fitted {
        FittedRef::Codebook {
            subvectors,
            centroids,
            width,
            values,
            calibration,
        } => {
            out.push(SCHEME_CODEBOOK);
            out.extend_from_slice(&subvectors.to_le_bytes());
            out.extend_from_slice(&centroids.to_le_bytes());
            out.extend_from_slice(&width.to_le_bytes());
            let start = out.len();
            values.for_each(|value| out.extend_from_slice(&value.to_le_bytes()));
            debug_assert_eq!(
                out.len() - start,
                subvectors as usize * centroids as usize * width as usize * 4,
                "the codebook holds the values its counts name"
            );
            calibration
        }
        FittedRef::Scales(scales) => {
            out.push(SCHEME_SCALES);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a field's count inside a payload, held by the payload ceiling, since the writer refuses a longer payload"
            )]
            out.extend_from_slice(&(scales.len() as u32).to_le_bytes());
            for value in scales {
                out.extend_from_slice(&value.to_le_bytes());
            }
            None
        }
    };
    put_bytes(out, calibration.map_or(&[][..], str::as_bytes));
}

/// A position in a payload. Every read checks what remains first.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn remaining(&self) -> usize {
        self.bytes.len() - self.at
    }

    /// `len` bytes for `what`, held to what remains.
    fn take(&mut self, len: usize, what: &str) -> Result<&'a [u8], String> {
        if len > self.remaining() {
            return Err(format!(
                "the {what} needs {len} bytes and {} remain",
                self.remaining()
            ));
        }
        let out = &self.bytes[self.at..self.at + len];
        self.at += len;
        Ok(out)
    }

    fn u8(&mut self, what: &str) -> Result<u8, String> {
        Ok(self.take(1, what)?[0])
    }

    fn u32(&mut self, what: &str) -> Result<u32, String> {
        let raw = self.take(4, what)?;
        Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    fn u64(&mut self, what: &str) -> Result<u64, String> {
        let raw = self.take(8, what)?;
        let mut out = [0u8; 8];
        out.copy_from_slice(raw);
        Ok(u64::from_le_bytes(out))
    }

    /// A length-prefixed string, its length held to what remains before
    /// the bytes are read, and the bytes held to UTF-8.
    fn string(&mut self, what: &str) -> Result<String, String> {
        let len = self.u32(&format!("{what} length"))? as usize;
        let raw = self.take(len, what)?;
        std::str::from_utf8(raw)
            .map(str::to_string)
            .map_err(|e| format!("the {what} is not UTF-8: {e}"))
    }

    /// A length-prefixed JSON object holding a record's metadata, read with
    /// `serde_json`'s own limit off and every value held to the depth the
    /// binding takes; see [`crate::metadata_value`].
    fn object(&mut self, what: &str) -> Result<Map<String, Value>, String> {
        let len = self.u32(&format!("{what} length"))? as usize;
        let raw = self.take(len, what)?;
        match crate::metadata_value::record_metadata(raw) {
            Ok(Value::Object(map)) => Ok(map),
            Ok(other) => Err(format!(
                "the {what} is a JSON {} where an object was expected",
                json_kind(&other)
            )),
            Err(e) => Err(format!("the {what} is not JSON: {e}")),
        }
    }

    /// `count` values of `width` bytes each, the product held to what
    /// remains before anything is sized.
    fn values<T>(
        &mut self,
        count: usize,
        width: usize,
        what: &str,
        read: impl Fn(&[u8]) -> T,
    ) -> Result<Vec<T>, String> {
        let bytes = count
            .checked_mul(width)
            .ok_or_else(|| format!("the {what} count {count} overflows"))?;
        let raw = self.take(bytes, what)?;
        Ok(raw.chunks_exact(width).map(read).collect())
    }
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn f32_at(raw: &[u8]) -> f32 {
    f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
}

fn u32_at(raw: &[u8]) -> u32 {
    u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
}

/// Read the fields of one kind, at journal format version 1 where `legacy`
/// says so and at version 2 otherwise. Trailing bytes are the caller's
/// check.
fn decode_fields(
    c: &mut Cursor<'_>,
    kind: OperationKind,
    dim: usize,
    legacy: bool,
) -> Result<Operation, String> {
    match kind {
        OperationKind::Insert => {
            let id = c.string("id")?;
            if id.is_empty() {
                return Err("the id is empty".into());
            }
            let internal_id = c.u64("internal id")?;
            let level = c.u8("level")?;
            if level >= NB_LAYER_MAX {
                return Err(format!("level {level} is not below {NB_LAYER_MAX}"));
            }
            let width = c.u32("width")? as usize;
            if width != dim {
                return Err(format!("the vector is {width} wide and the index is {dim}"));
            }
            let vector = c.values(width, 4, "vector", f32_at)?;
            let metadata = c.object("metadata")?;
            let nnz = c.u32("sparse count")?;
            let sparse = if nnz == NO_SPARSE {
                None
            } else {
                let nnz = nnz as usize;
                // Eight bytes a posting, held before either slice is sized.
                let needed = nnz
                    .checked_mul(8)
                    .ok_or_else(|| format!("the sparse count {nnz} overflows"))?;
                if needed > c.remaining() {
                    return Err(format!(
                        "the sparse vector needs {needed} bytes and {} remain",
                        c.remaining()
                    ));
                }
                let dims = c.values(nnz, 4, "sparse dims", u32_at)?;
                let values = c.values(nnz, 4, "sparse values", f32_at)?;
                Some(SparseVector { dims, values })
            };
            Ok(Operation::Insert {
                id,
                internal_id,
                level,
                vector,
                metadata,
                sparse,
            })
        }
        OperationKind::Remove => {
            let count = c.u32("id count")? as usize;
            // Four bytes an id at least, being its length, held before the
            // list is sized.
            let least = count
                .checked_mul(4)
                .ok_or_else(|| format!("the id count {count} overflows"))?;
            if least > c.remaining() {
                return Err(format!(
                    "{count} ids need at least {least} bytes and {} remain",
                    c.remaining()
                ));
            }
            let mut ids = Vec::with_capacity(count);
            for _ in 0..count {
                ids.push(c.string("id")?);
            }
            Ok(Operation::Remove { ids })
        }
        OperationKind::UpdateMetadata => {
            let id = c.string("id")?;
            let metadata = c.object("metadata")?;
            Ok(Operation::UpdateMetadata { id, metadata })
        }
        OperationKind::Clear => Ok(Operation::Clear),
        OperationKind::Compact => Ok(Operation::Compact),
        OperationKind::RebuildQuantized => Ok(Operation::RebuildQuantized),
        OperationKind::Rebuild => {
            let m = c.u64("m")?;
            let expected_size = c.u64("expected size")?;
            let ef_construction = c.u64("ef construction")?;
            Ok(Operation::Rebuild {
                m,
                expected_size,
                ef_construction,
            })
        }
        OperationKind::Intern => {
            let term_id = c.u32("term id")?;
            let raw = c.take(c.remaining(), "term")?;
            if raw.is_empty() {
                return Err("the term is empty".into());
            }
            let term = std::str::from_utf8(raw)
                .map_err(|e| format!("the term is not UTF-8: {e}"))?
                .to_string();
            Ok(Operation::Intern { term_id, term })
        }
        OperationKind::Train if legacy => {
            let raw = c.take(c.remaining(), "stamp")?;
            if raw.is_empty() {
                return Err("the stamp is empty".into());
            }
            let completed_at = std::str::from_utf8(raw)
                .map_err(|e| format!("the stamp is not UTF-8: {e}"))?
                .to_string();
            Ok(Operation::Train {
                completed_at,
                fitted: None,
            })
        }
        OperationKind::Train => decode_train(c, dim),
        OperationKind::AddMetadata => {
            let count = c.u32("pair count")? as usize;
            // Eight bytes a pair at least, being two lengths, held before
            // the list is sized.
            let least = count
                .checked_mul(8)
                .ok_or_else(|| format!("the pair count {count} overflows"))?;
            if least > c.remaining() {
                return Err(format!(
                    "{count} pairs need at least {least} bytes and {} remain",
                    c.remaining()
                ));
            }
            let mut pairs = Vec::with_capacity(count);
            for _ in 0..count {
                let key = c.string("key")?;
                let value = c.string("value")?;
                pairs.push((key, value));
            }
            Ok(Operation::AddMetadata { pairs })
        }
        OperationKind::Commit => Ok(Operation::Commit {
            first: c.u64("first sequence")?,
        }),
        OperationKind::Abort => {
            let first = c.u64("first sequence")?;
            let code = c.u8("reason")?;
            let reason = AbortReason::from_code(code)
                .ok_or_else(|| format!("reason {code} is not one this build knows"))?;
            Ok(Operation::Abort { first, reason })
        }
    }
}

/// The version 2 `Train` payload. Every count is held to `dim` and to what
/// remains of the payload before anything is sized from it. Holding the
/// counts to the quantizer the collection declares is the replay's check.
fn decode_train(c: &mut Cursor<'_>, dim: usize) -> Result<Operation, String> {
    let len = c.u32("stamp length")? as usize;
    if len == 0 {
        return Err("the stamp is empty".into());
    }
    if len > STAMP_CEILING {
        return Err(format!(
            "the stamp is {len} bytes and a stamp is at most {STAMP_CEILING}"
        ));
    }
    let completed_at = std::str::from_utf8(c.take(len, "stamp")?)
        .map_err(|e| format!("the stamp is not UTF-8: {e}"))?
        .to_string();
    let fitted = match c.u8("scheme")? {
        SCHEME_CODEBOOK => {
            let subvectors = c.u32("subvector count")?;
            let centroids = c.u32("centroid count")?;
            let width = c.u32("centroid width")?;
            if subvectors == 0 || width == 0 {
                return Err(format!(
                    "the codebook has {subvectors} subvectors of width {width}, and both are at \
                     least 1"
                ));
            }
            if (subvectors as usize).checked_mul(width as usize) != Some(dim) {
                return Err(format!(
                    "the codebook has {subvectors} subvectors of width {width}, which do not \
                     make the index's width of {dim}"
                ));
            }
            if centroids == 0 || centroids as usize > MOST_CENTROIDS {
                return Err(format!(
                    "the codebook has {centroids} centroids a subvector, and a codebook has 1 \
                     to {MOST_CENTROIDS}"
                ));
            }
            let count = dim
                .checked_mul(centroids as usize)
                .ok_or_else(|| format!("the codebook of {centroids} centroids overflows"))?;
            let values = c.values(count, 4, "codebook", f32_at)?;
            let calibration = read_calibration(c)?;
            Fitted::Codebook {
                subvectors,
                centroids,
                width,
                values,
                calibration,
            }
        }
        SCHEME_SCALES => {
            let width = c.u32("scale count")? as usize;
            if width != dim {
                return Err(format!(
                    "the record carries {width} scales and the index is {dim} wide"
                ));
            }
            let values = c.values(width, 4, "scales", f32_at)?;
            if read_calibration(c)?.is_some() {
                return Err(
                    "the record carries a rerank calibration beside scales, and a scalar index \
                     measures none"
                        .into(),
                );
            }
            Fitted::Scales { values }
        }
        other => return Err(format!("scheme {other} is not one this build knows")),
    };
    Ok(Operation::Train {
        completed_at,
        fitted: Some(fitted),
    })
}

/// A `Train` record's rerank calibration, being its JSON as UTF-8 or none
/// where its length is zero.
fn read_calibration(c: &mut Cursor<'_>) -> Result<Option<String>, String> {
    let len = c.u32("calibration length")? as usize;
    if len == 0 {
        return Ok(None);
    }
    std::str::from_utf8(c.take(len, "calibration")?)
        .map(|text| Some(text.to_string()))
        .map_err(|e| format!("the calibration is not UTF-8: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocations::{bounded, read_bound};
    use crate::frame::fuzz::{Rng, HOSTILE};
    use crate::journal::JOURNAL_MAX_PAYLOAD;
    use serde_json::json;

    const DIM: usize = 4;

    fn record(kind: OperationKind, payload: &[u8]) -> JournalRecord<'_> {
        JournalRecord {
            sequence: 17,
            kind,
            offset: 167,
            payload,
        }
    }

    fn decode(kind: OperationKind, payload: &[u8]) -> Result<Operation, Error> {
        Operation::decode(&record(kind, payload), DIM, "t.zdbwal")
    }

    fn decode_legacy(kind: OperationKind, payload: &[u8]) -> Result<Operation, Error> {
        Operation::decode_legacy(&record(kind, payload), DIM, "t.zdbwal")
    }

    fn refused(kind: OperationKind, payload: &[u8]) -> String {
        refused_by(decode(kind, payload))
    }

    fn refused_legacy(kind: OperationKind, payload: &[u8]) -> String {
        refused_by(decode_legacy(kind, payload))
    }

    fn refused_by(decoded: Result<Operation, Error>) -> String {
        match decoded {
            Err(Error::JournalRecordInvalid {
                file,
                sequence,
                at,
                detail,
            }) => {
                assert_eq!(file, "t.zdbwal");
                assert_eq!(sequence, 17);
                assert_eq!(at, 167);
                detail
            }
            Err(other) => panic!("expected a record refusal, got {other:?}"),
            Ok(op) => panic!("expected a record refusal, got {op:?}"),
        }
    }

    fn metadata() -> Map<String, Value> {
        let mut map = Map::new();
        map.insert("category".into(), Value::String("tools".into()));
        map.insert("count".into(), Value::from(3));
        map.insert(
            "tags".into(),
            Value::Array(vec![Value::from("a"), Value::from("b")]),
        );
        map
    }

    fn every_operation() -> Vec<Operation> {
        vec![
            Operation::Insert {
                id: "doc-1".into(),
                internal_id: 42,
                level: 3,
                vector: vec![1.0, -2.5, 0.0, 1e-7],
                metadata: metadata(),
                sparse: Some(SparseVector {
                    dims: vec![3, 9, 1000],
                    values: vec![1.0, 2.0, 0.5],
                }),
            },
            Operation::Insert {
                id: "ü".into(),
                internal_id: u64::MAX,
                level: 0,
                vector: vec![0.0; 4],
                metadata: Map::new(),
                sparse: None,
            },
            Operation::Remove { ids: vec![] },
            Operation::Remove {
                ids: vec!["a".into(), "".into(), "cé".into()],
            },
            Operation::UpdateMetadata {
                id: "doc-1".into(),
                metadata: metadata(),
            },
            Operation::Clear,
            Operation::Compact,
            Operation::Rebuild {
                m: 24,
                expected_size: 100_000,
                ef_construction: 400,
            },
            Operation::Intern {
                term_id: 7,
                term: "zebra".into(),
            },
            Operation::Train {
                completed_at: "2026-01-02T03:04:05.678Z".into(),
                fitted: Some(Fitted::Codebook {
                    subvectors: 2,
                    centroids: 3,
                    width: 2,
                    values: (0..12).map(|v| v as f32 * 0.5 - 2.0).collect(),
                    calibration: Some(r#"{"fetch":40,"exponent":0.25}"#.into()),
                }),
            },
            Operation::Train {
                completed_at: "2026-01-02T03:04:05+00:00".into(),
                fitted: Some(Fitted::Codebook {
                    subvectors: 1,
                    centroids: 2,
                    width: 4,
                    values: vec![1.0, -1.0, 0.5, 0.0, 2.0, 3.0, -4.0, 1e-7],
                    calibration: None,
                }),
            },
            Operation::Train {
                completed_at: "x".into(),
                fitted: Some(Fitted::Scales {
                    values: vec![0.01, 1.0, 0.5, 3.25],
                }),
            },
            Operation::AddMetadata { pairs: vec![] },
            Operation::AddMetadata {
                pairs: vec![("k".into(), "v".into()), ("".into(), "".into())],
            },
            Operation::RebuildQuantized,
            Operation::Commit { first: 1 },
            Operation::Commit { first: u64::MAX },
            Operation::Abort {
                first: 9,
                reason: AbortReason::SyncFailed,
            },
            Operation::Abort {
                first: 9,
                reason: AbortReason::WriteFailed,
            },
        ]
    }

    /// A commit is the first sequence of its call, and an abort is that
    /// sequence and a reason byte, laid out as the module says. A reason
    /// this build does not know fails the record.
    #[test]
    fn the_framing_records_lay_out_as_documented() {
        let mut out = Vec::new();
        Operation::Commit {
            first: 0x0102_0304_0506_0708,
        }
        .encode(&mut out);
        assert_eq!(out, 0x0102_0304_0506_0708u64.to_le_bytes());
        Operation::Abort {
            first: 7,
            reason: AbortReason::SyncFailed,
        }
        .encode(&mut out);
        let mut expected = 7u64.to_le_bytes().to_vec();
        expected.push(1);
        assert_eq!(out, expected);
        assert_eq!(AbortReason::SyncFailed.code(), 1);
        assert_eq!(AbortReason::WriteFailed.code(), 2);
        for code in [1u8, 2] {
            assert_eq!(
                AbortReason::from_code(code).map(AbortReason::code),
                Some(code)
            );
        }
        for code in [0u8, 3, 255] {
            assert_eq!(AbortReason::from_code(code), None);
            let mut payload = 7u64.to_le_bytes().to_vec();
            payload.push(code);
            assert_eq!(
                refused(OperationKind::Abort, &payload),
                format!("reason {code} is not one this build knows")
            );
        }
        assert!(refused(OperationKind::Commit, &[0; 7]).contains("first sequence"));
        assert!(refused(OperationKind::Abort, &[0; 8]).contains("reason"));
    }

    /// Every operation encodes and decodes to itself, under the kind it
    /// names.
    #[test]
    fn every_operation_round_trips() {
        let mut out = Vec::new();
        for op in every_operation() {
            op.encode(&mut out);
            let back = decode(op.kind(), &out).unwrap();
            assert_eq!(back, op);
        }
        // Encoding clears the buffer first.
        Operation::Clear.encode(&mut out);
        assert!(out.is_empty());
    }

    /// The insert path's borrowed encoder writes what `encode` writes for
    /// the same insert once the id and the level are stamped in, whatever
    /// order the hash map hands its keys out, and before the stamp both
    /// read zero.
    #[test]
    fn the_borrowed_insert_encoder_matches_encode_once_stamped() {
        let mut map: HashMap<String, Value> = HashMap::new();
        for (i, key) in ["zeta", "alpha", "mid", "beta", "omega", "kappa"]
            .iter()
            .enumerate()
        {
            map.insert(key.to_string(), json!({ "n": i, "tags": ["x", i] }));
        }
        let sparse = SparseVector {
            dims: vec![3, 9, 1000],
            values: vec![1.0, 2.0, 0.5],
        };
        let vector = vec![1.0, -2.5, 0.0, 1e-7];
        let parts = InsertParts {
            id: "doc-1",
            vector: &vector,
            metadata: &map,
            sparse: Some(sparse.as_ref()),
        };
        let mut borrowed = Vec::new();
        Operation::encode_insert(&parts, &mut borrowed);
        match decode(OperationKind::Insert, &borrowed).unwrap() {
            Operation::Insert {
                internal_id, level, ..
            } => {
                assert_eq!(internal_id, 0);
                assert_eq!(level, 0);
            }
            other => panic!("{other:?}"),
        }
        Operation::stamp_insert(&mut borrowed, 0x0102_0304_0506_0708, 7);
        let mut whole = Vec::new();
        Operation::Insert {
            id: "doc-1".into(),
            internal_id: 0x0102_0304_0506_0708,
            level: 7,
            vector: vector.clone(),
            metadata: map.clone().into_iter().collect(),
            sparse: Some(sparse),
        }
        .encode(&mut whole);
        assert_eq!(borrowed, whole);
        // The buffer is cleared first, and no sparse half is the marker.
        let parts = InsertParts {
            id: "ü",
            vector: &vector,
            metadata: &HashMap::new(),
            sparse: None,
        };
        Operation::encode_insert(&parts, &mut borrowed);
        Operation::stamp_insert(&mut borrowed, 1, 0);
        Operation::Insert {
            id: "ü".into(),
            internal_id: 1,
            level: 0,
            vector: vector.clone(),
            metadata: Map::new(),
            sparse: None,
        }
        .encode(&mut whole);
        assert_eq!(borrowed, whole);
    }

    /// The insert layout is what the module says, byte for byte.
    #[test]
    fn an_insert_lays_out_as_documented() {
        let mut out = Vec::new();
        Operation::Insert {
            id: "ab".into(),
            internal_id: 0x0102_0304_0506_0708,
            level: 5,
            vector: vec![1.0, 2.0, 3.0, 4.0],
            metadata: Map::new(),
            sparse: Some(SparseVector {
                dims: vec![9],
                values: vec![1.5],
            }),
        }
        .encode(&mut out);
        let mut want = Vec::new();
        want.extend_from_slice(&2u32.to_le_bytes());
        want.extend_from_slice(b"ab");
        want.extend_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
        want.push(5);
        want.extend_from_slice(&4u32.to_le_bytes());
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            want.extend_from_slice(&v.to_le_bytes());
        }
        want.extend_from_slice(&2u32.to_le_bytes());
        want.extend_from_slice(b"{}");
        want.extend_from_slice(&1u32.to_le_bytes());
        want.extend_from_slice(&9u32.to_le_bytes());
        want.extend_from_slice(&1.5f32.to_le_bytes());
        assert_eq!(out, want);
        // No sparse vector is the marker alone.
        let mut out = Vec::new();
        Operation::Insert {
            id: "a".into(),
            internal_id: 1,
            level: 0,
            vector: vec![0.0; 4],
            metadata: Map::new(),
            sparse: None,
        }
        .encode(&mut out);
        assert_eq!(&out[out.len() - 4..], &u32::MAX.to_le_bytes());
    }

    /// An insert's id length is held to what remains before the id is
    /// read, and an empty id is refused.
    #[test]
    fn an_insert_id_length_is_held_to_the_payload() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&(1u32 << 30).to_le_bytes());
        payload.extend_from_slice(b"ab");
        assert_eq!(
            refused(OperationKind::Insert, &payload),
            "the id needs 1073741824 bytes and 2 remain"
        );
        let mut payload = Vec::new();
        payload.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(refused(OperationKind::Insert, &payload), "the id is empty");
        assert!(refused(OperationKind::Insert, &[]).contains("id length"));
        let mut payload = Vec::new();
        payload.extend_from_slice(&2u32.to_le_bytes());
        payload.extend_from_slice(&[0xFF, 0xFE]);
        assert!(refused(OperationKind::Insert, &payload).contains("not UTF-8"));
    }

    /// An insert's level is held below `NB_LAYER_MAX` before the record
    /// is applied, since the graph asserts on it.
    #[test]
    fn an_insert_level_is_held_below_the_layer_ceiling() {
        let base = Operation::Insert {
            id: "a".into(),
            internal_id: 1,
            level: NB_LAYER_MAX - 1,
            vector: vec![0.0; 4],
            metadata: Map::new(),
            sparse: None,
        };
        let mut out = Vec::new();
        base.encode(&mut out);
        assert!(decode(OperationKind::Insert, &out).is_ok());
        let level_at = 4 + 1 + 8;
        out[level_at] = NB_LAYER_MAX;
        assert_eq!(
            refused(OperationKind::Insert, &out),
            format!("level {NB_LAYER_MAX} is not below {NB_LAYER_MAX}")
        );
        out[level_at] = 255;
        assert!(refused(OperationKind::Insert, &out).contains("level 255"));
    }

    /// An insert's width is held equal to the index's `dim` before the
    /// vector is read, so a width of a billion on a short payload sizes
    /// nothing and names the width.
    #[test]
    fn an_insert_width_is_held_to_the_declared_dim() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&1u32.to_le_bytes());
        payload.push(b'a');
        payload.extend_from_slice(&1u64.to_le_bytes());
        payload.push(0);
        let width_at = payload.len();
        payload.extend_from_slice(&(1u32 << 30).to_le_bytes());
        assert_eq!(
            refused(OperationKind::Insert, &payload),
            "the vector is 1073741824 wide and the index is 4"
        );
        payload[width_at..width_at + 4].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(
            refused(OperationKind::Insert, &payload),
            "the vector is 3 wide and the index is 4"
        );
        // The right width on a payload too short to hold it.
        payload[width_at..width_at + 4].copy_from_slice(&4u32.to_le_bytes());
        payload.extend_from_slice(&[0u8; 15]);
        assert_eq!(
            refused(OperationKind::Insert, &payload),
            "the vector needs 16 bytes and 15 remain"
        );
    }

    /// An insert's metadata length is held to what remains, and the bytes
    /// are held to a JSON object.
    #[test]
    fn an_insert_metadata_is_held_to_a_json_object() {
        let mut prefix = Vec::new();
        prefix.extend_from_slice(&1u32.to_le_bytes());
        prefix.push(b'a');
        prefix.extend_from_slice(&1u64.to_le_bytes());
        prefix.push(0);
        prefix.extend_from_slice(&4u32.to_le_bytes());
        prefix.extend_from_slice(&[0u8; 16]);
        let with = |json: &[u8], len: u32| {
            let mut p = prefix.clone();
            p.extend_from_slice(&len.to_le_bytes());
            p.extend_from_slice(json);
            p.extend_from_slice(&NO_SPARSE.to_le_bytes());
            p
        };
        assert_eq!(
            refused(OperationKind::Insert, &with(b"{}", 1 << 20)),
            "the metadata needs 1048576 bytes and 6 remain"
        );
        assert_eq!(
            refused(OperationKind::Insert, &with(b"[1]", 3)),
            "the metadata is a JSON array where an object was expected"
        );
        assert_eq!(
            refused(OperationKind::Insert, &with(b"7", 1)),
            "the metadata is a JSON number where an object was expected"
        );
        assert!(refused(OperationKind::Insert, &with(b"{", 1)).contains("not JSON"));
        match decode(OperationKind::Insert, &with(br#"{"k":[1,2]}"#, 11)).unwrap() {
            Operation::Insert { metadata, .. } => {
                assert_eq!(
                    metadata.get("k"),
                    Some(&Value::Array(vec![1.into(), 2.into()]))
                );
            }
            other => panic!("{other:?}"),
        }
    }

    /// An insert's and an update's metadata are read to the depth the
    /// binding takes: a field of 127 lists with the innermost empty decodes,
    /// and one of 128 or of 100,000 is refused in the words of the limit,
    /// without the read recursing past the bound.
    #[test]
    fn a_records_metadata_is_read_to_the_depth_the_binding_takes() {
        let mut insert = Vec::new();
        insert.extend_from_slice(&1u32.to_le_bytes());
        insert.push(b'a');
        insert.extend_from_slice(&1u64.to_le_bytes());
        insert.push(0);
        insert.extend_from_slice(&4u32.to_le_bytes());
        insert.extend_from_slice(&[0u8; 16]);
        let mut update = Vec::new();
        update.extend_from_slice(&1u32.to_le_bytes());
        update.push(b'a');
        let field = |levels: usize| {
            format!("{{\"k\":{}{}}}", "[".repeat(levels), "]".repeat(levels)).into_bytes()
        };
        let with = |prefix: &[u8], json: &[u8], kind: OperationKind| {
            let mut p = prefix.to_vec();
            p.extend_from_slice(&(json.len() as u32).to_le_bytes());
            p.extend_from_slice(json);
            if kind == OperationKind::Insert {
                p.extend_from_slice(&NO_SPARSE.to_le_bytes());
            }
            p
        };
        for (kind, prefix) in [
            (OperationKind::Insert, &insert),
            (OperationKind::UpdateMetadata, &update),
        ] {
            assert!(
                decode(kind, &with(prefix, &field(127), kind)).is_ok(),
                "{kind:?}"
            );
            for levels in [128, 100_000] {
                let words = refused(kind, &with(prefix, &field(levels), kind));
                assert!(
                    words.starts_with("the metadata is not JSON: recursion limit exceeded"),
                    "{kind:?} {levels}: {words}"
                );
            }
        }
    }

    /// An insert's sparse count is `u32::MAX` for none, else held to eight
    /// bytes a posting against what remains before either slice is sized.
    #[test]
    fn an_insert_sparse_count_is_held_before_anything_is_sized() {
        let mut prefix = Vec::new();
        prefix.extend_from_slice(&1u32.to_le_bytes());
        prefix.push(b'a');
        prefix.extend_from_slice(&1u64.to_le_bytes());
        prefix.push(0);
        prefix.extend_from_slice(&4u32.to_le_bytes());
        prefix.extend_from_slice(&[0u8; 16]);
        prefix.extend_from_slice(&2u32.to_le_bytes());
        prefix.extend_from_slice(b"{}");
        let with = |nnz: u32, tail: &[u8]| {
            let mut p = prefix.clone();
            p.extend_from_slice(&nnz.to_le_bytes());
            p.extend_from_slice(tail);
            p
        };
        assert!(matches!(
            decode(OperationKind::Insert, &with(NO_SPARSE, &[])).unwrap(),
            Operation::Insert { sparse: None, .. }
        ));
        assert_eq!(
            refused(OperationKind::Insert, &with(u32::MAX - 1, &[0; 8])),
            "the sparse vector needs 34359738352 bytes and 8 remain"
        );
        assert_eq!(
            refused(OperationKind::Insert, &with(2, &[0; 15])),
            "the sparse vector needs 16 bytes and 15 remain"
        );
        let mut tail = Vec::new();
        tail.extend_from_slice(&5u32.to_le_bytes());
        tail.extend_from_slice(&7u32.to_le_bytes());
        tail.extend_from_slice(&1.0f32.to_le_bytes());
        tail.extend_from_slice(&2.0f32.to_le_bytes());
        match decode(OperationKind::Insert, &with(2, &tail)).unwrap() {
            Operation::Insert {
                sparse: Some(sparse),
                ..
            } => {
                assert_eq!(sparse.dims, vec![5, 7]);
                assert_eq!(sparse.values, vec![1.0, 2.0]);
            }
            other => panic!("{other:?}"),
        }
        // A zero count is a sparse vector with no postings, which is not
        // the same as none.
        assert!(matches!(
            decode(OperationKind::Insert, &with(0, &[])).unwrap(),
            Operation::Insert {
                sparse: Some(SparseVector { .. }),
                ..
            }
        ));
    }

    /// A remove's count is held to four bytes an id against what remains
    /// before the list is sized, then each id's length against what
    /// remains.
    #[test]
    fn a_remove_count_is_held_before_the_list_is_sized() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&(1u32 << 30).to_le_bytes());
        payload.extend_from_slice(&[0; 8]);
        assert_eq!(
            refused(OperationKind::Remove, &payload),
            "1073741824 ids need at least 4294967296 bytes and 8 remain"
        );
        let mut payload = Vec::new();
        payload.extend_from_slice(&2u32.to_le_bytes());
        payload.extend_from_slice(&1u32.to_le_bytes());
        payload.push(b'a');
        payload.extend_from_slice(&9u32.to_le_bytes());
        payload.push(b'b');
        assert_eq!(
            refused(OperationKind::Remove, &payload),
            "the id needs 9 bytes and 1 remain"
        );
        assert!(refused(OperationKind::Remove, &[]).contains("id count"));
    }

    /// An intern's term is the rest of the payload, non-empty UTF-8.
    #[test]
    fn an_intern_term_is_non_empty_utf8() {
        let mut payload = 3u32.to_le_bytes().to_vec();
        assert_eq!(
            refused(OperationKind::Intern, &payload),
            "the term is empty"
        );
        payload.extend_from_slice(&[0xC3, 0x28]);
        assert!(refused(OperationKind::Intern, &payload).contains("not UTF-8"));
        assert!(refused(OperationKind::Intern, &[1, 2]).contains("term id"));
        let mut payload = 3u32.to_le_bytes().to_vec();
        payload.extend_from_slice("été".as_bytes());
        assert_eq!(
            decode(OperationKind::Intern, &payload).unwrap(),
            Operation::Intern {
                term_id: 3,
                term: "été".into()
            }
        );
    }

    /// At journal format version 1 a train's stamp is the whole payload,
    /// non-empty UTF-8, and the record carries nothing fitted. The version
    /// 2 reader refuses such a payload, since its first four bytes are read
    /// as the stamp's length.
    #[test]
    fn a_version_1_train_is_the_stamp_alone() {
        assert_eq!(
            refused_legacy(OperationKind::Train, &[]),
            "the stamp is empty"
        );
        assert!(refused_legacy(OperationKind::Train, &[0xFF]).contains("not UTF-8"));
        let legacy = Operation::Train {
            completed_at: "2025-11-30T23:59:59.999999+00:00".into(),
            fitted: None,
        };
        let mut out = Vec::new();
        legacy.encode(&mut out);
        assert_eq!(out, b"2025-11-30T23:59:59.999999+00:00");
        assert_eq!(decode_legacy(OperationKind::Train, &out).unwrap(), legacy);
        assert!(decode(OperationKind::Train, &out).is_err());
        // Every other kind reads the same at both versions.
        for op in every_operation() {
            if op.kind() == OperationKind::Train || op.kind().is_framing() {
                continue;
            }
            op.encode(&mut out);
            assert_eq!(decode_legacy(op.kind(), &out).unwrap(), op);
        }
    }

    /// A version 2 train lays out as the module says: the stamp with its
    /// length, the scheme, the counts and every value, then the
    /// calibration with its length.
    #[test]
    fn a_version_2_train_lays_out_as_documented() {
        let mut out = Vec::new();
        Operation::Train {
            completed_at: "ab".into(),
            fitted: Some(Fitted::Codebook {
                subvectors: 2,
                centroids: 1,
                width: 2,
                values: vec![1.0, 2.0, 3.0, 4.0],
                calibration: Some("{}".into()),
            }),
        }
        .encode(&mut out);
        let mut want = Vec::new();
        want.extend_from_slice(&2u32.to_le_bytes());
        want.extend_from_slice(b"ab");
        want.push(1);
        for count in [2u32, 1, 2] {
            want.extend_from_slice(&count.to_le_bytes());
        }
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            want.extend_from_slice(&v.to_le_bytes());
        }
        want.extend_from_slice(&2u32.to_le_bytes());
        want.extend_from_slice(b"{}");
        assert_eq!(out, want);

        Operation::Train {
            completed_at: "c".into(),
            fitted: Some(Fitted::Scales {
                values: vec![0.5; 4],
            }),
        }
        .encode(&mut out);
        let mut want = Vec::new();
        want.extend_from_slice(&1u32.to_le_bytes());
        want.push(b'c');
        want.push(2);
        want.extend_from_slice(&4u32.to_le_bytes());
        for _ in 0..4 {
            want.extend_from_slice(&0.5f32.to_le_bytes());
        }
        want.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(out, want);
    }

    /// Every count of a version 2 train is held to the index's width and to
    /// what remains before anything is sized from it, and each refusal says
    /// which.
    #[test]
    fn a_version_2_train_is_held_before_anything_is_sized() {
        let stamp = |out: &mut Vec<u8>, text: &[u8]| {
            out.extend_from_slice(&(text.len() as u32).to_le_bytes());
            out.extend_from_slice(text);
        };
        let codebook = |subvectors: u32, centroids: u32, width: u32| {
            let mut out = Vec::new();
            stamp(&mut out, b"t");
            out.push(1);
            for count in [subvectors, centroids, width] {
                out.extend_from_slice(&count.to_le_bytes());
            }
            out
        };
        assert_eq!(
            refused(OperationKind::Train, &[]),
            "the stamp length needs 4 bytes and 0 remain"
        );
        assert_eq!(
            refused(OperationKind::Train, &0u32.to_le_bytes()),
            "the stamp is empty"
        );
        let mut long = Vec::new();
        stamp(&mut long, &[b'x'; STAMP_CEILING + 1]);
        assert_eq!(
            refused(OperationKind::Train, &long),
            format!(
                "the stamp is {} bytes and a stamp is at most {STAMP_CEILING}",
                STAMP_CEILING + 1
            )
        );
        let mut bad = Vec::new();
        stamp(&mut bad, &[0xFF]);
        assert!(refused(OperationKind::Train, &bad).contains("not UTF-8"));
        let mut unknown = Vec::new();
        stamp(&mut unknown, b"t");
        unknown.push(3);
        assert_eq!(
            refused(OperationKind::Train, &unknown),
            "scheme 3 is not one this build knows"
        );
        assert!(refused(OperationKind::Train, &codebook(0, 2, 4)).contains("at least 1"));
        assert!(refused(OperationKind::Train, &codebook(2, 2, 0)).contains("at least 1"));
        assert_eq!(
            refused(OperationKind::Train, &codebook(3, 2, 2)),
            "the codebook has 3 subvectors of width 2, which do not make the index's width of 4"
        );
        assert_eq!(
            refused(OperationKind::Train, &codebook(u32::MAX, 2, u32::MAX)),
            format!(
                "the codebook has {} subvectors of width {}, which do not make the index's \
                 width of 4",
                u32::MAX,
                u32::MAX
            )
        );
        assert!(refused(OperationKind::Train, &codebook(2, 0, 2)).contains("1 to 256"));
        assert!(refused(OperationKind::Train, &codebook(2, 257, 2)).contains("1 to 256"));
        // The values' bytes are held to what remains before the list is
        // sized, at the most centroids a codebook takes.
        assert_eq!(
            refused(OperationKind::Train, &codebook(2, 256, 2)),
            "the codebook needs 4096 bytes and 0 remain"
        );
        let mut scales = Vec::new();
        stamp(&mut scales, b"t");
        scales.push(2);
        scales.extend_from_slice(&5u32.to_le_bytes());
        assert_eq!(
            refused(OperationKind::Train, &scales),
            "the record carries 5 scales and the index is 4 wide"
        );
        let mut scales = Vec::new();
        stamp(&mut scales, b"t");
        scales.push(2);
        scales.extend_from_slice(&4u32.to_le_bytes());
        scales.extend_from_slice(&[0; 16]);
        let mut beside = scales.clone();
        beside.extend_from_slice(&2u32.to_le_bytes());
        beside.extend_from_slice(b"{}");
        assert!(refused(OperationKind::Train, &beside).contains("beside scales"));
        let mut not_utf8 = codebook(1, 1, 4);
        not_utf8.extend_from_slice(&[0; 16]);
        not_utf8.extend_from_slice(&1u32.to_le_bytes());
        not_utf8.push(0xFF);
        assert!(refused(OperationKind::Train, &not_utf8).contains("calibration is not UTF-8"));
        let mut huge = codebook(1, 1, 4);
        huge.extend_from_slice(&[0; 16]);
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            refused(OperationKind::Train, &huge),
            "the calibration needs 4294967295 bytes and 0 remain"
        );
        scales.extend_from_slice(&0u32.to_le_bytes());
        assert!(decode(OperationKind::Train, &scales).is_ok());
        scales.push(0);
        assert_eq!(
            refused(OperationKind::Train, &scales),
            "1 bytes follow the last field of the train payload"
        );
    }

    /// The borrowed encoder writes what `encode` writes for the same
    /// training, from a codebook held nested as the quantizer holds it, and
    /// from scales.
    #[test]
    fn the_borrowed_train_encoder_matches_encode() {
        for op in every_operation() {
            let Operation::Train {
                completed_at,
                fitted: Some(fitted),
            } = &op
            else {
                continue;
            };
            let mut whole = Vec::new();
            op.encode(&mut whole);
            let mut borrowed = vec![7u8; 3];
            let nested: Vec<Vec<Vec<f32>>>;
            let parts = match fitted {
                Fitted::Codebook {
                    subvectors,
                    centroids,
                    width,
                    values,
                    calibration,
                } => {
                    nested = values
                        .chunks(*centroids as usize * *width as usize)
                        .map(|sub| sub.chunks(*width as usize).map(<[f32]>::to_vec).collect())
                        .collect();
                    FittedRef::Codebook {
                        subvectors: *subvectors,
                        centroids: *centroids,
                        width: *width,
                        values: Values::Nested(&nested),
                        calibration: calibration.as_deref(),
                    }
                }
                Fitted::Scales { values } => FittedRef::Scales(values),
            };
            Operation::encode_train(completed_at, parts, &mut borrowed);
            assert_eq!(borrowed, whole);
        }
    }

    /// A rebuild is exactly three `u64`s.
    #[test]
    fn a_rebuild_is_exactly_three_numbers() {
        assert!(refused(OperationKind::Rebuild, &[0; 23]).contains("ef construction"));
        assert_eq!(
            refused(OperationKind::Rebuild, &[0; 25]),
            "1 bytes follow the last field of the rebuild payload"
        );
        assert_eq!(
            decode(OperationKind::Rebuild, &[0; 24]).unwrap(),
            Operation::Rebuild {
                m: 0,
                expected_size: 0,
                ef_construction: 0
            }
        );
    }

    /// An add metadata's count is held to eight bytes a pair against what
    /// remains before the list is sized, then each string.
    #[test]
    fn an_add_metadata_count_is_held_before_the_list_is_sized() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&u32::MAX.to_le_bytes());
        payload.extend_from_slice(&[0; 16]);
        assert_eq!(
            refused(OperationKind::AddMetadata, &payload),
            "4294967295 pairs need at least 34359738360 bytes and 16 remain"
        );
        let mut payload = Vec::new();
        payload.extend_from_slice(&1u32.to_le_bytes());
        payload.extend_from_slice(&1u32.to_le_bytes());
        payload.push(b'k');
        payload.extend_from_slice(&(1u32 << 20).to_le_bytes());
        assert_eq!(
            refused(OperationKind::AddMetadata, &payload),
            "the value needs 1048576 bytes and 0 remain"
        );
    }

    /// Trailing bytes after a payload's last field fail every kind.
    #[test]
    fn trailing_bytes_fail_every_kind() {
        let mut out = Vec::new();
        for op in every_operation() {
            let kind = op.kind();
            if kind == OperationKind::Intern {
                // The last field runs to the end, so nothing can trail it.
                continue;
            }
            op.encode(&mut out);
            out.push(0);
            let detail = refused(kind, &out);
            assert_eq!(
                detail,
                format!(
                    "1 bytes follow the last field of the {} payload",
                    kind.label()
                ),
                "{kind:?}"
            );
        }
        assert!(refused(OperationKind::Clear, &[1]).contains("clear payload"));
        assert!(refused(OperationKind::Compact, &[1, 2]).contains("2 bytes follow"));
        assert!(refused(OperationKind::RebuildQuantized, &[1]).contains("rebuild quantized"));
    }

    /// A seeded mutator over every valid payload never panics the decoder,
    /// every refusal is the decoder's own error, and a share of mutated
    /// payloads still decode, which is what proves the mutations land on
    /// values as well as on counts.
    #[test]
    fn no_mutation_of_a_valid_payload_panics_the_decoder() {
        let mut rng = Rng(0x6f60_7e3b_0f27_2ef5);
        let cases = std::env::var("ZEUSDB_FUZZ_CASES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4_000usize);
        let ops = every_operation();
        let mut encoded = Vec::new();
        for op in &ops {
            let mut out = Vec::new();
            op.encode(&mut out);
            encoded.push((op.kind(), out));
        }
        let mut accepted = 0usize;
        let mut refused_past_first_field = 0usize;
        for _ in 0..cases {
            let (kind, base) = &encoded[rng.below(encoded.len())];
            let mut blob = base.clone();
            let mutations = 1 + rng.below(3);
            for _ in 0..mutations {
                let len = blob.len();
                match rng.below(5) {
                    0 | 1 => {
                        if len > 0 {
                            let width = [1usize, 2, 4, 8][rng.below(4)];
                            let at = rng.below(len);
                            let value = HOSTILE[rng.below(HOSTILE.len())].to_le_bytes();
                            let end = (at + width).min(len);
                            blob[at..end].copy_from_slice(&value[..end - at]);
                        }
                    }
                    2 => {
                        if len > 0 {
                            let at = rng.below(len);
                            blob[at] = rng.byte();
                        }
                    }
                    3 => blob.truncate(rng.below(len + 1)),
                    _ => {
                        let extra = 1 + rng.below(16);
                        let value = rng.byte();
                        blob.extend(std::iter::repeat_n(value, extra));
                    }
                }
            }
            assert!(blob.len() <= JOURNAL_MAX_PAYLOAD);
            // The version 1 reader takes the same bytes, and differs from
            // the version 2 one on a train alone.
            match bounded(read_bound(blob.len()), || decode_legacy(*kind, &blob)) {
                Ok(_) | Err(Error::JournalRecordInvalid { .. }) => {}
                Err(other) => panic!("unexpected error at version 1 {other:?}"),
            }
            match bounded(read_bound(blob.len()), || decode(*kind, &blob)) {
                Ok(Operation::Train {
                    fitted: Some(fitted),
                    ..
                }) => {
                    accepted += 1;
                    let values = match &fitted {
                        Fitted::Codebook { values, .. } | Fitted::Scales { values } => values,
                    };
                    assert!(
                        values.len() * 4 < blob.len(),
                        "the values came from the payload"
                    );
                }
                Ok(_) => accepted += 1,
                Err(Error::JournalRecordInvalid { detail, .. }) => {
                    if !detail.contains("id length")
                        && !detail.contains("id count")
                        && !detail.contains("stamp length")
                    {
                        refused_past_first_field += 1;
                    }
                }
                Err(other) => panic!("unexpected error {other:?}"),
            }
        }
        assert!(accepted * 20 > cases, "only {accepted} of {cases} decoded");
        assert!(
            refused_past_first_field * 4 > cases,
            "only {refused_past_first_field} of {cases} reached past the first field"
        );
    }

    /// A removal encoded from the ids it names, borrowed, is the bytes the
    /// operation encodes, for no id, one, and three ids, one longer than 255
    /// bytes and one that is not ASCII among them.
    #[test]
    fn a_removal_encoded_from_borrowed_ids_is_the_removals_encoding() {
        for ids in [
            vec![],
            vec!["a".to_string()],
            vec![
                "r1".to_string(),
                "x".repeat(300),
                "caf\u{e9}-\u{1f600}".to_string(),
            ],
        ] {
            let mut owned = Vec::new();
            Operation::Remove { ids: ids.clone() }.encode(&mut owned);
            let mut borrowed = vec![9u8; 3];
            Operation::encode_remove(&ids, &mut borrowed);
            assert_eq!(borrowed, owned, "{ids:?}");
        }
    }

    /// The bound on an insert's encoded bytes is at or above what the
    /// encoder writes, for metadata of every kind a value takes, strings the
    /// encoder escapes at the most bytes a byte among them, numbers at their
    /// longest, nested arrays and maps, with and without a sparse half, and
    /// it is less than 64 bytes above it for one short field where nothing
    /// is escaped.
    #[test]
    fn the_size_bound_holds_every_insert_it_is_asked_about() {
        let metadatas: Vec<HashMap<String, Value>> = vec![
            HashMap::new(),
            HashMap::from([("cat".to_string(), json!("b"))]),
            HashMap::from([
                (
                    "escaped".to_string(),
                    json!("\u{1}\u{2}\"\\\n\t".repeat(50)),
                ),
                ("\u{1}key".to_string(), json!(-9223372036854775808i64)),
                ("big".to_string(), json!(u64::MAX)),
                ("float".to_string(), json!(-1.7976931348623157e308f64)),
                ("tiny".to_string(), json!(5e-324f64)),
                ("flag".to_string(), json!(false)),
                ("none".to_string(), Value::Null),
            ]),
            HashMap::from([(
                "nested".to_string(),
                json!({"a": [1, "two", {"three": [null, true, 3.5]}], "\u{7f}": {}}),
            )]),
            HashMap::from([("text".to_string(), json!("caf\u{e9} \u{1f600}".repeat(100)))]),
        ];
        let dims = [3u32, 9, 27];
        let values = [1.0f32, 2.0, 0.5];
        for metadata in &metadatas {
            for sparse in [
                None,
                Some(SparseRef {
                    dims: &dims,
                    values: &values,
                }),
            ] {
                let parts = InsertParts {
                    id: "r\u{e9}cord-1",
                    vector: &[0.25; 7],
                    metadata,
                    sparse,
                };
                let mut out = Vec::new();
                Operation::encode_insert(&parts, &mut out);
                let bound = Operation::insert_size_bound(&parts);
                assert!(
                    bound >= out.len(),
                    "{bound} below {} for {metadata:?}",
                    out.len()
                );
            }
        }
        let plain = HashMap::from([("cat".to_string(), json!("plain"))]);
        let parts = InsertParts {
            id: "r1",
            vector: &[0.0; 4],
            metadata: &plain,
            sparse: None,
        };
        let mut out = Vec::new();
        Operation::encode_insert(&parts, &mut out);
        let bound = Operation::insert_size_bound(&parts);
        assert!(bound < out.len() + 64, "{bound} against {}", out.len());
    }

    /// The size of a removal is the bytes its encoding takes.
    #[test]
    fn a_removals_size_is_what_it_encodes_to() {
        for ids in [vec![], vec!["r1"], vec!["", "r\u{e9}cord-2", "a longer id"]] {
            let ids: Vec<String> = ids.into_iter().map(str::to_string).collect();
            let mut out = Vec::new();
            Operation::encode_remove(&ids, &mut out);
            let text = ids.iter().map(String::len).sum();
            assert_eq!(Operation::remove_size(ids.len(), text), out.len());
        }
    }
}
