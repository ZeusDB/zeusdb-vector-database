//! The bound on a vector's norm, and a cosine vector whose squares leave the
//! range of an `f32`.
//!
//! Under l2, dot or l1 a record or a query whose Euclidean norm passes
//! `NORM_BOUND` is refused naming its norm, a query alone and in a batch, and
//! one at the bound is taken. Under cosine nothing is held to the bound. A
//! vector whose sum of squares in `f32` is a normal `f32` takes the `f32`
//! norm and division, an all-zero vector is kept as it is, and every other
//! vector, whose sum overflows or falls below the smallest normal `f32`, is
//! normalized in `f64` to unit length.

use std::path::Path;

use zeusdb_vector_core::{
    checksum_of, norm_f64, Error, Screen, SparseVector, SEGMENT_HEADER_BYTES,
};
use zeusdb_vector_sparse::SparseConfig;

use super::journal_support::TempDir;
use super::{Collection, Declaration, ParsedRecord, SparseHalf};
use crate::journal::{journal_path, Durability};

const DIM: usize = 4;

/// 2^62 as an `f32`, and the next `f32` above it.
const AT_BOUND: f32 = f32::from_bits(0x5E80_0000);
const PAST_BOUND: f32 = f32::from_bits(0x5E80_0001);

/// An empty raw collection under `metric`.
fn collection(metric: &str) -> Collection {
    Collection::build(
        Declaration::validate(DIM, metric, 8, 40, 100, Vec::new()).unwrap(),
        None,
    )
}

fn bits(vector: &[f32]) -> Vec<u32> {
    vector.iter().map(|value| value.to_bits()).collect()
}

/// A vector whose sum of squares is a normal `f32` normalizes to the bits
/// the `f32` norm and division give. One that is not all zeros and whose sum
/// of squares overflows or falls below the smallest normal `f32` normalizes
/// to unit length in the direction it had, and an all-zero vector is kept as
/// it is, its signs of zero with it.
#[test]
fn a_cosine_vector_whose_squares_leave_the_f32_range_is_stored_at_unit_length() {
    let cosine = collection("cosine");
    let plain = vec![3.0f32, -4.0, 0.5, 1e-3];
    let norm: f32 = plain.iter().map(|x| x * x).sum::<f32>().sqrt();
    let expected: Vec<f32> = plain.iter().map(|x| x / norm).collect();
    assert_eq!(
        bits(&cosine.process_vector_for_space(plain)),
        bits(&expected)
    );

    for (label, vector) in [
        ("the largest", vec![f32::MAX; DIM]),
        ("one at the largest", vec![f32::MAX, 0.0, 0.0, 0.0]),
        ("1e30 of either sign", vec![1e30, -1e30, 1e30, -1e30]),
        ("1e-30", vec![1e-30, 2e-30, 0.0, -1e-30]),
        (
            "the least subnormal",
            vec![0.0, f32::from_bits(1), 0.0, 0.0],
        ),
    ] {
        let unit = cosine.process_vector_for_space(vector.clone());
        let length = norm_f64(&unit);
        assert!((length - 1.0).abs() < 1e-6, "{label}: length {length}");
        for (given, stored) in vector.iter().zip(&unit) {
            assert_eq!(
                (*given > 0.0, *given < 0.0),
                (*stored > 0.0, *stored < 0.0),
                "{label}: a value changed its sign"
            );
        }
        let query = cosine
            .validate_query(vector)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(bits(&query), bits(&unit), "{label}: the query");
    }

    let zeros = vec![0.0f32, -0.0, 0.0, 0.0];
    assert_eq!(
        bits(&cosine.process_vector_for_space(zeros.clone())),
        bits(&zeros)
    );
}

/// Under l2, dot and l1 a record or a query whose norm passes the bound is
/// refused naming its norm, a query alone and in a batch, and one at the
/// bound is taken and searched. Under cosine the same vectors are taken.
#[test]
fn a_vector_past_the_bound_is_refused_naming_its_norm() {
    let at = vec![AT_BOUND, 0.0, 0.0, 0.0];
    let past = vec![0.0, 0.0, -PAST_BOUND, 0.0];
    for metric in ["l2", "dot", "l1"] {
        let index = collection(metric);
        let records: Vec<ParsedRecord> = (0..8u8)
            .map(|i| ParsedRecord {
                id: format!("r{i}"),
                vector: vec![f32::from(i), 1.0, -1.0, 0.5],
                sparse: None,
                metadata: Default::default(),
            })
            .collect();
        let added = index.add_records(records, Vec::new(), false);
        assert_eq!(added.total_errors, 0, "{metric}: {:?}", added.errors);

        assert_eq!(index.screen_vector(&at), Screen::Admitted, "{metric}");
        assert_eq!(
            index.screen_vector(&past),
            Screen::PastBound {
                norm: f64::from(PAST_BOUND)
            },
            "{metric}"
        );

        let query = index.validate_query(at.clone()).unwrap();
        let params = index.search_params(3, None, false, None).unwrap();
        let page = index.search_one(&query, None, params).unwrap();
        assert_eq!(page.len(), 3, "{metric}");
        assert!(
            page.iter().all(|hit| hit.score().is_finite()),
            "{metric}: a score at the bound is not finite"
        );

        match index.validate_query(past.clone()) {
            Err(Error::SearchVectorPastBound { norm }) => {
                assert_eq!(norm, f64::from(PAST_BOUND), "{metric}")
            }
            other => panic!("{metric}: a query past the bound gave {other:?}"),
        }
        match index.search_batch(&[at.clone(), past.clone()], None, params) {
            Err(Error::BatchVectorPastBound { position, norm }) => {
                assert_eq!((position, norm), (1, f64::from(PAST_BOUND)), "{metric}")
            }
            other => panic!("{metric}: a batch past the bound gave {other:?}"),
        }
    }
    assert_eq!(
        Error::SearchVectorPastBound { norm: 1e19 }.to_string(),
        "Search vector has a Euclidean norm of 1e19 (must be at most 2^62, \
         4.611686018427388e18, under l2, dot or l1)"
    );
    assert_eq!(
        Error::BatchVectorPastBound {
            position: 2,
            norm: 1e19
        }
        .to_string(),
        "Vector 2 in batch has a Euclidean norm of 1e19 (must be at most 2^62, \
         4.611686018427388e18, under l2, dot or l1)"
    );

    let cosine = collection("cosine");
    assert_eq!(cosine.screen_vector(&past), Screen::Admitted);
    cosine.validate_query(past).unwrap();
}

/// A record past the bound on a vector's norm, and one past the bound on a
/// sparse value, held by the journal alone, opens the directory read only
/// once the journal is replayed. The load names the journal as the file the
/// value came from, and refuses every change and checkpoint in the same
/// words. The engine's own add takes the vector into a journaled collection.
/// It refuses the sparse value, so that record is added with a value within
/// the bound, which is then set past it in the journal and the record's
/// checksum sealed again, as a hand edit leaves it.
/// Set the one value `held` that the journal beside `directory` holds to
/// `past`, and seal the record that holds it again. A record is its
/// sequence, its payload's length and its kind in 16 bytes, then the
/// payload, then a checksum over the 16 bytes and the payload.
fn set_past_the_bound_in_the_journal(directory: &Path, held: f32, past: f32) {
    let journal = journal_path(directory).unwrap();
    let mut found = Vec::new();
    for entry in std::fs::read_dir(&journal).unwrap() {
        let file = entry.unwrap().path();
        let data = std::fs::read(&file).unwrap();
        let places: Vec<usize> = data
            .windows(4)
            .enumerate()
            .filter(|(_, bytes)| *bytes == held.to_le_bytes())
            .map(|(at, _)| at)
            .collect();
        if !places.is_empty() {
            found.push((file, data, places));
        }
    }
    assert_eq!(found.len(), 1, "one segment holds the value");
    let (file, mut data, places) = found.pop().unwrap();
    assert_eq!(places.len(), 1, "the segment holds the value once");
    let at = places[0];
    data[at..at + 4].copy_from_slice(&past.to_le_bytes());
    let mut start = SEGMENT_HEADER_BYTES;
    let end = loop {
        let length = u32::from_le_bytes(data[start + 8..start + 12].try_into().unwrap());
        let end = start + 16 + length as usize;
        if start < at && at < end {
            break end;
        }
        start = end + 8;
    };
    let sum = checksum_of(&data[start..end]);
    data[end..end + 8].copy_from_slice(&sum.to_le_bytes());
    std::fs::write(&file, &data).unwrap();
}

#[test]
fn a_replayed_record_past_a_bound_opens_the_directory_read_only_naming_the_journal() {
    let temp = TempDir::new("bound-tests");
    for sparse in [false, true] {
        let mut declaration = Declaration::validate(DIM, "l2", 8, 40, 100, Vec::new()).unwrap();
        if sparse {
            declaration = declaration
                .with_sparse("terms", SparseConfig::default())
                .unwrap();
        }
        let collection = Collection::build(declaration, None);
        let record = |id: &str, vector: Vec<f32>, value: f32| ParsedRecord {
            id: id.to_string(),
            vector,
            sparse: sparse.then(|| {
                SparseHalf::Vector(SparseVector {
                    dims: vec![1],
                    values: vec![value],
                })
            }),
            metadata: Default::default(),
        };
        let within: Vec<ParsedRecord> = (0..8u8)
            .map(|i| record(&format!("r{i}"), vec![f32::from(i), 1.0, -1.0, 0.5], 1.0))
            .collect();
        let added = collection.add_records(within, Vec::new(), false);
        assert_eq!(added.total_errors, 0, "{sparse}: {:?}", added.errors);
        let path = temp.at(if sparse { "sparse.zdb" } else { "dense.zdb" });
        let path = path.to_str().unwrap();
        collection.journal_to(path, Durability::PerCall).unwrap();
        let past = if sparse {
            record("past", vec![0.5, 0.5, 0.5, 0.5], 1234.5)
        } else {
            record("past", vec![0.0, 0.0, -PAST_BOUND, 0.0], 1.0)
        };
        let added = collection.add_records(vec![past], Vec::new(), false);
        assert_eq!(added.total_errors, 0, "{sparse}: {:?}", added.errors);
        drop(collection);
        if sparse {
            set_past_the_bound_in_the_journal(Path::new(path), 1234.5, 2e12);
        }

        let (loaded, recovery) = Collection::recover(path, None, Durability::PerCall).unwrap();
        let journal = journal_path(Path::new(path)).unwrap();
        let journal = journal.file_name().unwrap().to_string_lossy().into_owned();
        let held = if sparse {
            format!("the sparse value {:e} at index 0 of 'past'", 2e12f32)
        } else {
            format!(
                "the vector of 'past', whose Euclidean norm is {:e}",
                f64::from(PAST_BOUND)
            )
        };
        let reason = recovery
            .read_only
            .unwrap_or_else(|| panic!("{sparse}: the load opens read only"));
        assert!(
            reason.starts_with(&format!("{journal} holds {held}, past 2^")),
            "{sparse}: {reason}"
        );
        assert_eq!(recovery.replayed, 1, "{sparse}");
        let refused = loaded.add_records(
            vec![record("more", vec![1.0, 1.0, 1.0, 1.0], 1.0)],
            Vec::new(),
            false,
        );
        assert_eq!(refused.total_errors, 1, "{sparse}");
        assert!(
            refused.errors[0].contains(&reason),
            "{sparse}: {:?}",
            refused.errors
        );
        let checkpoint = loaded.checkpoint().unwrap_err().to_string();
        assert!(checkpoint.contains(&reason), "{sparse}: {checkpoint}");
    }
}
