//! What the index reports about itself.
//!
//! `stats` is the memory accounting as well as the counters, and it is the
//! one call that prices every structure the index holds. The four reports
//! beside it are the bodies of Python methods that do nothing but ask this file
//! a question, so the documented surface stays on the entry point and the work
//! stays here.

use super::{Collection, QuantizationScheme, StorageMode};
use crate::journal::Durability;
use crate::{
    default_rerank_fetch, requested_rerank_fetch, rerank_fetch_ceiling, RERANK_CALIBRATION_PAGES,
    RERANK_CALIBRATION_TOP_K,
};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::Ordering;
use std::time::Instant;
use tracing::{debug, info};
use zeusdb_vector_core::{
    table_buckets, table_bytes_of, thread_count, Error, MetadataStore, SizedMap, VectorIndex,
};

/// The target every record this file emits carries. See the parent module.
const LOG_TARGET: &str = "zeusdb_vector_database::hnsw_index::stats";

/// A table this file prices at the buckets it holds. See
/// `zeusdb_vector_core::table`.
trait PricedTable {
    fn priced_bytes(&self) -> usize;
}

/// A map no removal reaches, so its capacity counts every slot of its table
/// and the buckets derived from it are the table's own.
impl<K, V, S> PricedTable for HashMap<K, V, S> {
    fn priced_bytes(&self) -> usize {
        table_bytes_of::<K, V>(table_buckets(self.capacity()))
    }
}

/// A map that sees removals, priced at the buckets kept beside it, which
/// count the slots its removals leave.
impl<K, V> PricedTable for SizedMap<K, V> {
    fn priced_bytes(&self) -> usize {
        self.table_bytes()
    }
}

/// Bytes a table asks the allocator for.
///
/// The bucket array and the control bytes. What a key or a value owns on the
/// heap is not counted here, because only the caller knows what that is: the
/// `Vec` in `pq_codes` is a 24 byte header inside the bucket and `subvectors`
/// bytes outside it, and that outside part is already reported as
/// `quantized_codes_memory_mb`.
fn table_bytes<T: PricedTable + ?Sized>(table: &T) -> usize {
    table.priced_bytes()
}

/// Bytes the text of a map's keys holds on the heap.
///
/// A `String` is a 24 byte header inside the bucket and its text outside it.
/// The scan is over the bucket array rather than over the heap, since a
/// `String`'s length sits in the header, so it is a linear read and not one
/// pointer chase per key.
fn key_text_bytes<V, S>(map: &HashMap<String, V, S>) -> usize {
    map.keys().map(|id| id.len()).sum()
}

/// Bytes the metadata store is priced at: its own storage, and its field
/// names in the table that finds a name's symbol, with their text.
pub(super) fn metadata_bytes(store: &MetadataStore) -> usize {
    let names = store.key_table();
    store.heap_bytes() + table_bytes(names) + key_text_bytes(names)
}

impl Collection {
    /// Every counter and every memory figure, as `get_stats` reports them.
    ///
    /// Past the debug assertion at its start, which holds the guards of the
    /// position check together, every guard is taken alone and released
    /// within its own statement, and the map is built from the captured
    /// values with nothing held. No guard is held while another is taken,
    /// and none is read a second time while it is held, which would deadlock
    /// the moment a writer queued between the two reads, because a reader
    /// queues behind a waiting writer.
    ///
    /// The counts are therefore point in time rather than one snapshot, which
    /// a statistics call can afford: mutations are serialised by `writers`, so
    /// the figures can disagree by at most the records one in flight operation
    /// has partially applied, and no caller reads two of these keys as a
    /// consistency check. Nothing here re-enters a helper that locks; the
    /// storage mode, the training progress and the vectors still needed are
    /// derived from the captured values by the same rules the helpers apply.
    pub fn stats(&self) -> BTreeMap<String, String> {
        // With the holes unbounded, since this takes no `writers` and can
        // land between a removal batch and its close-up.
        debug_assert!(
            self.positions_agree_any_holes(),
            "every per-record structure agrees with the positions the records hold"
        );

        // The record count and, from the same guard, what the id store
        // occupies: the text of every id once, an entry per position, the
        // forward table's buckets and tags, and the live set's words at one
        // per sixty-four positions. Every `bookkeeping` term below is one
        // structure's own storage, and none of them is the payload the other
        // memory keys price. See `index_bookkeeping_memory_mb`. The part of
        // the id store no record has been written into is read with it.
        let (live, mut bookkeeping, ids_reserved) = {
            let ids = self.ids.read().unwrap();
            (ids.len(), ids.heap_bytes(), ids.reserved_bytes())
        };

        // Nodes the graph holds, which exceeds the live record count by exactly the
        // number of nodes removal and overwrite have stranded. `compact` reclaims the
        // difference. The quantized flag rides along so nothing below has to go
        // back to the graph lock for it.
        // The raw vector store is inside the graph, so its size and the
        // graph's own size come from one guard. The figure
        // `raw_vectors_memory_mb` reports is the store alone.
        // `graph_memory_mb` is everything the graph holds apart from the raw
        // vectors, being the adjacency, the levels, the origin ids, their
        // inverse and, on a quantized graph, the codes it scores against. The
        // raw vectors are reported under their own key wherever they sit, which
        // is the graph's own store on a raw index and the store beside the
        // codes on a `quantized_with_raw` one.
        let (
            graph_nodes,
            graph_memory_mb,
            graph_quantized,
            keeps_raw,
            raw_bytes,
            reserved_bytes,
            dense_live_bytes,
            int8_row_width,
            int8_saturated,
        ) = {
            let index = self.dense().index.read().unwrap();
            let hnsw = index.graph();
            let quantized = hnsw.is_quantized();
            let graph_bytes = hnsw.links_memory_bytes()
                + if quantized {
                    hnsw.store_memory_bytes()
                } else {
                    0
                };
            // The same division, taken again at the gap between capacity and
            // length, so the two figures are the same structures priced twice.
            let graph_reserved = hnsw.links_reserved_bytes()
                + if quantized {
                    hnsw.store_reserved_bytes()
                } else {
                    0
                };
            let nodes = hnsw.nb_points();
            let raw = hnsw.raw_vectors_memory_bytes();
            // The numbering's slack is the graph's to return, since
            // `DenseIndex::shrink_to_fit` gives it back with the graph's, so
            // it is priced here as well as in the bookkeeping it sits in.
            let reserved =
                graph_reserved + hnsw.raw_vectors_reserved_bytes() + index.node_at_reserved_bytes();
            let holds_raw = hnsw.holds_raw();
            (
                nodes,
                graph_bytes as f64 / (1024.0 * 1024.0),
                quantized,
                holds_raw,
                raw,
                reserved,
                // The dense index's node for each position, priced from the
                // guard that is already open on the structure holding it.
                index.node_at_heap_bytes(),
                // The scalar row's width and the values the encode has
                // clipped, from the same guard, for the keys below.
                hnsw.int8_row_width(),
                index.saturated(),
            )
        };
        // The codes the map holds, counted and priced under one guard. A code
        // is a `Vec<u8>` of exactly `subvectors` bytes, so its capacity and its
        // length are the same number; it is read rather than restated so that
        // this key prices its structure the way every other memory key does.
        let (pq_code_count, pq_code_bytes) = {
            let pq_codes = self.dense().pq_codes.read().unwrap();
            bookkeeping += table_bytes(&*pq_codes) + key_text_bytes(&pq_codes);
            (
                pq_codes.len(),
                pq_codes.values().map(|code| code.capacity()).sum::<usize>(),
            )
        };

        // The metadata store holds one sixteen byte entry per position,
        // priced at the capacity it reserved, one block of forty bytes
        // a field behind each record that carries fields, the text of every
        // string value, and the field names once each, in a list and in the
        // table that finds a name's symbol. A record added without metadata
        // costs its entry alone. The part no record has been written into is
        // read with it.
        let metadata_reserved = {
            let vector_metadata = self.vector_metadata.read().unwrap();
            bookkeeping += metadata_bytes(&vector_metadata);
            vector_metadata.reserved_bytes()
        };

        // The declared columns. Four bytes a record per field where the field
        // has few distinct values, and the value itself a second time where
        // nearly every record holds a different one. The live set alone, which
        // no record writes, on an index created without `indexed_fields`. The
        // part no record has been written into is read with it.
        let columns_reserved = {
            let columns = self.columns.read().unwrap();
            bookkeeping += columns.heap_bytes();
            columns.reserved_bytes()
        };

        // The dense index's node for each position, captured with the graph
        // above.
        bookkeeping += dense_live_bytes;

        let training_id_count = {
            let training_ids = self.training_ids.read().unwrap();
            bookkeeping += training_ids.capacity() * std::mem::size_of::<String>()
                + training_ids.iter().map(|id| id.len()).sum::<usize>();
            training_ids.len()
        };

        bookkeeping += {
            let metadata = self.metadata.lock().unwrap();
            table_bytes(&*metadata)
                + key_text_bytes(&metadata)
                + metadata.values().map(|value| value.len()).sum::<usize>()
        };

        let vector_count = *self.vector_count.lock().unwrap();

        // Loaded once so the three keys derived from it agree with each other.
        let threshold_reached = self.training_threshold_reached.load(Ordering::Acquire);

        // `rerank_calibration` sits outside the declared order and is never
        // held together with another guard; see the order note on `Collection`.
        let calibration = self.dense().rerank_calibration();

        // The quantizer's own locks are leaves: nothing in `pq.rs` can reach an
        // index guard, so its accessors are safe wherever they are called. It is
        // asked after the training ids are counted; see `release_training_ids`.
        let pq_trained = self.dense().pq.as_ref().is_some_and(|pq| pq.is_trained());
        // The scalar codec's slot is read without a guard; see the field.
        let int8_codec = self.dense().int8_codec().cloned();
        let trained = pq_trained || int8_codec.is_some();

        // What `is_quantized` answers, from the captured flag.
        let quantization_active = trained && graph_quantized;

        let mut stats = BTreeMap::new();

        // Basic stats
        stats.insert("total_vectors".to_string(), vector_count.to_string());
        stats.insert("dimension".to_string(), self.dense().dim.to_string());
        stats.insert(
            "expected_size".to_string(),
            self.expected_size().to_string(),
        );
        stats.insert("space".to_string(), self.dense().metric.clone());
        stats.insert("index_type".to_string(), "HNSW".to_string());

        stats.insert("m".to_string(), self.dense().m().to_string());
        stats.insert(
            "ef_construction".to_string(),
            self.dense().ef_construction().to_string(),
        );
        stats.insert("thread_safety".to_string(), "RwLock+Mutex".to_string());

        stats.insert("graph_nodes".to_string(), graph_nodes.to_string());
        stats.insert(
            "stranded_graph_nodes".to_string(),
            graph_nodes.saturating_sub(vector_count).to_string(),
        );

        // The memory keys, reported on every index rather than only on a
        // quantized one. The raw vectors are held once, in the graph's
        // stores, and priced once, under the key that names them.
        //
        // # One convention, applied to every key
        //
        // **Every memory key prices the capacity its structure asked the
        // allocator for.** `raw_vectors_memory_mb` prices the store holding
        // the raw vectors, a growable block that carries the slack of its last
        // doubling and keeps a stranded node's slot until `compact` runs,
        // rather than `live * dim * 4`, the payload of the live records. The
        // sum of a capacity and a payload is neither.
        //
        // The payload is `raw_vectors_stored` times `dimension` times four,
        // and both of those keys are reported beside this one, so a caller
        // who wants the vectors rather than the block they sit in can have
        // them exactly.
        //
        // The request is the figure to report, rather than the resident set,
        // because it is the one this call can compute exactly and on every
        // platform. What separates the two is named under
        // `reserved_memory_mb`.
        let raw_vector_count = if keeps_raw { live } else { 0 };
        let raw_memory_mb = raw_bytes as f64 / (1024.0 * 1024.0);
        let mut total_memory_mb = graph_memory_mb + raw_memory_mb;
        stats.insert(
            "graph_memory_mb".to_string(),
            format!("{:.2}", graph_memory_mb),
        );
        stats.insert(
            "raw_vectors_memory_mb".to_string(),
            format!("{:.2}", raw_memory_mb),
        );

        // Storage breakdown
        stats.insert(
            "raw_vectors_stored".to_string(),
            raw_vector_count.to_string(),
        );
        // A scalar graph holds one row a live record in its own store and no
        // second copy, so the count is the live count once it is active.
        let code_count = if int8_row_width.is_some() {
            live
        } else {
            pq_code_count
        };
        stats.insert("quantized_codes_stored".to_string(), code_count.to_string());

        // Training info
        if let Some(config) = &self.dense().quantization_config {
            stats.insert(
                "quantization_type".to_string(),
                config.scheme.type_name().to_string(),
            );
            if let Some(scale) = config.scheme.int8_scale() {
                stats.insert("quantization_scale".to_string(), scale.name().to_string());
            }
            stats.insert(
                "quantization_training_size".to_string(),
                config.training_size.to_string(),
            );

            // Storage mode information
            stats.insert(
                "storage_mode".to_string(),
                config.storage_mode.to_string().to_string(),
            );

            // The raw vector figure is reported above, on every index rather
            // than only on this branch.
            // A product quantized graph's codes are held twice, once in the
            // map keyed by external id and once in the store the graph is
            // addressed against. This key prices the map, and
            // `graph_memory_mb` prices the store.
            //
            // It is the capacity the code vectors hold rather than
            // `pq_code_count * subvectors`, which is the same number on every
            // index this crate builds, since `PQ::quantize` returns a vector of
            // exactly `subvectors` bytes. Reading it keeps this key on the one
            // convention the rest of them are on rather than on arithmetic that
            // would stop agreeing the moment a code stopped being exactly sized.
            let quantized_memory_mb = pq_code_bytes as f64 / (1024.0 * 1024.0);
            total_memory_mb += quantized_memory_mb;

            stats.insert(
                "quantized_codes_memory_mb".to_string(),
                format!("{:.2}", quantized_memory_mb),
            );

            // `raw_vectors_retained` is the fact the figures above can be
            // checked against, being which records still have a raw vector.
            // Under QuantizedOnly that is every record while the index is
            // still collecting for training and none from the moment training
            // completes, since the rebuild releases the training records once
            // their codes are stored.
            match config.storage_mode {
                StorageMode::QuantizedOnly => {
                    stats.insert(
                        "storage_strategy".to_string(),
                        "memory_optimized".to_string(),
                    );
                    stats.insert(
                        "raw_vectors_retained".to_string(),
                        "none_once_trained".to_string(),
                    );
                }
                StorageMode::QuantizedWithRaw => {
                    stats.insert(
                        "storage_strategy".to_string(),
                        "quality_optimized".to_string(),
                    );
                    stats.insert(
                        "raw_vectors_retained".to_string(),
                        "all_records".to_string(),
                    );
                }
            }

            // What `get_training_progress` and `training_vectors_needed`
            // compute, from the captured count rather than from a second read
            // of the guard those helpers take themselves.
            //
            // Both halves of `training_progress`, the fraction and the
            // percentage, come from one number.
            //
            // The key describes progress towards the training threshold, and a
            // trained index has reached it, so the numerator on a trained index
            // is the threshold rather than a count of ids the index no longer
            // keeps. Collection stops at `training_size` and training fires on
            // the record that reaches it, so the threshold is also what was
            // collected.
            let collected = if trained {
                config.training_size
            } else {
                training_id_count
            };
            let progress = (collected as f32 / config.training_size as f32 * 100.0).min(100.0);
            stats.insert(
                "training_progress".to_string(),
                format!("{}/{} ({:.1}%)", collected, config.training_size, progress),
            );

            let vectors_needed = if threshold_reached {
                0
            } else {
                config.training_size.saturating_sub(training_id_count)
            };
            stats.insert(
                "training_vectors_needed".to_string(),
                vectors_needed.to_string(),
            );
            stats.insert(
                "training_threshold_reached".to_string(),
                threshold_reached.to_string(),
            );

            if let Some(pq) = &self.dense().pq {
                stats.insert("quantization_trained".to_string(), pq_trained.to_string());
                stats.insert(
                    "quantization_active".to_string(),
                    quantization_active.to_string(),
                );

                // The two fixed costs, reported here so that the whole memory
                // question can be answered from one call. Both are independent
                // of the record count, and at small record counts the table
                // can be the largest single thing a quantized index holds.
                let (centroid_mb, _) = pq.get_memory_stats();
                let sdc_mb = pq.sdc_memory_bytes() as f64 / (1024.0 * 1024.0);
                let norm_mb = pq.centroid_norm_memory_bytes() as f64 / (1024.0 * 1024.0);
                total_memory_mb += centroid_mb + sdc_mb + norm_mb;
                stats.insert(
                    "codebook_memory_mb".to_string(),
                    format!("{:.2}", centroid_mb),
                );
                stats.insert("sdc_table_memory_mb".to_string(), format!("{:.2}", sdc_mb));
                // The third derived table, which the cosine scorer reads and
                // which `total_memory_mb` therefore has to carry. It is one
                // entry per centroid per subvector against the symmetric
                // table's strict upper triangle, so at eight bits it is smaller
                // than that table by two orders of magnitude and is still real
                // memory.
                stats.insert(
                    "centroid_norm_memory_mb".to_string(),
                    format!("{:.2}", norm_mb),
                );

                // A code against the vector it stands for, and nothing wider.
                //
                // `dim * 4` bytes of float32 replaced by one byte per
                // subvector, which is a property of the configuration and is
                // the same number before a record is added and after a million
                // are. **It is not the ratio by which the index shrinks.** An
                // index is a graph, a set of hash tables and the trained tables
                // beside the vectors, none of which a code touches, and under
                // `quantized_with_raw` the vectors are still there as well.
                //
                // It is not a whole index ratio, because a whole index ratio
                // is a projection and not a measurement: it needs what the
                // same records would have cost unquantized, which this index
                // does not hold and cannot measure. What it can measure is
                // what it holds now, and that is `total_memory_mb` with its
                // components beside it.
                if pq_trained {
                    let compression_ratio = (pq.dim() as f64 * 4.0) / pq.subvectors() as f64;
                    stats.insert(
                        "quantization_compression_ratio".to_string(),
                        format!("{:.1}x", compression_ratio),
                    );
                }

                // What the default rerank fetch is derived from, and what it
                // resolves to at the record count the index holds now, so a
                // caller can see the number their searches are paying for
                // rather than deriving it. See `RerankCalibration`. The
                // calibration and the live count were captured at the top.
                match calibration {
                    Some(calibration) => {
                        stats.insert("rerank_calibrated".to_string(), "true".to_string());
                        stats.insert(
                            "rerank_calibration_fetch".to_string(),
                            calibration.fetch.to_string(),
                        );
                        stats.insert(
                            "rerank_calibration_records".to_string(),
                            calibration.sample_records.to_string(),
                        );
                        stats.insert(
                            "rerank_calibration_queries".to_string(),
                            calibration.queries.to_string(),
                        );
                        stats.insert(
                            "rerank_calibration_target_recall".to_string(),
                            format!("{:.3}", calibration.target),
                        );
                        stats.insert(
                            "rerank_calibration_fit_fetches".to_string(),
                            calibration
                                .fit_fetches
                                .iter()
                                .map(|f| f.to_string())
                                .collect::<Vec<_>>()
                                .join(","),
                        );
                        stats.insert(
                            "rerank_calibration_exponent".to_string(),
                            format!("{:.3}", calibration.exponent),
                        );
                        stats.insert(
                            "rerank_calibration_page_fetches".to_string(),
                            calibration
                                .page_fetches
                                .iter()
                                .map(|f| f.to_string())
                                .collect::<Vec<_>>()
                                .join(","),
                        );
                        stats.insert(
                            "rerank_calibration_pages".to_string(),
                            RERANK_CALIBRATION_PAGES
                                .iter()
                                .map(|p| p.to_string())
                                .collect::<Vec<_>>()
                                .join(","),
                        );
                        stats.insert(
                            "rerank_calibration_page_exponent".to_string(),
                            format!("{:.3}", calibration.page_exponent),
                        );
                        stats.insert(
                            "rerank_calibration_ms".to_string(),
                            calibration.millis.to_string(),
                        );
                    }
                    None => {
                        stats.insert("rerank_calibrated".to_string(), "false".to_string());
                    }
                }

                // The figure a search at the default page will actually fetch,
                // read from the same rule the search reads rather than restated
                // here. See `default_rerank_fetch`.
                //
                // Only a trained `quantized_with_raw` index reranks, so only it
                // over-fetches. `rerank_plan` resolves every other index to no
                // plan and `SearchParams::fetch_k` then asks for the page
                // itself, so those report the page.
                //
                // Four keys rather than one, because the rule has two steps
                // and a caller reading a fetch shorter than the calibration
                // measured is owed the reason. `..._requested_fetch` is what
                // the calibration asks for at this record count,
                // `..._fetch_ceiling` is the bound its depth term is held
                // under, `..._default_fetch` is what a search performs, and
                // `..._fetch_capped` is whether that fetch is below the
                // request.
                let requested_fetch = match config.storage_mode {
                    StorageMode::QuantizedWithRaw if quantization_active => {
                        requested_rerank_fetch(calibration, live, RERANK_CALIBRATION_TOP_K)
                    }
                    _ => RERANK_CALIBRATION_TOP_K,
                };
                let default_fetch = match config.storage_mode {
                    StorageMode::QuantizedWithRaw if quantization_active => {
                        default_rerank_fetch(calibration, live, RERANK_CALIBRATION_TOP_K)
                    }
                    _ => RERANK_CALIBRATION_TOP_K,
                };
                stats.insert(
                    "rerank_requested_fetch".to_string(),
                    requested_fetch.to_string(),
                );
                stats.insert(
                    "rerank_fetch_ceiling".to_string(),
                    rerank_fetch_ceiling(live).to_string(),
                );
                stats.insert(
                    "rerank_default_fetch".to_string(),
                    default_fetch.to_string(),
                );
                stats.insert(
                    "rerank_fetch_capped".to_string(),
                    (default_fetch < requested_fetch).to_string(),
                );
            }

            if config.is_int8() {
                stats.insert("quantization_trained".to_string(), trained.to_string());
                stats.insert(
                    "quantization_active".to_string(),
                    quantization_active.to_string(),
                );

                // The one fixed cost of a scalar index, being the scale
                // array, `dim` floats once per index. Priced at its
                // capacity, as every memory key is, and inside the total.
                let scale_bytes = int8_codec.as_ref().map_or(0, |codec| codec.memory_bytes());
                let scale_mb = scale_bytes as f64 / (1024.0 * 1024.0);
                total_memory_mb += scale_mb;
                stats.insert("scale_memory_mb".to_string(), format!("{:.2}", scale_mb));

                // The row against the vector it stands for, being one byte a
                // value plus the norm tail on a cosine graph. The same
                // caveat as the product quantized figure: it is the code
                // against the vector, not the index against an unquantized
                // one, which `total_memory_mb` measures.
                if let Some(width) = int8_row_width {
                    let compression_ratio = (self.dense().dim as f64 * 4.0) / width as f64;
                    stats.insert(
                        "quantization_compression_ratio".to_string(),
                        format!("{:.1}x", compression_ratio),
                    );
                }

                // Values the encode clipped at the edge of the code range
                // since the scales were fitted, summed over every record
                // encoded. A value beyond the range its dimension's sample
                // reached saturates rather than being refused, and this is
                // where a caller sees how often that happened.
                stats.insert(
                    "quantization_saturated_values".to_string(),
                    int8_saturated.to_string(),
                );
            }
        } else {
            stats.insert("quantization_type".to_string(), "none".to_string());
            stats.insert("storage_mode".to_string(), "raw_only".to_string());
        }

        // What `get_storage_mode` answers, from the captured flags rather than
        // through it, because it reaches the graph lock via `is_quantized`.
        let storage_mode_description = if self.dense().quantization_config.is_none() {
            "raw_only"
        } else if !trained {
            if threshold_reached {
                "raw_ready_for_training"
            } else {
                "raw_collecting_for_training"
            }
        } else if quantization_active {
            "quantized_active"
        } else {
            "raw_trained_not_rebuilt"
        };
        stats.insert(
            "storage_mode_description".to_string(),
            storage_mode_description.to_string(),
        );

        // What the index spends on finding a record rather than on holding one.
        //
        // The id store, plus the code map on a quantized index, the metadata
        // store, the declared columns, the training buffer, the index level
        // metadata and the dense index's node for each position. The id store
        // holds the text of every id once in one arena, an eight byte entry
        // per position, a forward table of four byte buckets with a tag byte
        // each, and the live set as bits. The table is a power of two of
        // buckets sized as the standard map sizes its own, so a table grown by
        // its records is between eight sevenths and sixteen sevenths of them,
        // one reserved for `expected_size` or left by removals can be larger,
        // and it steps rather than growing smoothly. `pq_codes` holds the id
        // again as a key, in a
        // 48 byte bucket, and the `Vec` in it contributes only its 24 byte
        // header here, since the bytes it points at are already priced above.
        // The metadata store is indexed by position and holds no copy of the
        // id: sixteen bytes an entry, and a forty byte field block behind a
        // record that carries fields.
        //
        // It is proportional to the record count and independent of the
        // dimension. A product quantized index adds the code map and its copy
        // of the id, and a record carrying fields adds one block of forty
        // bytes a field and the text of its string values.
        //
        // It steps with the table's powers of two rather than holding still.
        // At 100,000 records a table grown by its records sits at 76 percent
        // of its buckets, which is near the cheapest point of the cycle; at
        // 115,000 records it has just doubled and sits at 44 percent. A
        // figure quoted at one record count is a point on that sawtooth and
        // not a rate.
        //
        // This is a request count and not a commitment. The allocator's own
        // headers, its rounding and its fragmentation sit outside it, the same
        // way they sit outside `graph_memory_mb`; see
        // `VectorGraph::links_memory_bytes`. The parts of it that can be
        // reserved and unwritten are the dense index's node for each
        // position, the id store's, the metadata store's and the columns'
        // vectors past their lengths and the live sets' words past the last
        // position written, whose slack `shrink_to_fit()` returns with the
        // graph's, so that slack appears under `reserved_memory_mb`. The
        // training list, the code map's table and the index level metadata
        // are priced as they stand and appear there in no part.
        let bookkeeping_mb = bookkeeping as f64 / (1024.0 * 1024.0);
        total_memory_mb += bookkeeping_mb;
        stats.insert(
            "index_bookkeeping_memory_mb".to_string(),
            format!("{:.2}", bookkeeping_mb),
        );

        // The sparse space, where one is declared, under keys a dense-only
        // index never carries, so nothing such an index reports moves. The
        // space's guard and the dictionary's are each taken alone, as every
        // guard in this call is.
        if let Some((name, space)) = self.sparse_named() {
            let (records, postings, dead_postings, sparse_bytes) = {
                let index = space.index.read().unwrap();
                (
                    index.len(),
                    index.postings_total(),
                    index.dead_postings(),
                    index.heap_bytes().total(),
                )
            };
            stats.insert("sparse_space".to_string(), name.as_str().to_string());
            stats.insert(
                "sparse_weighting".to_string(),
                space.config().weighting.name().to_string(),
            );
            stats.insert("sparse_records".to_string(), records.to_string());
            stats.insert("sparse_postings".to_string(), postings.to_string());
            stats.insert(
                "sparse_dead_postings".to_string(),
                dead_postings.to_string(),
            );
            let sparse_mb = sparse_bytes as f64 / (1024.0 * 1024.0);
            total_memory_mb += sparse_mb;
            stats.insert("sparse_memory_mb".to_string(), format!("{:.2}", sparse_mb));
            if let Some(text) = &space.text {
                stats.insert(
                    "sparse_tokenizer".to_string(),
                    text.tokenizer.config().name().to_string(),
                );
                let (terms, dictionary_bytes) = {
                    let dictionary = text.dictionary.read().unwrap();
                    (dictionary.len(), dictionary.heap_bytes())
                };
                stats.insert("term_count".to_string(), terms.to_string());
                let dictionary_mb = dictionary_bytes as f64 / (1024.0 * 1024.0);
                total_memory_mb += dictionary_mb;
                stats.insert(
                    "dictionary_memory_mb".to_string(),
                    format!("{:.2}", dictionary_mb),
                );
            }
        }

        // The journal, where one is attached, under keys a collection with
        // no journal never carries, so nothing such a collection reports
        // moves. The sink's guard is taken alone, as every guard here is.
        if let Some(journal) = self.journal_status() {
            stats.insert(
                "journal_durability".to_string(),
                journal.durability.name().to_string(),
            );
            if let Some(interval) = journal.durability.interval() {
                stats.insert(
                    "journal_interval_ms".to_string(),
                    interval.as_millis().to_string(),
                );
            }
            stats.insert(
                "journal_sequence".to_string(),
                journal.checkpoint_sequence.to_string(),
            );
            stats.insert(
                "journal_records".to_string(),
                journal.records_since_checkpoint().to_string(),
            );
            if let Some(bytes) = journal.bytes {
                stats.insert("journal_bytes".to_string(), bytes.to_string());
            }
            stats.insert("journal_segments".to_string(), journal.segments.to_string());
        }

        // Of the sum below, the bytes no record has been written into.
        //
        // The graph's buffers and the vector stores are growable
        // blocks. They start at the creation-time reservation, which is
        // `expected_size` records or as many as `RESERVE_BYTES` holds,
        // whichever is smaller, and a build past that grows them geometrically,
        // so the last growth of each leaves capacity nothing has reached. That
        // capacity is charged against the pagefile and is not in the working
        // set, which is the whole of why the request and the resident set
        // differ in this direction.
        //
        // **It is a component of `total_memory_mb` rather than a term beside
        // it.** The sum is unchanged by its presence; this says how much of the
        // sum is untouched. So `total_memory_mb` is what the index asked for,
        // `total_memory_mb - reserved_memory_mb` is what it has written, and the
        // resident set sits above the second by whatever the allocator adds per
        // block, which no arithmetic here can see.
        //
        // It is exactly the figure `shrink_to_fit()` returns, in bytes, since
        // both are the same buffers, the same vector stores, the
        // dense index's node for each position, the id store, the metadata
        // store and the columns, priced at the gap between their capacity and
        // their length, and the live sets' words past the last position
        // written. A caller who reads a
        // large figure here and is finished inserting can call that and get it
        // back. The id store's table and the hash tables contribute nothing:
        // the id store keeps its table at the size it was reserved or grew to,
        // and `shrink_to_fit()` shrinks no hash table. The sparse space's
        // slack sits outside both.
        let reserved_bytes = reserved_bytes + ids_reserved + metadata_reserved + columns_reserved;
        let reserved_memory_mb = reserved_bytes as f64 / (1024.0 * 1024.0);
        stats.insert(
            "reserved_memory_mb".to_string(),
            format!("{:.2}", reserved_memory_mb),
        );

        // The sum of every memory key above except `reserved_memory_mb`, the
        // sparse space's included where one is declared. It is what the
        // index holds in the structures this call can price, being the graph,
        // the raw vector store, the codes, the codebook, the centroid distance
        // table, the centroid norm table, the scale array, the bookkeeping and
        // the sparse space's index and dictionary.
        //
        // **It is what the index asked the allocator for, on one convention
        // applied to every key.** It is not the resident set, and it is above
        // it or below it depending on which of two terms is the larger. Above,
        // by `reserved_memory_mb`, which is committed and never touched. Below,
        // by what the allocator adds to every block it hands out, which no
        // figure computed here can see.
        stats.insert(
            "total_memory_mb".to_string(),
            format!("{:.2}", total_memory_mb),
        );

        stats
    }

    /// The one line description `info` returns.
    ///
    /// `vectors=` is the live record count in every storage mode.
    pub fn info(&self) -> String {
        let record_count = self.ids.read().unwrap().len();
        let durability = self.journal_status().map(|journal| journal.durability);
        self.info_line(
            record_count,
            durability,
            self.dense().can_use_quantization(),
            self.is_quantized(),
        )
    }

    /// [`Collection::info`] without waiting; see [`Collection::try_len`].
    pub fn try_info(&self) -> Option<String> {
        let record_count = self.ids.try_read()?.len();
        // The durability `journal_status` reports, which it reports where the
        // sink has a journal's path and a durability both.
        let durability = {
            let slot = self.sink.try_lock()?;
            slot.attached.as_ref().and_then(|sink| {
                sink.journal_path()?;
                sink.durability()
            })
        };
        Some(self.info_line(
            record_count,
            durability,
            self.dense().try_can_use_quantization()?,
            self.dense().try_is_quantized()?,
        ))
    }

    /// The line `info` returns, from the live record count, the journal's
    /// durability where the collection has a journal, whether the quantizer
    /// is fitted and whether the graph scores against codes.
    fn info_line(
        &self,
        record_count: usize,
        durability: Option<Durability>,
        fitted: bool,
        active: bool,
    ) -> String {
        // The name Python sees. The class is `HNSWIndex` there whatever the
        // engine type is called, and the README and the examples print this
        // line.
        let base_info = format!(
            "HNSWIndex(dim={}, space={}, m={}, ef_construction={}, expected_size={}, vectors={}",
            self.dense().dim,
            self.dense().metric,
            self.dense().m(),
            self.dense().ef_construction(),
            self.expected_size(),
            record_count
        );
        // The journal's policy, on a journaled collection alone, so the line
        // an unjournaled index prints names no journal.
        let base_info = match durability {
            Some(durability) => format!("{}, journal={}", base_info, durability.name()),
            None => base_info,
        };

        if let Some(config) = &self.dense().quantization_config {
            let trained_status = if fitted { "trained" } else { "untrained" };

            let active_status = if active { "active" } else { "inactive" };

            match &config.scheme {
                QuantizationScheme::Pq { subvectors, bits } => {
                    let compression_info = self
                        .dense()
                        .pq
                        .as_ref()
                        .map(|pq| {
                            format!("{:.1}x", (pq.dim() as f64 * 4.0) / pq.subvectors() as f64)
                        })
                        .unwrap_or_else(|| "unknown".to_string());

                    format!(
                        "{}, quantization=pq(subvectors={}, bits={}, {}, {}, compression={}))",
                        base_info,
                        subvectors,
                        bits,
                        trained_status,
                        active_status,
                        compression_info
                    )
                }
                QuantizationScheme::Int8 { scale } => {
                    let compression_info = format!(
                        "{:.1}x",
                        (self.dense().dim as f64 * 4.0) / self.int8_row_bytes() as f64
                    );
                    format!(
                        "{}, quantization=int8(scale={}, {}, {}, compression={}))",
                        base_info,
                        scale.name(),
                        trained_status,
                        active_status,
                        compression_info
                    )
                }
            }
        } else {
            format!("{}, quantization=none)", base_info)
        }
    }

    /// The figures `get_quantization_info` reports, or `None` on an index
    /// declared without quantization.
    ///
    /// Owned values rather than a mapping, so the binding sets the order of
    /// the keys in the dict Python receives.
    pub fn quantization_report(&self) -> Option<QuantizationReport> {
        let quantizer = self.dense().pq.as_ref().map(|pq| {
            (
                pq.is_trained(),
                pq.codebook_memory_bytes(),
                (pq.sdc_memory_bytes(), pq.centroid_norm_memory_bytes()),
            )
        });
        self.quantization_report_from(quantizer)
    }

    /// [`Collection::quantization_report`] without waiting; see
    /// [`Collection::try_len`].
    pub fn try_quantization_report(&self) -> Option<Option<QuantizationReport>> {
        let quantizer = match self.dense().pq.as_ref() {
            Some(pq) => Some((
                pq.try_is_trained()?,
                pq.try_codebook_memory_bytes()?,
                pq.try_table_bytes()?,
            )),
            None => None,
        };
        Some(self.quantization_report_from(quantizer))
    }

    /// The report, from what the product quantizer's locks hold where the
    /// space has one: whether it is fitted, and the bytes of its codebook,
    /// of its symmetric distance table and of its centroid norm table.
    fn quantization_report_from(
        &self,
        quantizer: Option<(bool, usize, (usize, usize))>,
    ) -> Option<QuantizationReport> {
        let config = self.dense().quantization_config.as_ref()?;
        if config.is_int8() {
            // The scales are the whole of what a scalar quantizer holds, and
            // the row is one byte a value plus the norm tail on cosine.
            let codec = self.dense().int8_codec();
            let memory_mb =
                codec.map_or(0.0, |codec| codec.memory_bytes() as f64 / (1024.0 * 1024.0));
            return Some(QuantizationReport {
                scheme: config.scheme.clone(),
                training_size: config.training_size,
                max_training_vectors: config.max_training_vectors,
                quantizer: Some(QuantizerReport {
                    is_trained: codec.is_some(),
                    memory_mb,
                    total_centroids: None,
                    sdc_memory_mb: None,
                    centroid_norm_memory_mb: None,
                    compression_ratio: (self.dense().dim * 4) as f64 / self.int8_row_bytes() as f64,
                }),
            });
        }
        let quantizer = self.dense().pq.as_ref().zip(quantizer).map(
            |(pq, (is_trained, codebook_bytes, (sdc_bytes, norm_bytes)))| {
                let memory_mb = codebook_bytes as f64 / (1024.0 * 1024.0);
                let total_centroids = pq.subvectors() * pq.num_centroids();

                let original_bytes = pq.dim() * 4; // f32
                let compressed_bytes = pq.subvectors(); // u8 per subvector
                QuantizerReport {
                    is_trained,
                    memory_mb,
                    total_centroids: Some(total_centroids),
                    // The symmetric distance table graph construction reads.
                    // Reported separately because it is derived from the
                    // codebook rather than part of it, and because it scales
                    // with subvectors and bits alone while memory_mb scales
                    // with the dimension too.
                    sdc_memory_mb: Some(sdc_bytes as f64 / (1024.0 * 1024.0)),
                    // The centroid norm table the cosine scorer reads, on the
                    // same footing and for the same reason.
                    centroid_norm_memory_mb: Some(norm_bytes as f64 / (1024.0 * 1024.0)),
                    compression_ratio: original_bytes as f64 / compressed_bytes as f64,
                }
            },
        );
        Some(QuantizationReport {
            scheme: config.scheme.clone(),
            training_size: config.training_size,
            max_training_vectors: config.max_training_vectors,
            quantizer,
        })
    }

    /// The characteristics `get_performance_info` returns.
    ///
    /// The two search values describe the index behind its reader-writer
    /// lock. The keys do not change, because an integration package forwards
    /// the map verbatim.
    pub fn performance_info(&self) -> BTreeMap<String, String> {
        let mut info = BTreeMap::new();
        info.insert(
            "search_speedup_expected".to_string(),
            "linear_in_readers_while_the_index_fits_in_cache".to_string(),
        );
        info.insert(
            "search_bottleneck".to_string(),
            "memory_bandwidth_at_wide_dimensions".to_string(),
        );
        info.insert(
            "benefits".to_string(),
            "gil_release_concurrent_metadata_processing_batched_search".to_string(),
        );
        info.insert("insertion_path".to_string(), "sequential".to_string());

        // Add quantization performance info
        //
        // No memory saving is reported here. The share of a vector a code
        // replaces is not the memory an index saves, and under
        // QuantizedWithRaw the index saves nothing on the vectors because it
        // keeps every one of them. Memory belongs to `get_stats`, which
        // measures rather than projects.
        if let Some(config) = &self.dense().quantization_config {
            let original_bytes = self.dense().dim * 4; // f32
            let compressed_bytes = match &config.scheme {
                // u8 per subvector
                QuantizationScheme::Pq { subvectors, .. } => *subvectors,
                // i8 a value, plus the norm tail on cosine
                QuantizationScheme::Int8 { .. } => self.int8_row_bytes(),
            };
            let compression_ratio = original_bytes as f64 / compressed_bytes as f64;

            info.insert(
                "quantization_compression".to_string(),
                format!("{:.1}x", compression_ratio),
            );
            // Product quantization scores against codes that approximate each
            // vector, so its recall is below that of the same data unquantized.
            // Only QuantizedWithRaw can rerank, so the two modes get
            // different answers. How much of the loss rerank recovers depends
            // on the fetch depth, which is why the default fetch is derived
            // from the live record count rather than fixed; see
            // `DEFAULT_RERANK_CORPUS_DIVISOR`.
            // A scalar graph keeps no raw vector, so no rerank recovers what
            // it loses.
            info.insert(
                "quantization_accuracy_impact".to_string(),
                match (&config.scheme, &config.storage_mode) {
                    (QuantizationScheme::Int8 { .. }, _) => "small_recall_loss_no_rerank",
                    (_, StorageMode::QuantizedOnly) => "large_recall_loss_no_rerank_available",
                    (_, StorageMode::QuantizedWithRaw) => "large_recall_loss_unless_reranked",
                }
                .to_string(),
            );
        }

        info
    }

    /// Bytes one scalar row holds, being one a value plus the four bytes of
    /// the inverse norm on a cosine graph. Arithmetic from the declaration
    /// rather than a read of the graph, so a report can state it without the
    /// index guard.
    pub(crate) fn int8_row_bytes(&self) -> usize {
        let tail = if self.dense().metric == "cosine" {
            4
        } else {
            0
        };
        self.dense().dim + tail
    }

    /// The measurement `benchmark_concurrent_reads` returns.
    pub fn benchmark_reads(
        &self,
        query_count: usize,
        max_threads: Option<usize>,
    ) -> Result<BTreeMap<String, f64>, Error> {
        use rand::random; // Import for random number generation

        let start_time = Instant::now();

        debug!(target: LOG_TARGET, operation = "benchmark_start",
            query_count = query_count,
            max_threads = max_threads,
            "Starting concurrent read benchmark"
        );

        // Processed for the space, exactly as a real query is. On a cosine
        // index that is the normalisation `CosineDist` assumes, and without it
        // this would time the traversal a query of norm sqrt(dim / 3) takes,
        // which is not the traversal a caller's query takes. `raw_search_no_gil`
        // is the one search path that does not process its own input, because
        // every other one is fed from `validate_query` or
        // `process_vector_for_space`.
        let queries: Vec<Vec<f32>> = (0..query_count)
            .map(|_| {
                self.process_vector_for_space(
                    (0..self.dense().dim).map(|_| random::<f32>()).collect(),
                )
            })
            .collect();

        let mut results = BTreeMap::new();

        // Sequential benchmark
        let start = Instant::now();
        for query in &queries {
            let _ = self.raw_search_no_gil(query);
        }
        let sequential_time = start.elapsed().as_secs_f64();
        results.insert("sequential_time".to_string(), sequential_time);
        results.insert(
            "sequential_qps".to_string(),
            queries.len() as f64 / sequential_time,
        );

        // Parallel benchmark, on a pool of exactly the threads reported.
        //
        // A pool of `num_threads` is built for the run and dropped with it,
        // so the speedup is timed over the threads `threads_used` reports.
        // Zero is held to one, since rayon reads zero as its own default.
        let available_threads = thread_count();
        let num_threads = max_threads
            .unwrap_or(available_threads)
            .clamp(1, available_threads);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .map_err(|error| {
                Error::Engine(format!(
                    "Failed to start a pool of {} threads for the benchmark: {}",
                    num_threads, error
                ))
            })?;

        let start = Instant::now();
        let _: Vec<_> = pool.install(|| {
            queries
                .par_iter()
                .map(|query| self.raw_search_no_gil(query))
                .collect()
        });

        let parallel_time = start.elapsed().as_secs_f64();
        results.insert("parallel_time".to_string(), parallel_time);
        results.insert(
            "parallel_qps".to_string(),
            queries.len() as f64 / parallel_time,
        );
        results.insert("speedup".to_string(), sequential_time / parallel_time);
        results.insert("threads_used".to_string(), num_threads as f64);

        let total_duration_ms = start_time.elapsed().as_millis();
        info!(target: LOG_TARGET, operation = "benchmark_complete",
            sequential_qps = queries.len() as f64 / sequential_time,
            parallel_qps = queries.len() as f64 / parallel_time,
            speedup = sequential_time / parallel_time,
            duration_ms = total_duration_ms,
            "Benchmark completed"
        );

        Ok(results)
    }
}

/// What `get_quantization_info` reports about a quantized index.
///
/// The declaration, and the quantizer's own figures where an instance exists,
/// which on every index built by this crate it does.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizationReport {
    /// The scheme, with the values it alone takes.
    pub scheme: QuantizationScheme,
    pub training_size: usize,
    pub max_training_vectors: Option<usize>,
    pub quantizer: Option<QuantizerReport>,
}

/// The quantizer's own figures: whether it is fitted, what the codebook and
/// its two derived tables occupy, and the code size against the vector size.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizerReport {
    pub is_trained: bool,
    /// The codebook on a product quantized space, the scales on a scalar one.
    pub memory_mb: f64,
    /// The centroid count and the codebook's two derived tables, on a product
    /// quantized space alone.
    pub total_centroids: Option<usize>,
    pub sdc_memory_mb: Option<f64>,
    pub centroid_norm_memory_mb: Option<f64>,
    pub compression_ratio: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collection::{Declaration, ParsedRecord};

    /// The code map is priced at the table it holds after removals as before
    /// them, whatever its seed. 1,792 codes fill a table of 2,048 buckets,
    /// and removing all but twelve leaves that table. A price taken from the
    /// capacity the map reports after the removals counts only the slots they
    /// freed for reuse, and is a smaller table.
    #[test]
    fn a_removal_leaves_the_codes_table_priced_at_the_buckets_it_holds() {
        let vectors = zeusdb_vector_core::test_support::clustered(1_792, 16, 0x7acb_bc7b);
        // 2,048 buckets of an id and its code, a control byte a bucket, and
        // the sixteen control bytes past the last bucket.
        let table = 2_048 * (std::mem::size_of::<(String, Vec<u8>)>() + 1) + 16;
        let removed: Vec<String> = (0..1_780).map(|i| format!("r{i}")).collect();
        for round in 0..2 {
            let declaration = Declaration::validate(16, "l2", 8, 40, 1_792, vec![]).unwrap();
            let quantization = declaration
                .quantization(4, 4, 1_000, None, StorageMode::QuantizedOnly)
                .unwrap();
            let collection = Collection::build(declaration, Some(quantization));
            let records: Vec<ParsedRecord> = vectors
                .iter()
                .enumerate()
                .map(|(i, vector)| ParsedRecord {
                    id: format!("r{i}"),
                    vector: vector.clone(),
                    sparse: None,
                    metadata: HashMap::new(),
                })
                .collect();
            let added = collection.add_records(records, vec![], false);
            assert_eq!(added.total_errors, 0, "round {round}: {:?}", added.errors);
            assert!(collection.is_quantized(), "round {round}");
            let before = {
                let codes = collection.dense().pq_codes.read().unwrap();
                assert_eq!(codes.len(), 1_792, "round {round}");
                table_bytes(&*codes)
            };
            assert_eq!(before, table, "round {round}");
            assert!(
                collection.remove_points(&removed).unwrap().is_empty(),
                "round {round}"
            );
            let codes = collection.dense().pq_codes.read().unwrap();
            assert_eq!(codes.len(), 12, "round {round}");
            let after = table_bytes(&*codes);
            assert_eq!(
                after, table,
                "round {round}: the code map was priced at {before} bytes before the removals \
                 and {after} after"
            );
        }
    }
}
