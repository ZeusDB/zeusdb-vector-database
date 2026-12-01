//! ZeusDB's own distance kernels for `f32` vectors.
//!
//! These replaced the implementations the vendored graph crate supplied.
//! The crate ZeusDB was using computes cosine in `f64` with three accumulators
//! and no vectorisation at any feature setting, which is roughly three times the
//! arithmetic the data needs once it is normalised.
//!
//! # What each metric returns
//!
//! The graph orders by the returned value and `search` reports it to the caller
//! as a score, so the quantity matters as much as the speed. Each function here
//! returns the same quantity the implementation it replaced returned.
//!
//! | Metric | Returns | Range on normalised input |
//! | --- | --- | --- |
//! | [`CosineDist`] | `1 - dot`, clamped at zero from below | `[0, 2]` |
//! | [`L2Dist`] | The Euclidean distance, with the square root taken | `[0, 2]` |
//! | [`L1Dist`] | The sum of absolute differences | `[0, 2 * sqrt(d)]` |
//! | [`DotDist`] | `1 - dot`, unclamped | `[0, 2]` |
//!
//! Two deliberate departures from those are recorded at [`CosineDist`] and
//! at [`DotDist`]. Everything else agrees to within the tolerance the tests
//! assert.
//!
//! # How they are compiled
//!
//! Every kernel is one loop over eight independent accumulators, held in a
//! single [`f32x8`]. Rust does not reassociate floating point additions, so a
//! plain `sum += a * b` loop compiles to a scalar chain no matter how it is
//! written. Fixing the accumulator count in the source is what makes the
//! reduction associative enough to widen, while keeping the result determined
//! by the source rather than by the compiler.
//!
//! The accumulator was an ordinary `[f32; 8]` before this, on the reasoning
//! that the auto-vectoriser would widen a loop shaped that way. It did widen it,
//! and it stopped at half the register. The emitted inner loop loaded with
//! `movsd`, being two `f32`, and issued four `mulps` and four `addps` per eight
//! element block on 128-bit registers whose upper halves were zeroes. Four
//! source shapes were compiled looking for one LLVM would take further, being
//! the `[f32; 8]` array, two `[f32; 4]` halves, a whole-block copy into local
//! arrays, and two separate four element sub-block loads. All four produced
//! byte-identical assembly. Rebuilding the same shape at `+avx2` also produced
//! two lanes, which is why the `#[target_feature(enable = "avx")]` attempt
//! recorded below measured at parity. The width was not reachable from the
//! source.
//!
//! Naming the vector type reaches it. The same loop over `f32x8` compiles to
//! `movups` at sixteen bytes with two `mulps` and two `addps` per block, which
//! is the whole 128-bit register, and it halves the instruction count of the
//! inner loop.
//!
//! **The values do not move.** Lane `i` accumulates `a[8k + i]` against
//! `b[8k + i]` over ascending `k`, which is exactly what `acc[i]` accumulated
//! before, and [`reduce`] is unchanged and still fed those same eight lanes
//! through `to_array`. The tail is untouched and still scalar. Packed SSE
//! arithmetic rounds identically to its scalar counterpart, and nothing is
//! contracted into a fused multiply-add, which the assembly confirms by still
//! issuing separate `mulps` and `addps` at `+avx2` where an FMA is available.
//! So the results are bit-identical rather than merely close, and
//! `kernels_match_the_previous_shape_bit_for_bit` asserts that against a copy of
//! the previous shape kept in the tests.
//!
//! # The second path, chosen at run time
//!
//! `wide` picks its representation when this crate is compiled, and the wheel
//! is compiled for baseline `x86-64`, so `f32x8` is a pair of SSE registers on
//! every machine the wheel runs on however wide that machine's registers are.
//! A `target-cpu` build would reach the wider register and would also raise an
//! illegal instruction on a processor without it, so the wheel cannot take one.
//!
//! What it can take is a second compilation of the same loop behind a run time
//! check. [`dot_avx`], [`l1_avx`] and [`l2_squared_avx`] are the block loop
//! written in 256-bit intrinsics under `#[target_feature(enable = "avx")]`, and
//! the three public kernels call them where the processor has the feature and
//! the baseline where it does not. A machine without AVX takes exactly the code
//! it took before this existed.
//!
//! An earlier attempt wrapped the kernels in the same attribute and measured at
//! parity, at 1.04, 0.97 and 1.07 times the baseline at dimensions 128, 768 and
//! 1536. It compiled a second copy and never chose between them, and the copy
//! was the same `f32x8` source, so both copies were the same two SSE registers.
//! The intrinsics are what make the second copy different.
//!
//! **Both paths return the identical `f32`.** Lane `i` of the 256-bit
//! accumulator holds `a[8k + i]` against `b[8k + i]` over ascending `k`, which
//! is what lane `i` of the `f32x8` holds, the lanes leave the register in index
//! order through a store into the same `[f32; LANES]`, [`reduce`] is the same
//! function, and the tail is the same scalar loop. Every operation is an
//! element-wise IEEE-754 single-precision multiply, subtract, add or sign-bit
//! clear, and those round the same at any register width. Only `avx` is
//! enabled, never `fma`, so the multiply and the add cannot be contracted into
//! one rounding even in principle. `the_two_paths_are_bit_identical` asserts it
//! over the same grid the previous kernel change used, and three further tests
//! carry the ordering, the graph and the search page.
//!
//! A saved index therefore scores identically on every machine, which is the
//! property the single compilation used to hold by construction and this one
//! holds by measurement.

// The graph crate's trait, taken from the seam that owns that crate rather than
// from the crate itself. ZeusDB implements it, so the name has to be visible
// here; see the note at the top of `graph.rs`.
use crate::graph::{Distance, Path};
use crate::int8::{decode, Int8Codec};
use crate::pq::PQ;
use std::cell::RefCell;
use std::sync::Arc;

// The eight lane `f32` vector the kernels accumulate into. It is a compile time
// selection over the target's registers rather than a run time one, so it adds
// no branch and no second code path. On the baseline `x86-64` the wheel builds
// for it is a pair of SSE registers.
use wide::f32x8;

// The 256-bit intrinsics the second path is written in. They are names only
// until a function carrying the feature calls them, so importing them costs
// nothing on a processor that never takes that path.
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    _mm256_add_ps, _mm256_and_ps, _mm256_castsi256_ps, _mm256_loadu_ps, _mm256_mul_ps,
    _mm256_set1_epi32, _mm256_setzero_ps, _mm256_storeu_ps, _mm256_sub_ps,
};

thread_local! {
    /// The ADC lookup table for the query the calling thread is running.
    ///
    /// The table belongs to a query, not to an index. It used to live on
    /// `DistPQ`, one per index, which meant two searches overlapping would each
    /// overwrite the other's table and score candidates against a query they
    /// were never given. An exclusive lock on the graph was the only thing
    /// preventing that, so the table had to move before the lock could be
    /// relaxed.
    ///
    /// `Distance::eval` takes `&self` and has no parameter to carry per query
    /// state, so the table cannot be threaded through as an argument. Thread
    /// local storage is the way to give it to `eval` without giving it to the
    /// index, and it needs no change to the vendored crate.
    ///
    /// The invariant this rests on is that one query's traversal runs entirely
    /// on the thread that installed its table. `Hnsw::search` is sequential
    /// within a single query, so that holds. `batch_search_parallel` splits
    /// across queries rather than within one, and each query installs its own
    /// table on the worker that runs it. Adopting `Hnsw::parallel_search`, which
    /// would fan one query's distance evaluations out across the pool, would
    /// break this and must not be done without replacing the mechanism.
    static QUERY_LUT: RefCell<Option<QueryTable>> = const { RefCell::new(None) };
}

/// The metric a quantized graph orders and scores by
///
/// A quantized graph used to have one scorer whatever space the index declared,
/// which is why `l1` and `dot` were refused, and the measurements recorded on
/// `validate_space_supports_quantization` keep both refused. `l2` and `cosine`
/// both survive that refusal but they do not want the same number, so the
/// scorer takes which one it is serving rather than inferring it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PqMetric {
    /// Squared L2 from the query to the reconstruction.
    ///
    /// What the ADC table sums directly. `Collection::sqrt_adc_page` roots the
    /// page on the way out, because the ordering is the same before and after
    /// and the root is worth one call per returned candidate rather than one
    /// per distance evaluation.
    SquaredL2,
    /// Cosine distance from the query to the reconstruction.
    ///
    /// Not a monotone map of the squared L2, because the conversion divides by
    /// the reconstruction's own length and that varies from record to record.
    /// So this changes the ordering as well as the number, which is the point
    /// of it. Measured reconstruction norms run 0.85 to 0.96 at the shipped
    /// dbpedia default against a stored norm of 1.0.
    Cosine,
}

impl PqMetric {
    /// The metric a product quantized graph over `space` orders and scores
    /// by, which is the choice `VectorGraph::new_pq` makes with the variant:
    /// squared L2 for `l2` and `l1`, and cosine for `cosine` and for a name
    /// it does not recognise.
    pub fn of_space(space: &str) -> PqMetric {
        match space {
            "l2" | "l1" => PqMetric::SquaredL2,
            _ => PqMetric::Cosine,
        }
    }
}

/// A query's tables, in the shape the metric being served needs
///
/// The variant is chosen by `DistPQ::install_query_lut` from the `DistPQ` doing
/// the installing, and the guard it returns is held for the whole traversal, so
/// the table `eval` finds is always the one its own metric installed. `eval`
/// matches on the table rather than on the metric, which means the two can
/// never be read against each other.
enum QueryTable {
    /// The ADC table, one row per subvector, indexed by centroid.
    SquaredL2(Vec<Vec<f32>>),
    /// The ADC table with each centroid's squared norm interleaved beside it,
    /// flat, plus what the query itself contributes to a cosine distance.
    ///
    /// `q_norm_sq` and `inv_q_norm` are taken from the query rather than
    /// assumed to be one. Every path into a cosine index normalises, so they
    /// are one in practice, but taking them costs one pass over the query per
    /// search and makes the scorer right for a caller that reaches it another
    /// way. `inv_q_norm` is zero for a zero query, which puts a vector of no
    /// direction at distance one from everything, where `cosine_normalized`
    /// puts it too.
    Cosine {
        lut: Vec<f32>,
        k: usize,
        q_norm_sq: f32,
        inv_q_norm: f32,
    },
}
/// Holds a query's ADC table on the calling thread and removes it on drop.
///
/// Drop rather than an explicit clear, so an early return or a panic inside the
/// traversal cannot leave a stale table behind for the next query this thread
/// runs. A leftover table would be read as if it belonged to that next query.
pub(crate) struct QueryLut;
impl Drop for QueryLut {
    fn drop(&mut self) {
        QUERY_LUT.with(|slot| *slot.borrow_mut() = None);
    }
}
/// Custom distance function for Product Quantization using ADC
///
/// One of the six implementors of `graph::Distance`, and the one over `u8`
/// codes.
///
/// It was declared in `hnsw_index` for the first six releases because the dump
/// format those releases wrote carried `std::any::type_name::<D>()` in its
/// header and the load path compared it by exact equality. `type_name` reports
/// where a type is **declared**, so moving it changed what every save wrote and
/// stopped every saved quantized index from loading.
///
/// ZeusDB's own format carries a `graph::dump::GraphKind` discriminant instead,
/// so the pin is gone. It was costing a dependency cycle: `graph` reached into
/// the index module for this one name, through a re-export in this file that hid
/// the fact, while the index is built on `graph`.
#[derive(Clone)]
pub struct DistPQ {
    /// Reference to the PQ instance for accessing centroids
    pq: Arc<PQ>,
    /// Which distance this graph declared, which decides both the number `eval`
    /// returns and the order it induces. Fixed when the graph is built and read
    /// back from the graph's own variant at load, so a saved index scores the
    /// way it was built.
    metric: PqMetric,
}
impl DistPQ {
    pub fn new(pq: Arc<PQ>, metric: PqMetric) -> Self {
        DistPQ { pq, metric }
    }

    /// Bytes one code occupies, which is the length of the dummy query the
    /// seam hands the traversal. The codebook is private to this type, so the
    /// seam asks rather than reaching into it.
    pub(crate) fn subvectors(&self) -> usize {
        self.pq.subvectors()
    }

    /// Values one raw query holds, which is the width of the query the ADC
    /// table is computed from.
    pub(crate) fn dim(&self) -> usize {
        self.pq.dim()
    }

    /// The vector one code stands for, which the seam uses as a query when
    /// it times a search on a graph that holds codes alone.
    pub(crate) fn reconstruct(&self, codes: &[u8]) -> Result<Vec<f32>, String> {
        self.pq.reconstruct(codes)
    }

    /// Compute this query's ADC table and install it for the calling thread.
    ///
    /// The returned guard must be held for the whole traversal. Dropping it
    /// early returns the thread to graph construction mode, where `eval` reads
    /// the codebook's symmetric table instead.
    pub(crate) fn install_query_lut(&self, query: &[f32]) -> Result<QueryLut, String> {
        if !self.pq.is_trained() {
            return Err("PQ must be trained before ADC computation".to_string());
        }

        let table = match self.metric {
            PqMetric::SquaredL2 => QueryTable::SquaredL2(self.pq.compute_adc_lut(query)?),
            PqMetric::Cosine => {
                let lut = self.pq.compute_adc_lut_with_norms(query)?;
                let q_norm_sq: f32 = query.iter().map(|x| x * x).sum();
                let inv_q_norm = if q_norm_sq > 0.0 {
                    q_norm_sq.sqrt().recip()
                } else {
                    0.0
                };
                QueryTable::Cosine {
                    lut,
                    k: self.pq.num_centroids(),
                    q_norm_sq,
                    inv_q_norm,
                }
            }
        };
        QUERY_LUT.with(|slot| *slot.borrow_mut() = Some(table));
        Ok(QueryLut)
    }
}
impl Distance<u8> for DistPQ {
    /// Distance between two points the graph holds, both of which are PQ codes
    ///
    /// A query table on this thread means a search is running. `a` is then the
    /// dummy code vector `VectorGraph::search` passes, the real query lives in
    /// the table, and the distance is asymmetric: query subvector against stored
    /// centroid.
    ///
    /// No query table means graph construction, where there is no query and
    /// both `a` and `b` are stored codes. The distance is then symmetric,
    /// centroid against centroid, read from the table the codebook carries.
    /// Returning infinity here, which is what this did until the symmetric
    /// table existed, made every candidate tie in the neighbour selection
    /// heuristic and left the graph with one edge per node.
    ///
    /// **Both branches answer on the metric the graph declared.** Under
    /// [`PqMetric::SquaredL2`] that is a sum of squared L2 distances in both
    /// cases, so they are on one scale and neither takes a square root. Under
    /// [`PqMetric::Cosine`] both are cosine distances to the reconstruction,
    /// which is what the index reports, and both need a second sum the ADC
    /// table alone cannot give. The search branch reads that sum from the
    /// norms interleaved into the query table and the construction branch
    /// reads it from the codebook's own norm table.
    ///
    /// The two metrics do not induce the same order, so a graph must be built
    /// and searched on one of them and not on both. That is why the metric sits
    /// on the scorer rather than being applied to the page afterwards.
    ///
    /// Choosing the branch on the table rather than on `a` is deliberate. The
    /// dummy query is a valid code slice and cannot be told apart from real
    /// codes by inspection. It is sound because the table is thread local, so an
    /// insertion can never observe a query table it did not install itself, no
    /// matter what any other thread is doing at the time. That used to depend on
    /// the graph mutex serialising searches against insertions, which is the
    /// dependency this removes.
    fn eval(&self, a: &[u8], b: &[u8]) -> f32 {
        QUERY_LUT.with(|slot| {
            let slot = slot.borrow();
            match slot.as_ref() {
                None => match self.metric {
                    PqMetric::SquaredL2 => self.pq.symmetric_distance(a, b),
                    PqMetric::Cosine => self.pq.symmetric_cosine_distance(a, b),
                },
                Some(QueryTable::SquaredL2(lut)) => {
                    // b.len() should equal pq.subvectors()
                    let mut sum = 0.0f32;
                    for (sv, &code) in b.iter().enumerate() {
                        // lut[sv][code]
                        let distance_component = lut
                            .get(sv)
                            .and_then(|row| row.get(code as usize))
                            .copied()
                            .unwrap_or(f32::INFINITY);
                        sum += distance_component;
                    }
                    sum
                }
                Some(QueryTable::Cosine {
                    lut,
                    k,
                    q_norm_sq,
                    inv_q_norm,
                }) => {
                    let (k, q_norm_sq, inv_q_norm) = (*k, *q_norm_sq, *inv_q_norm);
                    // The ADC sum and the squared norm of the reconstruction,
                    // accumulated together. The pair for one subvector is
                    // adjacent, so a candidate still costs one lookup per
                    // subvector and one bounds check for both halves.
                    let mut adc = 0.0f32;
                    let mut norm_sq = 0.0f32;
                    for (sv, &code) in b.iter().enumerate() {
                        let at = 2 * (sv * k + code as usize);
                        match lut.get(at..at + 2) {
                            Some(pair) => {
                                adc += pair[0];
                                norm_sq += pair[1];
                            }
                            // Out of range is what the branch above answers
                            // with infinity, and it sorts a malformed code
                            // last rather than nearest.
                            None => return f32::INFINITY,
                        }
                    }
                    if norm_sq <= 0.0 {
                        // A reconstruction of length zero has no direction, so
                        // it sits at distance one from everything.
                        return 1.0;
                    }
                    // dot(q, c) = (|q|^2 + |c|^2 - adc) / 2, exactly, because
                    // adc is |q - c|^2. Task-measured against the directly
                    // computed inner product over 25,000 reconstructions, the
                    // largest relative error was 2.1e-15 in float64.
                    let dot = (q_norm_sq + norm_sq - adc) * 0.5;
                    let d = 1.0 - dot * inv_q_norm / norm_sq.sqrt();
                    // Not `d.max(0.0)`, which would swallow a NaN, and matching
                    // what `cosine_normalized` does with a dot product landing
                    // just above one.
                    if d < 0.0 {
                        0.0
                    } else {
                        d
                    }
                }
            }
        })
    }
}

/// One query's table over a codebook, held on the calling thread, with the
/// score a product quantized graph over that codebook gives a code for the
/// query.
///
/// The table is the one [`DistPQ::install_query_lut`] installs for a
/// traversal and [`CodeKernel::score`] is [`DistPQ::eval`] over it, so a
/// code scores the bits a traversal gives the node that holds it. The table
/// leaves the thread when this value is dropped, and the value stays on the
/// thread that made it, since the table is that thread's.
pub struct CodeKernel {
    distance: DistPQ,
    /// The code slice the kernel takes in the query's place, as a traversal
    /// hands it one.
    dummy: Vec<u8>,
    _table: QueryLut,
    _on_this_thread: std::marker::PhantomData<*const ()>,
}

impl CodeKernel {
    /// The kernel of a graph over `pq` under `metric`, with the table for
    /// `query` installed on the calling thread. Refused where the codebook
    /// is not trained or the query is not its width.
    pub fn new(pq: Arc<PQ>, metric: PqMetric, query: &[f32]) -> Result<Self, String> {
        let distance = DistPQ::new(pq, metric);
        let table = distance.install_query_lut(query)?;
        let dummy = vec![0u8; distance.subvectors()];
        Ok(CodeKernel {
            distance,
            dummy,
            _table: table,
            _on_this_thread: std::marker::PhantomData,
        })
    }

    /// The score a traversal gives a node holding `codes`, on the scale the
    /// kernel returns.
    #[inline]
    pub fn score(&self, codes: &[u8]) -> f32 {
        self.distance.eval(&self.dummy, codes)
    }
}

/// Independent accumulators each kernel carries.
///
/// Eight, which is one AVX register of `f32` and two SSE2 registers, so the
/// source has enough independent work for either width. It is part of the
/// arithmetic rather than a tuning knob, since changing it changes the summation
/// order and therefore the last bits of every result. It is also the lane count
/// of [`f32x8`], and the two have to agree.
const LANES: usize = 8;

/// Sum the lanes.
///
/// Pairwise rather than left to right, so the error term grows with the log of
/// the lane count rather than with the count.
#[inline(always)]
fn reduce(acc: [f32; LANES]) -> f32 {
    let a0 = acc[0] + acc[4];
    let a1 = acc[1] + acc[5];
    let a2 = acc[2] + acc[6];
    let a3 = acc[3] + acc[7];
    (a0 + a2) + (a1 + a3)
}

/// Accumulate `$term` over both slices, `LANES` elements at a time.
///
/// `$term` is written in terms of two names the caller supplies. In the block
/// loop those names are bound to a [`f32x8`] each and in the tail they are bound
/// to one `f32` each, and the same expression serves both because the operators
/// and `abs` the three kernels use are spelled the same on either type. It is a
/// macro rather than a function taking a closure both for that and so that the
/// kernels share one loop without depending on the optimiser to see through a
/// call.
///
/// The `try_into` is what turns a subslice of known length into an array, which
/// is the form `f32x8::new` takes and the form that carries no bounds check.
///
/// Lengths are not required to match. A mismatch scores the common prefix rather
/// than panicking, which the graph never exercises because every vector in an
/// index has the index's dimension.
macro_rules! lane_loop {
    ($a:expr, $b:expr, $x:ident, $y:ident, $term:expr) => {{
        // Both slices are trimmed to the same whole number of blocks up front,
        // and the blocks are walked by one index. Zipping two `chunks_exact`
        // iterators instead leaves the compiler an exit test per slice per
        // iteration, which costs a compare and a branch in the hot loop.
        let n = core::cmp::min($a.len(), $b.len());
        let blocks = n / LANES;
        let main = blocks * LANES;
        let head_a = &$a[..main];
        let head_b = &$b[..main];

        let mut acc = f32x8::ZERO;
        for k in 0..blocks {
            let block_a: &[f32; LANES] = head_a[k * LANES..(k + 1) * LANES].try_into().unwrap();
            let block_b: &[f32; LANES] = head_b[k * LANES..(k + 1) * LANES].try_into().unwrap();
            let ($x, $y) = (f32x8::new(*block_a), f32x8::new(*block_b));
            acc += $term;
        }

        // The tail carries its own accumulator rather than folding into lane
        // zero, so a dimension that is not a multiple of eight still sums in a
        // fixed order.
        let mut tail = 0.0f32;
        for j in main..n {
            let ($x, $y) = ($a[j], $b[j]);
            tail += $term;
        }

        // `to_array` reads the lanes back in index order, so `reduce` sees the
        // same eight values in the same positions it saw when the accumulator
        // was an array.
        reduce(acc.to_array()) + tail
    }};
}

/// Inner product of two vectors, over the pair of SSE registers `f32x8` is on
/// the target the wheel is built for.
#[inline]
fn dot_baseline(a: &[f32], b: &[f32]) -> f32 {
    lane_loop!(a, b, x, y, x * y)
}

/// Sum of absolute differences, baseline path.
#[inline]
fn l1_baseline(a: &[f32], b: &[f32]) -> f32 {
    lane_loop!(a, b, x, y, (x - y).abs())
}

/// Sum of squared differences before the square root, baseline path.
#[inline]
fn l2_squared_baseline(a: &[f32], b: &[f32]) -> f32 {
    lane_loop!(a, b, x, y, {
        let d = x - y;
        d * d
    })
}

/// The same block loop in 256-bit intrinsics.
///
/// `$wide` is the term over a pair of `__m256` and `$scalar` is the term over a
/// pair of `f32`, written separately because the sign-bit clear `l1` needs is
/// `_mm256_and_ps` on the register and `f32::abs` on the scalar. Everything
/// else about the loop matches [`lane_loop`], including the block width, the
/// order the lanes are accumulated in, the separate tail accumulator and the
/// reduction.
///
/// The loads are unaligned. A slice carries no alignment beyond four bytes and
/// `_mm256_loadu_ps` is the load that does not require one, which costs nothing
/// on any processor that has AVX at all.
///
/// # Safety
///
/// Expanded only inside a function carrying `#[target_feature(enable = "avx")]`,
/// which every caller below does, and reached only where the feature was
/// detected. The pointer arithmetic stays inside both slices, because `blocks`
/// is the floor of the shorter length divided by the block width.
#[cfg(target_arch = "x86_64")]
macro_rules! avx_lane_loop {
    ($a:expr, $b:expr, $x:ident, $y:ident, $wide:expr, $scalar:expr) => {{
        let n = core::cmp::min($a.len(), $b.len());
        let blocks = n / LANES;
        let main = blocks * LANES;

        let mut acc = _mm256_setzero_ps();
        for k in 0..blocks {
            let ($x, $y) = (
                _mm256_loadu_ps($a.as_ptr().add(k * LANES)),
                _mm256_loadu_ps($b.as_ptr().add(k * LANES)),
            );
            acc = _mm256_add_ps(acc, $wide);
        }

        // Lane `i` leaves the register at index `i`, which is where `to_array`
        // puts lane `i` of an `f32x8`, so `reduce` sees the same eight values
        // in the same positions on either path.
        let mut lanes = [0.0f32; LANES];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);

        let mut tail = 0.0f32;
        for j in main..n {
            let ($x, $y) = ($a[j], $b[j]);
            tail += $scalar;
        }

        reduce(lanes) + tail
    }};
}

/// Inner product over eight wide registers.
///
/// # Safety
///
/// The caller must have detected `avx`. [`dot`] checks it before the call,
/// and the other caller is the kernel of an [`Avx`] value, which exists only
/// where it was detected.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn dot_avx(a: &[f32], b: &[f32]) -> f32 {
    avx_lane_loop!(a, b, x, y, _mm256_mul_ps(x, y), x * y)
}

/// Sum of absolute differences over eight wide registers.
///
/// The absolute value is a sign-bit clear on both paths. `wide` clears it with
/// a bitwise and against `0x7fff_ffff` and so does this, so a negative zero and
/// a NaN payload survive identically rather than through two different rules.
///
/// # Safety
///
/// The caller must have detected `avx`. [`l1`] checks it before the call,
/// and the other caller is the kernel of an [`Avx`] value, which exists only
/// where it was detected.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn l1_avx(a: &[f32], b: &[f32]) -> f32 {
    let mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    avx_lane_loop!(
        a,
        b,
        x,
        y,
        _mm256_and_ps(_mm256_sub_ps(x, y), mask),
        (x - y).abs()
    )
}

/// Sum of squared differences over eight wide registers, before the square
/// root.
///
/// # Safety
///
/// The caller must have detected `avx`. [`l2_squared`] checks it before the call,
/// and the other caller is the kernel of an [`Avx`] value, which exists only
/// where it was detected.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn l2_squared_avx(a: &[f32], b: &[f32]) -> f32 {
    avx_lane_loop!(
        a,
        b,
        x,
        y,
        {
            let d = _mm256_sub_ps(x, y);
            _mm256_mul_ps(d, d)
        },
        {
            let d = x - y;
            d * d
        }
    )
}

/// Whether this processor has AVX, decided once and remembered.
///
/// The answer is a property of the processor, so it is read from a single byte
/// of static state rather than recomputed. The load is `Relaxed` because
/// nothing is published behind it: the byte is the whole message, two threads
/// racing to fill it write the same value, and no path reads a pointer or a
/// buffer whose initialisation the flag would have to order.
///
/// The detection itself is `#[cold]` and out of line, so the inlined form at
/// every call site is a load, a compare and a predictable branch. It runs once
/// per process. `is_x86_feature_detected!` reads `cpuid` and caches its own
/// answer as well, so even a miss here costs one further branch rather than an
/// instruction that serialises the pipeline.
#[cfg(target_arch = "x86_64")]
mod feature {
    use std::sync::atomic::{AtomicU8, Ordering};

    const UNKNOWN: u8 = 0;
    const ABSENT: u8 = 1;
    const PRESENT: u8 = 2;

    static AVX: AtomicU8 = AtomicU8::new(UNKNOWN);

    #[cold]
    fn detect() -> bool {
        let present = std::arch::is_x86_feature_detected!("avx");
        AVX.store(if present { PRESENT } else { ABSENT }, Ordering::Relaxed);
        present
    }

    #[inline(always)]
    pub(super) fn avx() -> bool {
        #[cfg(test)]
        super::checks::count();
        match AVX.load(Ordering::Relaxed) {
            PRESENT => true,
            ABSENT => false,
            _ => detect(),
        }
    }

    /// What the dispatch resolved to, for the tests and for the report.
    #[cfg(test)]
    pub(super) fn avx_detected() -> bool {
        avx()
    }
}

/// The three kernels as one path of a processor computes them.
///
/// A value of an implementing type names one path. A caller that evaluates
/// many distances takes one from [`resolve`] once, for a search, a build step
/// or a scan, and every distance it then evaluates runs that path's kernel
/// with no check of the processor. Every path returns the same bits for the
/// same slices, which `every_kernel_path_returns_the_scalar_bits` holds.
pub(crate) trait Kernels: Copy {
    /// Inner product of two vectors.
    fn dot(self, a: &[f32], b: &[f32]) -> f32;
    /// Sum of absolute differences.
    fn l1(self, a: &[f32], b: &[f32]) -> f32;
    /// Sum of squared differences, before the square root.
    fn l2_squared(self, a: &[f32], b: &[f32]) -> f32;
}

/// The path every processor takes: the block loop over `f32x8`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Baseline;

impl Kernels for Baseline {
    #[inline(always)]
    fn dot(self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        dot_baseline(a, b)
    }

    #[inline(always)]
    fn l1(self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        l1_baseline(a, b)
    }

    #[inline(always)]
    fn l2_squared(self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        l2_squared_baseline(a, b)
    }
}

/// The path a processor with AVX takes: the block loop in 256-bit intrinsics.
///
/// A value exists only where the feature was detected: [`Avx::detected`]
/// makes one after the check, and [`Avx::assumed`] makes one for a function
/// that is reached only after the check. So a kernel called through a value
/// runs on a processor that has the feature.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Avx(());

#[cfg(target_arch = "x86_64")]
impl Avx {
    /// The path, where this processor has AVX.
    #[inline(always)]
    pub(crate) fn detected() -> Option<Avx> {
        feature::avx().then_some(Avx(()))
    }

    /// The path, with no check of the processor.
    ///
    /// # Safety
    ///
    /// The caller is reached only where [`Avx::detected`] answered a value.
    #[inline(always)]
    unsafe fn assumed() -> Avx {
        Avx(())
    }
}

#[cfg(target_arch = "x86_64")]
impl Kernels for Avx {
    #[inline(always)]
    fn dot(self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        // SAFETY: an `Avx` exists only where the feature was detected.
        unsafe { dot_avx(a, b) }
    }

    #[inline(always)]
    fn l1(self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        // SAFETY: an `Avx` exists only where the feature was detected.
        unsafe { l1_avx(a, b) }
    }

    #[inline(always)]
    fn l2_squared(self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        // SAFETY: an `Avx` exists only where the feature was detected.
        unsafe { l2_squared_avx(a, b) }
    }
}

/// The kernel path of this processor.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Resolved {
    /// The processor takes the baseline path.
    Baseline(Baseline),
    /// The processor has AVX and takes that path.
    #[cfg(target_arch = "x86_64")]
    Avx(Avx),
}

/// Resolve the kernel path of this processor, by one read of the cached
/// feature byte on x86-64 and by no read anywhere else.
///
/// A search, a build step, a scan and a timing run each call this once and
/// evaluate every distance on the path it answers.
#[inline(always)]
pub(crate) fn resolve() -> Resolved {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(test)]
        if checks::baseline_forced() {
            return Resolved::Baseline(Baseline);
        }
        if let Some(avx) = Avx::detected() {
            return Resolved::Avx(avx);
        }
    }
    Resolved::Baseline(Baseline)
}

/// What the tests read and set of the kernel path on their own thread: how
/// many times the cached feature byte was read, and whether [`resolve`]
/// answers the baseline path whatever the processor has.
#[cfg(test)]
pub(crate) mod checks {
    use std::cell::Cell;

    thread_local! {
        static COUNT: Cell<usize> = const { Cell::new(0) };
        static BASELINE_FORCED: Cell<bool> = const { Cell::new(false) };
    }

    /// Count one read of the feature byte on this thread.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn count() {
        COUNT.with(|count| count.set(count.get() + 1));
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn baseline_forced() -> bool {
        BASELINE_FORCED.with(Cell::get)
    }

    /// Reads of the feature byte this thread has made since the last call,
    /// which resets the count. Zero on every target but x86-64, which reads
    /// no byte.
    pub(crate) fn take() -> usize {
        COUNT.with(|count| count.replace(0))
    }

    /// Run `body` with every resolution on this thread answering the
    /// baseline path, and put the setting back afterwards.
    pub(crate) fn on_baseline<R>(body: impl FnOnce() -> R) -> R {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                BASELINE_FORCED.with(|forced| forced.set(self.0));
            }
        }
        let _restore = Restore(BASELINE_FORCED.with(|forced| forced.replace(true)));
        body()
    }
}

/// Cosine distance on unit vectors, on the kernel path `K`.
///
/// The value [`CosineDist`] returns for the same pair, bit for bit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CosineOn<K>(pub(crate) K);

impl<K: Kernels> Distance<f32> for CosineOn<K> {
    #[inline]
    fn eval(&self, va: &[f32], vb: &[f32]) -> f32 {
        cosine_from_dot(self.0.dot(va, vb))
    }
}

/// Euclidean distance, on the kernel path `K`.
///
/// The value [`L2Dist`] returns for the same pair, bit for bit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct L2On<K>(pub(crate) K);

impl<K: Kernels> Distance<f32> for L2On<K> {
    #[inline]
    fn eval(&self, va: &[f32], vb: &[f32]) -> f32 {
        self.0.l2_squared(va, vb).sqrt()
    }
}

/// Sum of absolute differences, on the kernel path `K`.
///
/// The value [`L1Dist`] returns for the same pair, bit for bit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct L1On<K>(pub(crate) K);

impl<K: Kernels> Distance<f32> for L1On<K> {
    #[inline]
    fn eval(&self, va: &[f32], vb: &[f32]) -> f32 {
        self.0.l1(va, vb)
    }
}

/// One less the inner product, on the kernel path `K`.
///
/// The value [`DotDist`] returns for the same pair, bit for bit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DotOn<K>(pub(crate) K);

impl<K: Kernels> Distance<f32> for DotOn<K> {
    #[inline]
    fn eval(&self, va: &[f32], vb: &[f32]) -> f32 {
        1.0 - self.0.dot(va, vb)
    }
}

/// Each raw distance takes its scorer from a kernel path.
macro_rules! raw_path {
    ($distance:ty, $scorer:ident) => {
        impl<K: Kernels> Path<f32, $distance> for K {
            type Scorer<'a> = $scorer<K>;

            #[inline(always)]
            fn scorer(self, _distance: &$distance) -> $scorer<K> {
                $scorer(self)
            }
        }
    };
}

raw_path!(CosineDist, CosineOn);
raw_path!(L2Dist, L2On);
raw_path!(L1Dist, L1On);
raw_path!(DotDist, DotOn);

/// The raw distance of `space` as one function on this processor's kernel
/// path, resolved here once.
///
/// For a caller that scores many vectors through one function: an exact
/// scan, a rerank and a calibration. The function returns the bits the
/// space's distance type returns for the same pair. An unrecognised name is
/// cosine, as it is where a graph is built.
pub fn raw_distance(space: &str) -> fn(&[f32], &[f32]) -> f32 {
    match resolve() {
        Resolved::Baseline(_) => match space {
            "l2" => |a: &[f32], b: &[f32]| L2On(Baseline).eval(a, b),
            "l1" => |a: &[f32], b: &[f32]| L1On(Baseline).eval(a, b),
            "dot" => |a: &[f32], b: &[f32]| DotOn(Baseline).eval(a, b),
            _ => |a: &[f32], b: &[f32]| CosineOn(Baseline).eval(a, b),
        },
        // Each function of this arm is handed out here alone, and the arm is
        // reached only where the feature was detected.
        #[cfg(target_arch = "x86_64")]
        Resolved::Avx(_) => match space {
            // SAFETY: see the arm.
            "l2" => |a: &[f32], b: &[f32]| L2On(unsafe { Avx::assumed() }).eval(a, b),
            // SAFETY: see the arm.
            "l1" => |a: &[f32], b: &[f32]| L1On(unsafe { Avx::assumed() }).eval(a, b),
            // SAFETY: see the arm.
            "dot" => |a: &[f32], b: &[f32]| DotOn(unsafe { Avx::assumed() }).eval(a, b),
            // SAFETY: see the arm.
            _ => |a: &[f32], b: &[f32]| CosineOn(unsafe { Avx::assumed() }).eval(a, b),
        },
    }
}

/// Inner product of two vectors.
#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if feature::avx() {
        // SAFETY: the feature was detected on the line above.
        return unsafe { dot_avx(a, b) };
    }
    dot_baseline(a, b)
}

/// Sum of absolute differences.
#[inline]
pub(crate) fn l1(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if feature::avx() {
        // SAFETY: the feature was detected on the line above.
        return unsafe { l1_avx(a, b) };
    }
    l1_baseline(a, b)
}

/// Sum of squared differences, before the square root.
#[inline]
fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if feature::avx() {
        // SAFETY: the feature was detected on the line above.
        return unsafe { l2_squared_avx(a, b) };
    }
    l2_squared_baseline(a, b)
}

/// Euclidean distance, square root taken.
#[inline]
pub(crate) fn l2(a: &[f32], b: &[f32]) -> f32 {
    l2_squared(a, b).sqrt()
}

/// Cosine distance on vectors that are already unit length.
///
/// # Precondition
///
/// **Both arguments must be L2 normalised.** The whole point of this function is
/// that it does not recompute what the caller has already paid for, so it takes
/// the norms as given rather than checking them. On an unnormalised pair it
/// returns `1 - dot`, which is not a cosine distance and is not scale invariant.
///
/// ZeusDB holds the precondition by normalising in `process_vector_for_space`,
/// which every insertion and every query on a cosine index passes through.
///
/// # Two departures from the implementation this replaced
///
/// A zero vector was distance zero from everything under `DistCosine`, because
/// the branch guarding the division returned zero when either norm was zero.
/// That made an all-zero record the top hit for every query on the index. Here
/// it is distance one, which is where a vector of no direction belongs on a
/// scale whose middle is orthogonal.
///
/// A non-finite component propagates rather than being reported as a perfect
/// match. `f32::max` returns the other operand when one is NaN, so the obvious
/// clamp would turn NaN into zero. The comparison below keeps it. `DistCosine`
/// asserted on the same input and aborted the process instead. Neither case is
/// reachable from `add` or `search`, both of which reject non-finite input.
#[inline]
pub(crate) fn cosine_normalized(a: &[f32], b: &[f32]) -> f32 {
    let d = 1.0 - dot(a, b);
    // Not `d.max(0.0)`, which would swallow a NaN. A pair of identical unit
    // vectors can accumulate a dot product just above one, and reporting that as
    // a small negative distance would be a surprising score for an exact match.
    if d < 0.0 {
        0.0
    } else {
        d
    }
}

/// A distance as a search orders it: the distance itself, or positive
/// infinity, the farthest, where it is not a number.
///
/// Finite values give a distance that is not a number in one way, an inner
/// product whose partial sums pass what a float32 holds with both signs. A
/// traversal applies this to the entry's distance and to each distance it
/// keeps, and an exact scan and a rerank to each score, so no NaN reaches a
/// heap or a sort and a page scores such a record as infinity.
#[inline(always)]
pub fn farthest_if_nan(distance: f32) -> f32 {
    if distance.is_nan() {
        f32::INFINITY
    } else {
        distance
    }
}

/// The largest Euclidean norm, 2^62, of a vector an index under `l2`, `dot`
/// or `l1` takes, and of a query such an index searches for.
///
/// Within it every value those metrics compute in `f32` from vectors within
/// it stays finite: a squared distance is at most 2^126, a dot product at
/// most 2^124, an `l1` distance at most 2^71 at the widest dimension, the sum
/// a k-means step takes over a cluster of fewer than 2^24 members at most
/// 2^86, and 254 times a scale the scalar codec trains at most 2^63. A cosine
/// index normalizes every vector, so the bound does not apply to it.
pub const NORM_BOUND: f64 = 4_611_686_018_427_387_904.0;

/// [`NORM_BOUND`] in `f32`, where 2^62 is exact, which bounds every value of
/// a vector within it and so every value a codebook or a scalar codec fitted
/// to such vectors holds.
pub(crate) const NORM_BOUND_F32: f32 = f32::from_bits(0x5E80_0000);

/// 2^123, the sum of squares in `f32` at or below which [`screen`] admits a
/// vector of up to [`SCREEN_WIDTH`] values in one pass.
const SQUARES_WITHIN: f32 = f32::from_bits(0x7D00_0000);

/// The widest vector [`screen`] admits in one pass. Over this many values the
/// rounding of a sum of squares in `f32`, taken in eight lanes, is below one
/// part in 2^10, so a sum at most [`SQUARES_WITHIN`] is a sum below 2^124 in
/// `f64` as well, being a norm below [`NORM_BOUND`].
const SCREEN_WIDTH: usize = 1 << 16;

/// What [`screen`] finds in the values of a vector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Screen {
    /// Every value is finite, and the Euclidean norm is within
    /// [`NORM_BOUND`] where the bound applies.
    Admitted,
    /// The first value that is not finite, and its position.
    NotFinite { index: usize, value: f32 },
    /// The Euclidean norm, taken in `f64`, past [`NORM_BOUND`].
    PastBound { norm: f64 },
}

/// Hold every value of `values` finite and, where `bounded`, its Euclidean
/// norm, taken in `f64`, to [`NORM_BOUND`].
///
/// One pass takes the sum of squares in `f32` with the dot kernel. A sum at
/// most 2^123 admits the vector: every value is finite and the norm is within
/// the bound. A NaN, an infinity and a sum past 2^123 take a second pass,
/// which finds the first value that is not finite, and then, where
/// `bounded`, takes the norm in `f64`, where the square of every `f32` is
/// exact.
pub fn screen(values: &[f32], bounded: bool) -> Screen {
    if values.len() <= SCREEN_WIDTH && dot(values, values) <= SQUARES_WITHIN {
        return Screen::Admitted;
    }
    if let Some((index, &value)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Screen::NotFinite { index, value };
    }
    if bounded {
        let norm = norm_f64(values);
        if norm > NORM_BOUND {
            return Screen::PastBound { norm };
        }
    }
    Screen::Admitted
}

/// The Euclidean norm of `values`, taken in `f64`, where the square of every
/// `f32` is exact and no sum of them overflows.
pub fn norm_f64(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|&value| f64::from(value) * f64::from(value))
        .sum::<f64>()
        .sqrt()
}

/// The words a refusal names a component with that the check of a vector
/// found not finite: the value the caller gave, where it is finite and a
/// float32 holds it as an infinity, and the value the check read otherwise.
pub fn not_finite_words(value: f32, given: Option<f64>) -> String {
    match given {
        Some(given) if given.is_finite() => format!("{given:e}, which a float32 holds as {value}"),
        _ => value.to_string(),
    }
}

/// What a refusal for a norm past [`NORM_BOUND`] says after it names the
/// vector, in the form of the refusal of a value that is not finite.
pub fn past_bound_words(norm: f64) -> String {
    format!(
        "has a Euclidean norm of {:e} (must be at most 2^62, {:e}, under l2, dot or l1)",
        norm, NORM_BOUND
    )
}

/// Cosine distance on vectors that are already unit length.
///
/// # The precondition
///
/// **Both arguments are assumed to be L2 normalised, and neither is checked
/// here.** `eval` is `1 - dot` and nothing else, which is what removing the two
/// norm computations the implementation this replaced did per call leaves. That is worth 6.14x on cosine and it runs once per
/// distance evaluation, of which a single search at dimension 1,536 makes
/// several thousand. Checking here would put the removed work back.
///
/// # Who satisfies it
///
/// Every path into a cosine graph normalises first, and
/// `graph::assert_unit_for_cosine` asserts it at the seam in debug builds. The
/// set of paths is closed. In outline,
/// insertion normalises in `Space::process_vector_for_space`, querying
/// normalises in `Space::validate_query` or in
/// `process_vector_for_space` on the two batch paths, and the three rebuild
/// paths re-insert vectors that were normalised when they were first stored.
///
/// # What happens if it is violated
///
/// Nothing observable, which is the danger. On an unnormalised pair `1 - dot`
/// is not a cosine distance and is not scale invariant, so the nearest point
/// becomes the one with the largest projection, which length dominates rather
/// than direction. It returns a number, the traversal completes, and the page
/// is wrong. Measured on a fixture of unnormalised uniform vectors at dimension
/// 32, **2,927 of 3,000 points could not find themselves by self query.**
///
/// # The one deliberate exception
///
/// `rerank::rescore_candidate` falls back to a PQ reconstruction when a record
/// has no raw vector, and a reconstruction is the concatenation of the nearest
/// centroid per subvector, so it is not unit length even when the vector it
/// approximates was. Measured norms run from 0.88 at the shipped default to
/// 0.41 at two subvectors and four bits. That is intended: the rescored score
/// has to be the number a raw index holding that reconstruction would report,
/// which `rerank_scores_come_from_the_raw_distances` pins. It is also why the
/// assertion is at the seam and not here, since no tolerance separates a
/// legitimate reconstruction from an unnormalised vector.
#[derive(Default, Copy, Clone, Debug)]
pub struct CosineDist;

impl Distance<f32> for CosineDist {
    #[inline]
    fn eval(&self, va: &[f32], vb: &[f32]) -> f32 {
        cosine_normalized(va, vb)
    }
}

/// Euclidean distance, square root taken.
#[derive(Default, Copy, Clone, Debug)]
pub struct L2Dist;

impl Distance<f32> for L2Dist {
    #[inline]
    fn eval(&self, va: &[f32], vb: &[f32]) -> f32 {
        l2(va, vb)
    }
}

/// Sum of absolute differences.
#[derive(Default, Copy, Clone, Debug)]
pub struct L1Dist;

impl Distance<f32> for L1Dist {
    #[inline]
    fn eval(&self, va: &[f32], vb: &[f32]) -> f32 {
        l1(va, vb)
    }
}

/// Inner product turned into a distance, as `1 - dot`.
///
/// This is what `space="dot"` scores with. Definitionally the same computation
/// as [`CosineDist`] once the input is normalised, and separate because it
/// carries no such precondition and no clamp: `add` does not normalise for this
/// space, so the length of a stored vector counts towards its score exactly as
/// the caller supplied it.
///
/// # Why `1 - dot` rather than `-dot`
///
/// Every ranking path in the crate orders ascending and treats the value as a
/// distance, so an inner product has to be negated to be usable at all. The
/// constant makes no difference to any ordering, and it makes the value equal
/// to the cosine distance for input that happens to be normalised, so the same
/// pair of vectors scores the same under both spaces. Without it a caller
/// switching from cosine to dot on normalised vectors would see every score
/// move by one.
///
/// **The value can be negative**, which no other space here produces. Any dot
/// product above one gives one, which unnormalised input reaches routinely.
/// Nothing orders on the sign; the graph, the exact scan and the result page
/// all compare the values against each other.
///
/// The implementation this replaced asserted that the dot product is at most
/// one and aborted the process otherwise, which a self comparison of a
/// normalised vector can trip by rounding. There is no assertion here.
#[derive(Default, Copy, Clone, Debug)]
pub struct DotDist;

impl Distance<f32> for DotDist {
    #[inline]
    fn eval(&self, va: &[f32], vb: &[f32]) -> f32 {
        1.0 - dot(va, vb)
    }
}

// ============================================================================
// THE SCALAR CODE KERNELS
// ============================================================================

thread_local! {
    /// The query the calling thread's scalar quantized search is running,
    /// at full width.
    ///
    /// The same shape as [`QUERY_LUT`] and for the same reason.
    /// `Distance::eval` takes `&self` and two stored points, and has no
    /// parameter to carry per query state, so a search installs its query
    /// on its own thread for the length of one traversal and the guard
    /// removes it. An insertion installs nothing, so the kernel it reaches
    /// is the symmetric one, code against code, and a search on another
    /// thread can never observe a query it did not install itself.
    static INT8_QUERY: RefCell<Option<Vec<f32>>> = const { RefCell::new(None) };
}

/// Holds a query on the calling thread for one scalar quantized traversal
/// and removes it on drop, so an early return or a panic inside the
/// traversal cannot leave it behind for the next query this thread runs.
pub(crate) struct Int8QueryGuard;

impl Drop for Int8QueryGuard {
    fn drop(&mut self) {
        INT8_QUERY.with(|slot| *slot.borrow_mut() = None);
    }
}

/// The metric a scalar quantized graph orders and scores by.
///
/// All four spaces, because every kernel here decodes the code to the
/// value it stands for and applies the space's own arithmetic to it. There
/// is no table fitted to one objective standing between the query and the
/// record, which is what kept two of the four spaces refused under product
/// quantization.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Int8Metric {
    Cosine,
    L2,
    L1,
    Dot,
}

impl Int8Metric {
    /// The metric a space name declares. An unrecognised name is cosine,
    /// which is what the two graph constructors fall back to as well, so
    /// the construction paths agree on what a bad space means.
    pub fn from_space(space: &str) -> Self {
        match space {
            "l2" => Int8Metric::L2,
            "l1" => Int8Metric::L1,
            "dot" => Int8Metric::Dot,
            _ => Int8Metric::Cosine,
        }
    }

    /// The space name this metric serves.
    pub fn space(self) -> &'static str {
        match self {
            Int8Metric::Cosine => "cosine",
            Int8Metric::L2 => "l2",
            Int8Metric::L1 => "l1",
            Int8Metric::Dot => "dot",
        }
    }
}

/// The distance over scalar quantized codes.
///
/// The sixth implementor of `graph::Distance`, over `i8` where the four raw
/// kernels are over `f32` and `DistPQ` is over `u8`.
///
/// # What it computes
///
/// Every value is decoded inside the kernel as `code * scale`, which is the
/// one multiply [`Int8Codec::reconstruct`] makes, and the space's own term
/// is then accumulated over the decoded values in the same eight lanes, the
/// same order and the same reduction the raw kernels use. So a distance
/// evaluated here is the `f32` the raw kernel returns over the decoded
/// vectors, bit for bit, and a graph built over codes is the graph the raw
/// builder builds over the decoded vectors, edge for edge. That is what lets
/// the recall of an index holding codes be measured on a raw index holding
/// the decoded values, and it is asserted by
/// `an_int8_graph_is_the_raw_graph_over_its_decoded_vectors` rather than
/// argued.
///
/// # The cosine row carries its norm
///
/// A cosine index encodes unit vectors, and the decoded vector is unit
/// length only to within the rounding the codes introduce. Scoring `1 - dot`
/// over it without correcting for that was measured at 100,000 records to
/// cost 0.004 of recall at 10 on 100 dimensional word vectors and 0.033 on
/// 1,536 dimensional embeddings against the same codes renormalised, because
/// a record whose decoded length came out above one outranked its
/// neighbours by that excess. So a cosine row is the codes followed by four
/// bytes holding the reciprocal of the decoded vector's length, computed
/// once when the record is encoded, and the kernel scores
/// `1 - dot(query, decoded) * inv_norm`, which is the cosine distance to the
/// renormalised decoded vector. Graph construction scales by the product of
/// both records' reciprocals, the product taken first, so the value is the
/// same whichever record is the query; the graph holds no stored distance
/// and relies on that. The other three metrics need no norm and their row is the codes
/// alone, so [`Int8Dist::row_width`] is the codec's width plus four on a
/// cosine graph and the codec's width otherwise.
///
/// # Search and construction
///
/// A query on this thread means a search is running. `a` is then the dummy
/// code vector the seam hands the traversal and the real query lives on the
/// thread at full width, so the distance is query against decoded code. No
/// query means graph construction, where both `a` and `b` are stored codes
/// and both are decoded. Choosing the branch on the thread rather than on
/// `a` is what `DistPQ` does, for the reason recorded there.
#[derive(Clone)]
pub struct Int8Dist {
    codec: Arc<Int8Codec>,
    metric: Int8Metric,
}

impl Int8Dist {
    pub fn new(codec: Arc<Int8Codec>, metric: Int8Metric) -> Self {
        Int8Dist { codec, metric }
    }

    /// Which space this graph declared.
    pub fn metric(&self) -> Int8Metric {
        self.metric
    }

    /// The codec the codes decode through.
    pub fn codec(&self) -> &Arc<Int8Codec> {
        &self.codec
    }

    /// Bytes one stored row holds, being one code a value and, on a cosine
    /// graph, the four bytes of the record's inverse norm after them. This
    /// is the width of the store and of the dummy query the seam hands the
    /// traversal.
    pub fn row_width(&self) -> usize {
        self.codec.dim() + self.tail_bytes()
    }

    /// The same as [`Int8Dist::row_width`], under the name the seam asks
    /// every distance for.
    pub(crate) fn dim(&self) -> usize {
        self.row_width()
    }

    /// Bytes after the codes in one row.
    #[inline]
    fn tail_bytes(&self) -> usize {
        match self.metric {
            Int8Metric::Cosine => INV_NORM_BYTES,
            _ => 0,
        }
    }

    /// Encode one vector as the row the graph stores for it: its codes, and
    /// on a cosine graph the reciprocal of the decoded vector's length.
    ///
    /// The norm is taken over the decoded values rather than the given
    /// ones, so it corrects exactly the length the codes decode to. A vector
    /// whose codes decode to zero gets a reciprocal of zero, which puts it
    /// at distance one from everything, where [`cosine_normalized`] puts a
    /// zero vector too. Refuses a vector of the wrong width.
    pub fn encode(&self, vector: &[f32]) -> Result<Vec<i8>, String> {
        let dim = self.codec.dim();
        if vector.len() != dim {
            return Err(format!(
                "Vector dimension mismatch: expected {}, got {}",
                dim,
                vector.len()
            ));
        }
        let mut row = vec![0i8; self.row_width()];
        self.codec.quantize_into(vector, &mut row[..dim]);
        if self.metric == Int8Metric::Cosine {
            let norm_sq = int8_dot_codes(&row[..dim], &row[..dim], self.codec.scales());
            let inv = if norm_sq > 0.0 {
                norm_sq.sqrt().recip()
            } else {
                0.0
            };
            for (slot, byte) in row[dim..].iter_mut().zip(inv.to_le_bytes()) {
                *slot = byte as i8;
            }
        }
        Ok(row)
    }

    /// The codes of one row, without the tail.
    #[inline]
    pub fn codes_of_row<'a>(&self, row: &'a [i8]) -> &'a [i8] {
        &row[..self.codec.dim().min(row.len())]
    }

    /// The inverse norm a cosine row carries, and one on every other row.
    #[inline]
    fn inv_norm(&self, row: &[i8]) -> f32 {
        let dim = self.codec.dim();
        if self.metric != Int8Metric::Cosine || row.len() < dim + INV_NORM_BYTES {
            return 1.0;
        }
        let tail = &row[dim..dim + INV_NORM_BYTES];
        f32::from_le_bytes([tail[0] as u8, tail[1] as u8, tail[2] as u8, tail[3] as u8])
    }

    /// The vector one row stands for, which on a cosine graph is the decoded
    /// vector scaled by the reciprocal the row carries, being the vector the
    /// graph scores as. Refuses a row of the wrong width.
    pub fn reconstruct(&self, row: &[i8]) -> Result<Vec<f32>, String> {
        if row.len() != self.row_width() {
            return Err(format!(
                "Row length mismatch: expected {}, got {}",
                self.row_width(),
                row.len()
            ));
        }
        let mut decoded = self.codec.reconstruct(self.codes_of_row(row))?;
        if self.metric == Int8Metric::Cosine {
            let inv = self.inv_norm(row);
            for value in decoded.iter_mut() {
                *value *= inv;
            }
        }
        Ok(decoded)
    }

    /// Install this query for the calling thread.
    ///
    /// The returned guard must be held for the whole traversal. Dropping it
    /// returns the thread to construction mode, where `eval` decodes both
    /// arguments.
    pub(crate) fn install_query(&self, query: &[f32]) -> Result<Int8QueryGuard, String> {
        if query.len() != self.codec.dim() {
            return Err(format!(
                "Query dimension mismatch: expected {}, got {}",
                self.codec.dim(),
                query.len()
            ));
        }
        INT8_QUERY.with(|slot| *slot.borrow_mut() = Some(query.to_vec()));
        Ok(Int8QueryGuard)
    }

    /// The distance from `query` to one row, on the metric this graph
    /// declared. What a search evaluates, reachable by name so an exact
    /// scan over rows scores the same number a traversal does.
    #[inline]
    pub fn query_distance(&self, query: &[f32], row: &[i8]) -> f32 {
        let scales = self.codec.scales();
        let codes = self.codes_of_row(row);
        match self.metric {
            Int8Metric::Cosine => {
                cosine_from_dot(int8_dot_query(query, codes, scales) * self.inv_norm(row))
            }
            Int8Metric::Dot => 1.0 - int8_dot_query(query, codes, scales),
            Int8Metric::L2 => int8_l2_squared_query(query, codes, scales).sqrt(),
            Int8Metric::L1 => int8_l1_query(query, codes, scales),
        }
    }

    /// The distance between two rows, on the metric this graph declared.
    /// What graph construction evaluates.
    #[inline]
    pub fn code_distance(&self, a: &[i8], b: &[i8]) -> f32 {
        let scales = self.codec.scales();
        let (ca, cb) = (self.codes_of_row(a), self.codes_of_row(b));
        match self.metric {
            Int8Metric::Cosine => cosine_from_dot(
                int8_dot_codes(ca, cb, scales) * (self.inv_norm(a) * self.inv_norm(b)),
            ),
            Int8Metric::Dot => 1.0 - int8_dot_codes(ca, cb, scales),
            Int8Metric::L2 => int8_l2_squared_codes(ca, cb, scales).sqrt(),
            Int8Metric::L1 => int8_l1_codes(ca, cb, scales),
        }
    }
}

/// Bytes a cosine row carries after its codes, being one `f32`.
pub(crate) const INV_NORM_BYTES: usize = 4;

impl Distance<i8> for Int8Dist {
    #[inline]
    fn eval(&self, a: &[i8], b: &[i8]) -> f32 {
        INT8_QUERY.with(|slot| match slot.borrow().as_ref() {
            Some(query) => self.query_distance(query, b),
            None => self.code_distance(a, b),
        })
    }
}

/// `1 - dot`, clamped at zero from below the way [`cosine_normalized`]
/// clamps and not through `f32::max`, which would swallow a NaN.
#[inline(always)]
fn cosine_from_dot(dot: f32) -> f32 {
    let d = 1.0 - dot;
    if d < 0.0 {
        0.0
    } else {
        d
    }
}

/// Decode one block of eight codes against their eight scales into the
/// lanes the kernels accumulate over.
///
/// Each lane is `code as f32 * scale`, the same scalar multiply
/// [`Int8Codec::reconstruct`] makes for that value, so the lane holds the
/// `f32` a raw store would hold for the decoded vector, bit for bit.
#[inline(always)]
fn decode_block(codes: &[i8; LANES], scales: &[f32; LANES]) -> f32x8 {
    let mut out = [0.0f32; LANES];
    for (slot, (&code, &scale)) in out.iter_mut().zip(codes.iter().zip(scales)) {
        *slot = decode(code, scale);
    }
    f32x8::new(out)
}

/// Accumulate `$term` over a query and a code vector, eight values at a
/// time, decoding the codes as they are loaded.
///
/// The same loop as [`lane_loop`] with the second operand decoded, so the
/// block width, the lane assignment, the separate tail accumulator and the
/// reduction are the raw kernel's, and a result here is the raw kernel's
/// result over the decoded vector.
macro_rules! int8_query_loop {
    ($q:expr, $codes:expr, $scales:expr, $x:ident, $y:ident, $term:expr) => {{
        let n = core::cmp::min($q.len(), core::cmp::min($codes.len(), $scales.len()));
        let blocks = n / LANES;
        let main = blocks * LANES;
        let head_q = &$q[..main];
        let head_c = &$codes[..main];
        let head_s = &$scales[..main];

        let mut acc = f32x8::ZERO;
        for k in 0..blocks {
            let block_q: &[f32; LANES] = head_q[k * LANES..(k + 1) * LANES].try_into().unwrap();
            let block_c: &[i8; LANES] = head_c[k * LANES..(k + 1) * LANES].try_into().unwrap();
            let block_s: &[f32; LANES] = head_s[k * LANES..(k + 1) * LANES].try_into().unwrap();
            let ($x, $y) = (f32x8::new(*block_q), decode_block(block_c, block_s));
            acc += $term;
        }

        let mut tail = 0.0f32;
        for j in main..n {
            let ($x, $y) = ($q[j], decode($codes[j], $scales[j]));
            tail += $term;
        }

        reduce(acc.to_array()) + tail
    }};
}

/// Accumulate `$term` over two code vectors, decoding both.
macro_rules! int8_code_loop {
    ($a:expr, $b:expr, $scales:expr, $x:ident, $y:ident, $term:expr) => {{
        let n = core::cmp::min($a.len(), core::cmp::min($b.len(), $scales.len()));
        let blocks = n / LANES;
        let main = blocks * LANES;
        let head_a = &$a[..main];
        let head_b = &$b[..main];
        let head_s = &$scales[..main];

        let mut acc = f32x8::ZERO;
        for k in 0..blocks {
            let block_a: &[i8; LANES] = head_a[k * LANES..(k + 1) * LANES].try_into().unwrap();
            let block_b: &[i8; LANES] = head_b[k * LANES..(k + 1) * LANES].try_into().unwrap();
            let block_s: &[f32; LANES] = head_s[k * LANES..(k + 1) * LANES].try_into().unwrap();
            let ($x, $y) = (
                decode_block(block_a, block_s),
                decode_block(block_b, block_s),
            );
            acc += $term;
        }

        let mut tail = 0.0f32;
        for j in main..n {
            let ($x, $y) = (decode($a[j], $scales[j]), decode($b[j], $scales[j]));
            tail += $term;
        }

        reduce(acc.to_array()) + tail
    }};
}

/// Inner product of a query and a decoded code vector.
#[inline]
fn int8_dot_query(q: &[f32], codes: &[i8], scales: &[f32]) -> f32 {
    int8_query_loop!(q, codes, scales, x, y, x * y)
}

/// Sum of absolute differences between a query and a decoded code vector.
#[inline]
fn int8_l1_query(q: &[f32], codes: &[i8], scales: &[f32]) -> f32 {
    int8_query_loop!(q, codes, scales, x, y, (x - y).abs())
}

/// Sum of squared differences between a query and a decoded code vector,
/// before the square root.
#[inline]
fn int8_l2_squared_query(q: &[f32], codes: &[i8], scales: &[f32]) -> f32 {
    int8_query_loop!(q, codes, scales, x, y, {
        let d = x - y;
        d * d
    })
}

/// Inner product of two decoded code vectors.
#[inline]
fn int8_dot_codes(a: &[i8], b: &[i8], scales: &[f32]) -> f32 {
    int8_code_loop!(a, b, scales, x, y, x * y)
}

/// Sum of absolute differences between two decoded code vectors.
#[inline]
fn int8_l1_codes(a: &[i8], b: &[i8], scales: &[f32]) -> f32 {
    int8_code_loop!(a, b, scales, x, y, (x - y).abs())
}

/// Sum of squared differences between two decoded code vectors, before the
/// square root.
#[inline]
fn int8_l2_squared_codes(a: &[i8], b: &[i8], scales: &[f32]) -> f32 {
    int8_code_loop!(a, b, scales, x, y, {
        let d = x - y;
        d * d
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::test_graph::TestGraph;
    use crate::rng::SeededRng;
    use rand::{RngExt, SeedableRng};

    /// Dimensions the grid runs at. 128, 768 and 1536 are the measured ones,
    /// and the rest are the awkward shapes around the eight wide block, being
    /// shorter than one block, one past a block, one short of a block, and a
    /// prime.
    const DIMS: [usize; 11] = [1, 2, 3, 7, 8, 9, 15, 17, 128, 768, 1536];

    fn rng(seed: u64) -> SeededRng {
        SeededRng::seed_from_u64(seed)
    }

    fn random_vector(rng: &mut SeededRng, dim: usize) -> Vec<f32> {
        (0..dim).map(|_| rng.random_range(-1.0f32..1.0)).collect()
    }

    fn normalize(v: &[f32]) -> Vec<f32> {
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            v.iter().map(|x| x / norm).collect()
        } else {
            v.to_vec()
        }
    }

    // The references. Every one accumulates in `f64` and rounds once at the end,
    // so they are the answer the `f32` kernels are approximating rather than a
    // second `f32` implementation of the same rounding.

    fn ref_dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum::<f64>()
    }

    fn ref_l1(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x as f64 - y as f64).abs())
            .sum::<f64>()
    }

    fn ref_l2(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// Relative deviation. Used for L1 and L2 only.
    ///
    /// Both are sums of non-negative terms, so nothing cancels and the relative
    /// error stays near the `f32` floor whatever the input magnitude is. Falls
    /// back to absolute where the reference is zero.
    fn relative(got: f32, want: f64) -> f64 {
        let diff = (got as f64 - want).abs();
        if want.abs() > 1e-12 {
            diff / want.abs()
        } else {
            diff
        }
    }

    /// Absolute deviation. Used for dot and cosine.
    ///
    /// A dot product is a sum of signed terms and cancels, so its relative error
    /// is governed by how much cancellation the particular pair happens to
    /// suffer rather than by the kernel. Two nearly parallel unit vectors have a
    /// cosine distance near zero and unbounded relative error for an absolute
    /// error of one `f32` step, which is the resolution floor recorded in its own
    /// test below and not a defect the summation order introduces. Both
    /// quantities are bounded on unit input, so the absolute figure is the one
    /// that means something.
    fn absolute(got: f32, want: f64) -> f64 {
        (got as f64 - want).abs()
    }

    /// The tolerance every agreement assertion in this module uses.
    ///
    /// Two parts per million. A `f32` carries about seven decimal digits and a
    /// 1536 term reduction over eight lanes adds roughly a further log2(1536/8)
    /// rounding steps, so a few parts per million is the floor for any `f32`
    /// kernel. It is set once and reported rather than tuned per metric, and the
    /// tests print the worst observed deviation so a regression against it is
    /// visible rather than absorbed.
    const TOLERANCE: f64 = 2e-6;

    /// The kernel shape that shipped before the accumulator was widened, kept
    /// verbatim.
    ///
    /// It is the same arithmetic in the same order over the same eight lanes,
    /// written with an `[f32; 8]` accumulator instead of an `f32x8`. It exists
    /// so the claim that the vector type changed nothing but the instruction
    /// count can be asserted rather than argued, and so the throughput harness
    /// can time the two against each other in one process.
    mod previous {
        use super::super::{reduce, LANES};

        macro_rules! blocked_loop {
            ($a:expr, $b:expr, $x:ident, $y:ident, $term:expr) => {{
                let n = core::cmp::min($a.len(), $b.len());
                let blocks = n / LANES;
                let main = blocks * LANES;
                let head_a = &$a[..main];
                let head_b = &$b[..main];

                let mut acc = [0.0f32; LANES];
                for k in 0..blocks {
                    let block_a: &[f32; LANES] =
                        head_a[k * LANES..(k + 1) * LANES].try_into().unwrap();
                    let block_b: &[f32; LANES] =
                        head_b[k * LANES..(k + 1) * LANES].try_into().unwrap();
                    for i in 0..LANES {
                        let ($x, $y) = (block_a[i], block_b[i]);
                        acc[i] += $term;
                    }
                }

                let mut tail = 0.0f32;
                for j in main..n {
                    let ($x, $y) = ($a[j], $b[j]);
                    tail += $term;
                }

                reduce(acc) + tail
            }};
        }

        #[inline]
        #[allow(clippy::needless_range_loop)]
        pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
            blocked_loop!(a, b, x, y, x * y)
        }

        #[inline]
        #[allow(clippy::needless_range_loop)]
        pub(super) fn l1(a: &[f32], b: &[f32]) -> f32 {
            blocked_loop!(a, b, x, y, (x - y).abs())
        }

        #[inline]
        #[allow(clippy::needless_range_loop)]
        pub(super) fn l2(a: &[f32], b: &[f32]) -> f32 {
            blocked_loop!(a, b, x, y, {
                let d = x - y;
                d * d
            })
            .sqrt()
        }

        #[inline]
        pub(super) fn cosine_normalized(a: &[f32], b: &[f32]) -> f32 {
            let d = 1.0 - dot(a, b);
            if d < 0.0 {
                0.0
            } else {
                d
            }
        }

        /// The previous shape wearing the trait, so it can build a graph.
        #[derive(Default, Copy, Clone, Debug)]
        pub(super) struct PrevCosine;

        impl crate::graph::Distance<f32> for PrevCosine {
            #[inline]
            fn eval(&self, va: &[f32], vb: &[f32]) -> f32 {
                cosine_normalized(va, vb)
            }
        }

        #[derive(Default, Copy, Clone, Debug)]
        pub(super) struct PrevL2;

        impl crate::graph::Distance<f32> for PrevL2 {
            #[inline]
            fn eval(&self, va: &[f32], vb: &[f32]) -> f32 {
                l2(va, vb)
            }
        }

        #[derive(Default, Copy, Clone, Debug)]
        pub(super) struct PrevL1;

        impl crate::graph::Distance<f32> for PrevL1 {
            #[inline]
            fn eval(&self, va: &[f32], vb: &[f32]) -> f32 {
                l1(va, vb)
            }
        }
    }

    /// Every kernel against its `f64` reference, over the dimension grid.
    ///
    /// Unit input throughout, which is what the index holds on the cosine space
    /// and what the measurements use on the other two.
    #[test]
    fn kernels_agree_with_the_f64_reference() {
        let mut r = rng(20260805);
        let mut worst = [0.0f64; 4];

        for dim in DIMS {
            for _ in 0..200 {
                let a = normalize(&random_vector(&mut r, dim));
                let b = normalize(&random_vector(&mut r, dim));

                worst[0] = worst[0].max(absolute(dot(&a, &b), ref_dot(&a, &b)));
                worst[1] = worst[1].max(relative(l1(&a, &b), ref_l1(&a, &b)));
                worst[2] = worst[2].max(relative(l2(&a, &b), ref_l2(&a, &b)));

                let want = (1.0 - ref_dot(&a, &b)).max(0.0);
                worst[3] = worst[3].max(absolute(cosine_normalized(&a, &b), want));
            }
        }

        println!(
            "worst deviation from the f64 reference  dot {:.3e} abs  l1 {:.3e} rel  \
             l2 {:.3e} rel  cosine {:.3e} abs",
            worst[0], worst[1], worst[2], worst[3]
        );
        for (name, w) in ["dot", "l1", "l2", "cosine"].iter().zip(worst) {
            assert!(
                w < TOLERANCE,
                "{name} deviated by {w:.3e}, tolerance {TOLERANCE:.1e}"
            );
        }
    }

    /// L1 and L2 across magnitudes the unit grid does not reach.
    ///
    /// Neither cancels, so the relative error is meaningful over the whole range
    /// and this is where a lane structure that broke on large or tiny inputs
    /// would show.
    ///
    /// The range stops at 1e15 and 1e-15 rather than at the `f32` extremes,
    /// because L2 squares its terms. Past those the squares leave the normal
    /// range and the arithmetic loses precision for a reason that has nothing to
    /// do with the lane structure, in `DistL2` exactly as here.
    #[test]
    fn l1_and_l2_hold_their_accuracy_across_magnitudes() {
        let mut r = rng(616);
        let (mut worst_l1, mut worst_l2) = (0.0f64, 0.0f64);

        for scale in [1.0e-15f32, 1.0e-6, 1.0, 1.0e6, 1.0e15] {
            for dim in DIMS {
                for _ in 0..50 {
                    let a: Vec<f32> = random_vector(&mut r, dim)
                        .iter()
                        .map(|x| x * scale)
                        .collect();
                    let b: Vec<f32> = random_vector(&mut r, dim)
                        .iter()
                        .map(|x| x * scale)
                        .collect();
                    worst_l1 = worst_l1.max(relative(l1(&a, &b), ref_l1(&a, &b)));
                    worst_l2 = worst_l2.max(relative(l2(&a, &b), ref_l2(&a, &b)));
                }
            }
        }

        println!(
            "worst relative deviation across magnitudes  l1 {worst_l1:.3e}  l2 {worst_l2:.3e}"
        );
        assert!(worst_l1 < TOLERANCE, "l1 deviated by {worst_l1:.3e}");
        assert!(worst_l2 < TOLERANCE, "l2 deviated by {worst_l2:.3e}");
    }

    /// The edge cases the brief names, one assertion each.
    #[test]
    fn edge_cases() {
        // Zero vectors. L1 and L2 are zero, dot is zero, and cosine is one
        // rather than the zero the implementation this replaced returned. That
        // is the departure the documentation on `cosine_normalized` records.
        for dim in DIMS {
            let z = vec![0.0f32; dim];
            assert_eq!(l1(&z, &z), 0.0);
            assert_eq!(l2(&z, &z), 0.0);
            assert_eq!(dot(&z, &z), 0.0);
            assert_eq!(cosine_normalized(&z, &z), 1.0);
        }

        // A zero vector against a unit vector is orthogonal, not identical.
        let mut unit = vec![0.0f32; 768];
        unit[3] = 1.0;
        let zero = vec![0.0f32; 768];
        assert_eq!(cosine_normalized(&zero, &unit), 1.0);

        // One non-zero element, at a position past the first block so the tail
        // and the block path both carry it.
        for dim in [1usize, 8, 9, 768] {
            let mut a = vec![0.0f32; dim];
            let mut b = vec![0.0f32; dim];
            a[dim - 1] = 3.0;
            b[dim - 1] = 4.0;
            assert_eq!(dot(&a, &b), 12.0);
            assert_eq!(l1(&a, &b), 1.0);
            assert_eq!(l2(&a, &b), 1.0);
        }

        // Identical unit vectors give exactly zero after the clamp rather than
        // a small negative number.
        let mut r = rng(99);
        for dim in DIMS {
            let v = normalize(&random_vector(&mut r, dim));
            let d = cosine_normalized(&v, &v);
            assert!((0.0..=1e-6).contains(&d), "self distance {d} at dim {dim}");
            assert_eq!(l2(&v, &v), 0.0);
            assert_eq!(l1(&v, &v), 0.0);
        }

        // Very large and very small magnitudes, checked against the `f64`
        // reference rather than against a hand computed constant, so the
        // assertion is about the kernel and not about where `f32` overflows.
        // The large pair is chosen to keep the squares inside `f32` range, since
        // `DistL2` overflows there too and this is a kernel replacement rather
        // than a range extension.
        for (lo, hi) in [(1.0e15f32, 2.0e15f32), (1.0e-15, 2.0e-15)] {
            let a = vec![lo; 768];
            let b = vec![hi; 768];
            assert!(l1(&a, &b).is_finite() && l1(&a, &b) > 0.0);
            assert!(l2(&a, &b).is_finite() && l2(&a, &b) > 0.0);
            assert!(relative(l1(&a, &b), ref_l1(&a, &b)) < TOLERANCE);
            assert!(relative(l2(&a, &b), ref_l2(&a, &b)) < TOLERANCE);
        }

        // Small enough that every product underflows to zero, which is what
        // `f32` does anywhere and not something the lane structure introduces.
        let tiny = vec![1.0e-30f32; 768];
        assert_eq!(dot(&tiny, &tiny), 0.0);

        // Dimensions that are not multiples of the block width are covered by
        // the grid above, and this pins the one that has no block at all.
        assert_eq!(dot(&[2.0, 3.0, 4.0], &[5.0, 6.0, 7.0]), 56.0);
        assert_eq!(l1(&[2.0, 3.0, 4.0], &[5.0, 6.0, 7.0]), 9.0);
    }

    /// What a non-finite component does if one reaches a kernel.
    ///
    /// `add` and `search` both reject non-finite input, so this documents an
    /// unreachable path rather than a supported one. It propagates, which is
    /// what keeps a NaN from being reported as distance zero.
    #[test]
    fn non_finite_input_propagates() {
        let mut a = vec![0.1f32; 768];
        let b = vec![0.1f32; 768];

        a[0] = f32::NAN;
        assert!(dot(&a, &b).is_nan());
        assert!(l1(&a, &b).is_nan());
        assert!(l2(&a, &b).is_nan());
        assert!(cosine_normalized(&a, &b).is_nan());
        assert!(DotDist {}.eval(&a, &b).is_nan());

        // The same in the tail rather than in a block.
        let mut t = vec![0.1f32; 3];
        let u = vec![0.1f32; 3];
        t[2] = f32::NAN;
        assert!(dot(&t, &u).is_nan());
        assert!(cosine_normalized(&t, &u).is_nan());

        // Infinity gives infinity for the magnitude metrics, and the cosine
        // clamp keeps a negative infinity from becoming zero.
        a[0] = f32::INFINITY;
        assert_eq!(l1(&a, &b), f32::INFINITY);
        assert_eq!(l2(&a, &b), f32::INFINITY);
        assert_eq!(cosine_normalized(&a, &b), 0.0);
    }

    /// The vector accumulator against the array accumulator, bit for bit.
    ///
    /// This is the assertion the widened accumulator rests on. Widening the
    /// accumulator from four lanes of a register to eight was a change of
    /// instruction selection and not of arithmetic, so every kernel must return
    /// the identical `f32`, not a close one. Compared as bit patterns rather
    /// than by value, so a signed zero or a NaN payload would show.
    ///
    /// Magnitudes are swept as well as dimensions, because a packed rounding
    /// that differed from a scalar one would show at the ends of the range
    /// rather than in the middle.
    #[test]
    fn kernels_match_the_previous_shape_bit_for_bit() {
        let mut r = rng(70_70_70);
        let mut compared = 0usize;

        for scale in [1.0e-15f32, 1.0e-6, 1.0, 1.0e6, 1.0e15] {
            for dim in DIMS {
                for _ in 0..100 {
                    let a: Vec<f32> = random_vector(&mut r, dim)
                        .iter()
                        .map(|x| x * scale)
                        .collect();
                    let b: Vec<f32> = random_vector(&mut r, dim)
                        .iter()
                        .map(|x| x * scale)
                        .collect();
                    let (na, nb) = (normalize(&a), normalize(&b));

                    for (name, got, want) in [
                        ("dot", dot(&a, &b), previous::dot(&a, &b)),
                        ("l1", l1(&a, &b), previous::l1(&a, &b)),
                        ("l2", l2(&a, &b), previous::l2(&a, &b)),
                        (
                            "cosine",
                            cosine_normalized(&na, &nb),
                            previous::cosine_normalized(&na, &nb),
                        ),
                    ] {
                        compared += 1;
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "{name} at dim {dim} scale {scale:e} returned {got:e} \
                             where the previous shape returned {want:e}"
                        );
                    }
                }
            }
        }

        // Zeros, a lone non-zero, and the non-finite cases the kernels can see.
        for dim in DIMS {
            let z = vec![0.0f32; dim];
            let mut one = vec![0.0f32; dim];
            one[dim - 1] = 3.0;
            let mut nan = vec![0.1f32; dim];
            nan[0] = f32::NAN;
            let mut inf = vec![0.1f32; dim];
            inf[0] = f32::INFINITY;
            let ones = vec![0.1f32; dim];

            for (u, v) in [(&z, &z), (&one, &z), (&nan, &ones), (&inf, &ones)] {
                compared += 4;
                assert_eq!(dot(u, v).to_bits(), previous::dot(u, v).to_bits());
                assert_eq!(l1(u, v).to_bits(), previous::l1(u, v).to_bits());
                assert_eq!(l2(u, v).to_bits(), previous::l2(u, v).to_bits());
                assert_eq!(
                    cosine_normalized(u, v).to_bits(),
                    previous::cosine_normalized(u, v).to_bits()
                );
            }
        }

        println!("bit identity against the previous shape  compared {compared}  differing 0");
    }

    /// Near ties, judged against the truth rather than against each other.
    ///
    /// The pass above asks whether the two implementations agree, and on
    /// independently drawn candidates they always do. This pass builds the hard
    /// case deliberately, with `c` a one component perturbation of `b`, so the
    /// two candidates sit a few parts per million apart. There, asking whether
    /// the two agree is the wrong question. Two implementations of different
    /// precision will disagree on pairs that neither can resolve, and the
    /// disagreement says nothing about which of them is right.
    ///
    /// The question that decides adoption is whether either implementation
    /// orders a pair **wrongly**, meaning against the `f64` reference over the
    /// same inputs. A wrong order is excusable only inside the error bars. Two
    /// values each carrying an absolute error of at most `TOLERANCE` can swap
    /// only when the true gap between them is under twice that, so what is
    /// asserted is that no misordering happens outside it.
    ///
    /// This replaced a straight agreement assertion, which failed at 2 of 8,000.
    /// Both cases were inside the error bars and in neither was either
    /// implementation wrong, which the counters below now show rather than
    /// assume.
    #[test]
    fn near_ties_are_never_ordered_wrongly() {
        let mut r = rng(505);
        let (mut compared, mut ties) = (0usize, 0usize);
        let (mut new_vs_old, mut new_wrong, mut old_wrong) = (0usize, 0usize, 0usize);
        let (mut worst_new_gap, mut worst_old_gap) = (0.0f64, 0.0f64);

        for dim in [128usize, 768] {
            for _ in 0..4000 {
                let q = normalize(&random_vector(&mut r, dim));
                let b = normalize(&random_vector(&mut r, dim));

                // Nudge one component, so the two candidates sit a few parts per
                // million apart and any disagreement in the last bits shows.
                let mut c = b.clone();
                c[dim / 2] += 1e-5;
                let c = normalize(&c);

                // The truth, computed in `f64` over the same `f32` inputs, so
                // the only thing being judged is the summation.
                let (true_b, true_c) = (1.0 - ref_dot(&q, &b), 1.0 - ref_dot(&q, &c));
                let gap = (true_b - true_c).abs();

                let (new_b, new_c) = (cosine_normalized(&q, &b), cosine_normalized(&q, &c));
                let (old_b, old_c) = (
                    previous::cosine_normalized(&q, &b),
                    previous::cosine_normalized(&q, &c),
                );

                compared += 1;
                if true_b == true_c {
                    ties += 1;
                    continue;
                }
                let closer_is_b = true_b < true_c;

                if new_b != new_c && (new_b < new_c) != closer_is_b {
                    new_wrong += 1;
                    worst_new_gap = worst_new_gap.max(gap);
                }
                if old_b != old_c && (old_b < old_c) != closer_is_b {
                    old_wrong += 1;
                    worst_old_gap = worst_old_gap.max(gap);
                }
                if new_b != new_c && old_b != old_c && (new_b < new_c) != (old_b < old_c) {
                    new_vs_old += 1;
                }
            }
        }

        println!(
            "near ties  compared {compared}  exact ties {ties}  new against old {new_vs_old}  \
             new wrong {new_wrong} worst gap {worst_new_gap:.3e}  \
             old wrong {old_wrong} worst gap {worst_old_gap:.3e}"
        );

        // Two values each accurate to `TOLERANCE` can swap only inside twice it.
        let bar = 2.0 * TOLERANCE;
        assert!(
            worst_new_gap < bar,
            "the new cosine misordered a pair whose true distances differ by \
             {worst_new_gap:.3e}, which is outside the {bar:.1e} error bar"
        );
        assert!(
            worst_old_gap < bar,
            "the old cosine misordered a pair whose true distances differ by \
             {worst_old_gap:.3e}, which is outside the {bar:.1e} error bar"
        );
    }

    /// How close two vectors can be before the cosine distance stops separating
    /// them from each other.
    ///
    /// `1 - dot` cancels as the dot product approaches one, so the difference it
    /// returns is quantised to one `f32` step either side of one, which is about
    /// 1.2e-7. Below that the value is accumulation noise rather than a
    /// measurement of the pair. That is a consequence of the two things the
    /// metric is built on, being `f32` arithmetic and the reduction to one minus
    /// the dot product, and it cannot be removed while keeping both.
    ///
    /// The two implementations fail differently rather than one being better.
    /// Sweeping a perturbation down through the floor, the new one returns a
    /// non-zero value every time and the smallest is one step, while the old one
    /// reaches 4e-9 and then returns exact zero for the five smallest
    /// perturbations, because its `f64` ratio rounds to one. So the old one
    /// reports nothing where the new one reports noise.
    ///
    /// Neither is better at the thing that matters. The near tie pass above
    /// measures ordering directly, and there the old implementation misorders as
    /// many pairs as the new one and does so at a larger true gap, because it
    /// returns `f32` whatever precision went into producing it.
    ///
    /// Summing squared differences and halving would resolve further, since
    /// `||a - b||^2 = 2 - 2 * dot` on unit vectors and that form does not cancel.
    /// It costs about one and a half times the arithmetic and is the change to
    /// make if a caller ever needs to rank near duplicates against each other.
    #[test]
    fn the_cosine_resolution_floor_is_one_f32_step_at_one() {
        let mut r = rng(8080);
        let base = normalize(&random_vector(&mut r, 768));

        let (mut new_floor, mut old_floor) = (f64::INFINITY, f64::INFINITY);
        let (mut new_zeros, mut old_zeros) = (0usize, 0usize);

        // Walk a perturbation down through the floor and record where each
        // implementation stops separating the pair from itself.
        for exponent in 1..=9 {
            let eps = 10f32.powi(-exponent);
            let mut near = base.clone();
            near[17] += eps;
            let near = normalize(&near);

            let new_d = cosine_normalized(&base, &near) as f64;
            let old_d = previous::cosine_normalized(&base, &near) as f64;

            if new_d > 0.0 {
                new_floor = new_floor.min(new_d);
            } else {
                new_zeros += 1;
            }
            if old_d > 0.0 {
                old_floor = old_floor.min(old_d);
            } else {
                old_zeros += 1;
            }
        }

        println!(
            "cosine resolution  new smallest non zero {new_floor:.3e} with {new_zeros} collapsed  \
             old smallest non zero {old_floor:.3e} with {old_zeros} collapsed"
        );

        // One `f32` step at one is 1.192e-7. Allow two, since the accumulated
        // dot product does not land on the step boundary exactly.
        let two_steps = 2.0 * (f32::EPSILON as f64);
        assert!(
            new_floor <= two_steps,
            "the new cosine resolved no finer than {new_floor:.3e}, worse than the \
             {two_steps:.3e} the representation allows"
        );
    }

    /// Build one graph per distance on identical data and count the difference.
    ///
    /// Returns the number of nodes whose adjacency differs, the number of edges
    /// that differ, the total edge count, and the number of the sampled queries
    /// that returned a different result list.
    fn compare_graphs<A, B>(
        old_dist: A,
        new_dist: B,
        data: &[Vec<f32>],
    ) -> (usize, usize, usize, usize)
    where
        A: Distance<f32> + Send + Sync,
        B: Distance<f32> + Send + Sync,
    {
        let n = data.len();
        let old = TestGraph::build(16, 200, data, old_dist);
        let new = TestGraph::build(16, 200, data, new_dist);

        let (old_adj, new_adj) = (old.adjacency(), new.adjacency());
        let (mut differing_nodes, mut differing_edges, mut total_edges) = (0usize, 0usize, 0usize);

        for id in 0..n {
            let (o, p) = (&old_adj[id], &new_adj[id]);
            let mut node_differs = false;
            for layer in 0..o.len().max(p.len()) {
                let empty = Vec::new();
                let (mut os, mut ns) = (
                    o.get(layer).unwrap_or(&empty).clone(),
                    p.get(layer).unwrap_or(&empty).clone(),
                );
                total_edges += os.len();
                os.sort_unstable();
                ns.sort_unstable();
                if os != ns {
                    node_differs = true;
                    differing_edges += os.iter().filter(|e| !ns.contains(e)).count();
                }
            }
            if node_differs {
                differing_nodes += 1;
            }
        }

        let differing_queries = data
            .iter()
            .take(200)
            .filter(|q| {
                let a: Vec<usize> = old.page(q, 10, 100).iter().map(|&(id, _)| id).collect();
                let b: Vec<usize> = new.page(q, 10, 100).iter().map(|&(id, _)| id).collect();
                a != b
            })
            .count();

        (
            differing_nodes,
            differing_edges,
            total_edges,
            differing_queries,
        )
    }

    /// The vector accumulator and the array accumulator build the same graph.
    ///
    /// Bit identity already implies this, since a comparison cannot separate two
    /// identical values. It is measured rather than inferred because the graph
    /// is what the change is actually risking, and a zero here is the statement
    /// that matters. All three spaces, since L1 and L2 are the two whose
    /// summation order moved and so the two with anything to lose.
    #[test]
    fn the_two_accumulator_shapes_build_the_same_graph() {
        const N: usize = 3000;
        const DIM: usize = 64;

        let mut r = rng(2718);
        let data: Vec<Vec<f32>> = (0..N)
            .map(|_| normalize(&random_vector(&mut r, DIM)))
            .collect();

        for (name, (nodes, edges, total, queries)) in [
            (
                "cosine",
                compare_graphs(previous::PrevCosine {}, CosineDist {}, &data),
            ),
            ("l2", compare_graphs(previous::PrevL2 {}, L2Dist {}, &data)),
            ("l1", compare_graphs(previous::PrevL1 {}, L1Dist {}, &data)),
        ] {
            println!(
                "graph comparison against the previous shape {name}  nodes {N}  edges {total}  \
                 differing nodes {nodes}  differing edges {edges}  \
                 differing queries {queries} of 200"
            );
            assert_eq!(nodes, 0, "{name}: {nodes} of {N} nodes differ");
            assert_eq!(edges, 0, "{name}: {edges} of {total} edges differ");
            assert_eq!(queries, 0, "{name}: {queries} of 200 queries differ");
        }
    }

    /// Ordering equivalence against the previous shape, counted rather than
    /// assumed.
    ///
    /// Put to the shape this one replaced. Near ties are built deliberately,
    /// by perturbing one component
    /// of the second candidate, because that is where a last bit difference
    /// would decide an order if there were one to find.
    #[test]
    fn ordering_matches_the_previous_shape() {
        let mut r = rng(7070);
        let (mut compared, mut ties, mut disagreed) = (0usize, 0usize, 0usize);

        for dim in [8usize, 128, 768, 1536] {
            for _ in 0..2000 {
                let q = normalize(&random_vector(&mut r, dim));
                let b = normalize(&random_vector(&mut r, dim));

                // Half the triples are independent draws and half are near
                // ties, so both the easy and the hard case are counted.
                let c = if compared % 2 == 0 {
                    normalize(&random_vector(&mut r, dim))
                } else {
                    let mut c = b.clone();
                    c[dim / 2] += 1e-5;
                    normalize(&c)
                };

                for (new_qb, new_qc, old_qb, old_qc) in [
                    (
                        cosine_normalized(&q, &b),
                        cosine_normalized(&q, &c),
                        previous::cosine_normalized(&q, &b),
                        previous::cosine_normalized(&q, &c),
                    ),
                    (
                        l2(&q, &b),
                        l2(&q, &c),
                        previous::l2(&q, &b),
                        previous::l2(&q, &c),
                    ),
                    (
                        l1(&q, &b),
                        l1(&q, &c),
                        previous::l1(&q, &b),
                        previous::l1(&q, &c),
                    ),
                ] {
                    compared += 1;
                    if new_qb == new_qc || old_qb == old_qc {
                        ties += 1;
                        continue;
                    }
                    if (new_qb < new_qc) != (old_qb < old_qc) {
                        disagreed += 1;
                    }
                }
            }
        }

        println!(
            "ordering against the previous shape  compared {compared}  ties {ties}  \
             disagreed {disagreed}"
        );
        assert_eq!(disagreed, 0, "{disagreed} of {compared} pairs reordered");
    }

    /// The two dispatch paths, reachable by name rather than through the
    /// public kernels, so a test can put the same input to both.
    ///
    /// Every `avx_` function here is called only after
    /// `feature::avx_detected()` has returned true, which is the same check the
    /// public kernels make.
    #[cfg(target_arch = "x86_64")]
    mod paths {
        use super::super::{
            dot_avx, dot_baseline, l1_avx, l1_baseline, l2_squared_avx, l2_squared_baseline,
        };

        pub(super) fn base_dot(a: &[f32], b: &[f32]) -> f32 {
            dot_baseline(a, b)
        }

        pub(super) fn avx_dot(a: &[f32], b: &[f32]) -> f32 {
            unsafe { dot_avx(a, b) }
        }

        pub(super) fn base_l1(a: &[f32], b: &[f32]) -> f32 {
            l1_baseline(a, b)
        }

        pub(super) fn avx_l1(a: &[f32], b: &[f32]) -> f32 {
            unsafe { l1_avx(a, b) }
        }

        pub(super) fn base_l2(a: &[f32], b: &[f32]) -> f32 {
            l2_squared_baseline(a, b).sqrt()
        }

        pub(super) fn avx_l2(a: &[f32], b: &[f32]) -> f32 {
            unsafe { l2_squared_avx(a, b) }.sqrt()
        }

        pub(super) fn base_cosine(a: &[f32], b: &[f32]) -> f32 {
            let d = 1.0 - base_dot(a, b);
            if d < 0.0 {
                0.0
            } else {
                d
            }
        }

        pub(super) fn avx_cosine(a: &[f32], b: &[f32]) -> f32 {
            let d = 1.0 - avx_dot(a, b);
            if d < 0.0 {
                0.0
            } else {
                d
            }
        }

        macro_rules! wear_the_trait {
            ($name:ident, $f:path) => {
                #[derive(Default, Copy, Clone, Debug)]
                pub(super) struct $name;

                impl crate::graph::Distance<f32> for $name {
                    #[inline]
                    fn eval(&self, va: &[f32], vb: &[f32]) -> f32 {
                        $f(va, vb)
                    }
                }
            };
        }

        wear_the_trait!(BaseCosine, base_cosine);
        wear_the_trait!(AvxCosine, avx_cosine);
        wear_the_trait!(BaseL2, base_l2);
        wear_the_trait!(AvxL2, avx_l2);
        wear_the_trait!(BaseL1, base_l1);
        wear_the_trait!(AvxL1, avx_l1);
    }

    /// Whether the second path exists on the processor running the tests,
    /// printed once so an absent feature reads as a skip rather than a pass.
    #[cfg(target_arch = "x86_64")]
    fn avx_or_skip(test: &str) -> bool {
        if feature::avx_detected() {
            return true;
        }
        println!(
            "{test}  avx absent on this processor, so every kernel takes the baseline \
             and there is no second path to compare  compared 0"
        );
        false
    }

    /// The correctness bar for the run time dispatch.
    ///
    /// The two paths are the same arithmetic over the same eight lanes in the
    /// same order, one in a pair of SSE registers and one in a single AVX
    /// register, so every kernel must return the identical `f32` and not a
    /// close one. Compared as bit patterns, so a signed zero or a NaN payload
    /// would show.
    ///
    /// The grid is the one the previous kernel change used, being several
    /// dimensions including shapes that are not a multiple of the block width,
    /// several magnitudes, zero vectors, a lone non-zero element and non-finite
    /// input.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_two_paths_are_bit_identical() {
        if !avx_or_skip("dispatch bit identity") {
            return;
        }
        let mut r = rng(75_75_75);
        let (mut compared, mut differing) = (0usize, 0usize);
        // The first disagreement, kept rather than raised where it is found, so
        // the count covers the whole grid and the report is a count and an
        // example rather than a stack trace at the first cell.
        let mut first: Option<String> = None;

        for scale in [1.0e-15f32, 1.0e-6, 1.0, 1.0e6, 1.0e15] {
            for dim in DIMS {
                for _ in 0..100 {
                    let a: Vec<f32> = random_vector(&mut r, dim)
                        .iter()
                        .map(|x| x * scale)
                        .collect();
                    let b: Vec<f32> = random_vector(&mut r, dim)
                        .iter()
                        .map(|x| x * scale)
                        .collect();
                    let (na, nb) = (normalize(&a), normalize(&b));

                    for (name, base, avx) in [
                        ("dot", paths::base_dot(&a, &b), paths::avx_dot(&a, &b)),
                        ("l1", paths::base_l1(&a, &b), paths::avx_l1(&a, &b)),
                        ("l2", paths::base_l2(&a, &b), paths::avx_l2(&a, &b)),
                        (
                            "cosine",
                            paths::base_cosine(&na, &nb),
                            paths::avx_cosine(&na, &nb),
                        ),
                    ] {
                        compared += 1;
                        if base.to_bits() != avx.to_bits() {
                            differing += 1;
                            first.get_or_insert_with(|| {
                                format!(
                                    "{name} at dim {dim} scale {scale:e} returned {avx:e} on \
                                     the avx path where the baseline returned {base:e}"
                                )
                            });
                        }
                    }
                }
            }
        }

        for dim in DIMS {
            let z = vec![0.0f32; dim];
            let mut one = vec![0.0f32; dim];
            one[dim - 1] = 3.0;
            let mut nan = vec![0.1f32; dim];
            nan[0] = f32::NAN;
            let mut inf = vec![0.1f32; dim];
            inf[0] = f32::INFINITY;
            let ones = vec![0.1f32; dim];

            for (u, v) in [(&z, &z), (&one, &z), (&nan, &ones), (&inf, &ones)] {
                for (base, avx) in [
                    (paths::base_dot(u, v), paths::avx_dot(u, v)),
                    (paths::base_l1(u, v), paths::avx_l1(u, v)),
                    (paths::base_l2(u, v), paths::avx_l2(u, v)),
                    (paths::base_cosine(u, v), paths::avx_cosine(u, v)),
                ] {
                    compared += 1;
                    if base.to_bits() != avx.to_bits() {
                        differing += 1;
                        first.get_or_insert_with(|| {
                            format!("an edge case at dim {dim} returned {avx:e} against {base:e}")
                        });
                    }
                }
            }
        }

        println!("dispatch bit identity  compared {compared}  differing {differing}");
        assert_eq!(
            differing,
            0,
            "{differing} of {compared} results differ, the first being {}",
            first.unwrap_or_default()
        );
    }

    /// Ordering equivalence between the paths, counted rather than inferred
    /// from bit identity.
    ///
    /// Bit identity already implies it, since a comparison cannot separate two
    /// identical values. It is measured because the order is what the graph
    /// reads, and half the triples are deliberate near ties, built by
    /// perturbing one component of the second candidate, because that is where
    /// a last bit difference would decide an order if there were one to find.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn ordering_matches_between_the_paths() {
        if !avx_or_skip("dispatch ordering") {
            return;
        }
        let mut r = rng(7575);
        let (mut compared, mut ties, mut disagreed) = (0usize, 0usize, 0usize);

        for dim in [8usize, 128, 768, 1536] {
            for _ in 0..2000 {
                let q = normalize(&random_vector(&mut r, dim));
                let b = normalize(&random_vector(&mut r, dim));
                let c = if compared % 2 == 0 {
                    normalize(&random_vector(&mut r, dim))
                } else {
                    let mut c = b.clone();
                    c[dim / 2] += 1e-5;
                    normalize(&c)
                };

                for (base_qb, base_qc, avx_qb, avx_qc) in [
                    (
                        paths::base_cosine(&q, &b),
                        paths::base_cosine(&q, &c),
                        paths::avx_cosine(&q, &b),
                        paths::avx_cosine(&q, &c),
                    ),
                    (
                        paths::base_l2(&q, &b),
                        paths::base_l2(&q, &c),
                        paths::avx_l2(&q, &b),
                        paths::avx_l2(&q, &c),
                    ),
                    (
                        paths::base_l1(&q, &b),
                        paths::base_l1(&q, &c),
                        paths::avx_l1(&q, &b),
                        paths::avx_l1(&q, &c),
                    ),
                ] {
                    compared += 1;
                    if base_qb == base_qc || avx_qb == avx_qc {
                        ties += 1;
                        continue;
                    }
                    if (base_qb < base_qc) != (avx_qb < avx_qc) {
                        disagreed += 1;
                    }
                }
            }
        }

        println!("dispatch ordering  compared {compared}  ties {ties}  disagreed {disagreed}");
        assert_eq!(disagreed, 0, "{disagreed} of {compared} triples reordered");
    }

    /// Two graphs on identical data, one distance path each.
    ///
    /// The end to end statement. The level assignment is seeded through
    /// `DEFAULT_LEVEL_SEED`, insertion is sequential, and the only thing that
    /// differs between the two builds is which of the two kernels computed
    /// every distance. All three spaces, since L1 and L2 are the two whose
    /// values move in the last bits and so the two with anything to lose.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_two_paths_build_the_same_graph() {
        if !avx_or_skip("dispatch graph") {
            return;
        }
        const N: usize = 3000;
        const DIM: usize = 64;

        let mut r = rng(2718);
        let data: Vec<Vec<f32>> = (0..N)
            .map(|_| normalize(&random_vector(&mut r, DIM)))
            .collect();

        for (name, (nodes, edges, total, queries)) in [
            (
                "cosine",
                compare_graphs(paths::BaseCosine {}, paths::AvxCosine {}, &data),
            ),
            (
                "l2",
                compare_graphs(paths::BaseL2 {}, paths::AvxL2 {}, &data),
            ),
            (
                "l1",
                compare_graphs(paths::BaseL1 {}, paths::AvxL1 {}, &data),
            ),
        ] {
            println!(
                "dispatch graph {name}  nodes {N}  edges {total}  differing nodes {nodes}  \
                 differing edges {edges}  differing queries {queries} of 200"
            );
            assert_eq!(nodes, 0, "{name}: {nodes} of {N} nodes differ");
            assert_eq!(edges, 0, "{name}: {edges} of {total} edges differ");
            assert_eq!(queries, 0, "{name}: {queries} of 200 pages differ");
        }
    }

    /// The search page itself, in ids and in score bits.
    ///
    /// `compare_graphs` counts pages whose id list differs and stops there. A
    /// score is returned to the caller as well, so this compares the whole hit,
    /// over a query set larger than the 200 that pass counts.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_two_paths_return_the_same_page() {
        if !avx_or_skip("dispatch page") {
            return;
        }
        const N: usize = 3000;
        const DIM: usize = 64;
        const QUERIES: usize = 250;

        let mut r = rng(2718);
        let data: Vec<Vec<f32>> = (0..N)
            .map(|_| normalize(&random_vector(&mut r, DIM)))
            .collect();
        let mut q = rng(999);
        let queries: Vec<Vec<f32>> = (0..QUERIES)
            .map(|_| normalize(&random_vector(&mut q, DIM)))
            .collect();

        let base = TestGraph::build(16, 200, &data, paths::BaseCosine {});
        let avx = TestGraph::build(16, 200, &data, paths::AvxCosine {});

        let (mut compared, mut differing_ids, mut differing_scores) = (0usize, 0usize, 0usize);
        for query in &queries {
            let a = base.page(query, 10, 100);
            let b = avx.page(query, 10, 100);
            compared += 1;
            if a.iter().map(|&(id, _)| id).ne(b.iter().map(|&(id, _)| id)) {
                differing_ids += 1;
            }
            if a.iter()
                .map(|&(_, d)| d.to_bits())
                .ne(b.iter().map(|&(_, d)| d.to_bits()))
            {
                differing_scores += 1;
            }
        }

        println!(
            "dispatch page  queries {compared}  differing ids {differing_ids}  \
             differing score bits {differing_scores}"
        );
        assert_eq!(differing_ids, 0);
        assert_eq!(differing_scores, 0);
    }

    /// Nanoseconds per call, baseline against the dispatched path.
    ///
    /// Ignored by default because it is a timing harness rather than an
    /// assertion. Run it with
    /// `cargo test --release --locked distance::tests::throughput -- --ignored --nocapture`.
    ///
    /// The third column is the public kernel, which on a processor with AVX is
    /// the second path reached through the dispatch, so the difference between
    /// the second and third columns carries the cost of the feature check as
    /// well as the gain from the wider register.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "timing harness, run with --ignored --nocapture on a release build"]
    fn throughput_baseline_against_avx() {
        use std::hint::black_box;
        use std::time::Instant;

        const PAIRS: usize = 128;
        const REPEATS: usize = 4000;
        const ROUNDS: usize = 5;

        println!(
            "\navx detected {}\n\ndim  metric  baseline ns  avx ns  dispatched ns  \
             avx over baseline  spread",
            feature::avx_detected()
        );

        fn time<F: Fn(&[f32], &[f32]) -> f32>(
            a: &[Vec<f32>],
            b: &[Vec<f32>],
            calls: f64,
            f: F,
        ) -> f64 {
            for i in 0..a.len() {
                black_box(f(black_box(&a[i]), black_box(&b[i])));
            }
            let t = Instant::now();
            for _ in 0..REPEATS {
                for i in 0..a.len() {
                    black_box(f(black_box(&a[i]), black_box(&b[i])));
                }
            }
            t.elapsed().as_secs_f64() * 1e9 / calls
        }

        for dim in [128usize, 768, 1536] {
            let mut r = rng(555);
            let a: Vec<Vec<f32>> = (0..PAIRS)
                .map(|_| normalize(&random_vector(&mut r, dim)))
                .collect();
            let b: Vec<Vec<f32>> = (0..PAIRS)
                .map(|_| normalize(&random_vector(&mut r, dim)))
                .collect();
            let calls = (PAIRS * REPEATS) as f64;

            for metric in ["cosine", "l2", "l1", "dot"] {
                let mut cells: Vec<[f64; 3]> = Vec::with_capacity(ROUNDS);
                for _ in 0..ROUNDS {
                    cells.push(match metric {
                        "cosine" => [
                            time(&a, &b, calls, paths::base_cosine),
                            time(&a, &b, calls, paths::avx_cosine),
                            time(&a, &b, calls, cosine_normalized),
                        ],
                        "l2" => [
                            time(&a, &b, calls, paths::base_l2),
                            time(&a, &b, calls, paths::avx_l2),
                            time(&a, &b, calls, l2),
                        ],
                        "l1" => [
                            time(&a, &b, calls, paths::base_l1),
                            time(&a, &b, calls, paths::avx_l1),
                            time(&a, &b, calls, l1),
                        ],
                        // The third column is `DotDist::eval` rather than `dot`
                        // itself, so it is the whole of what a dot index pays
                        // per comparison and is comparable with the other three
                        // rows. The subtraction is the only difference.
                        _ => [
                            time(&a, &b, calls, paths::base_dot),
                            time(&a, &b, calls, paths::avx_dot),
                            time(&a, &b, calls, |x: &[f32], y: &[f32]| DotDist {}.eval(x, y)),
                        ],
                    });
                }
                // The median of the rounds, with the full spread beside it, so
                // a single noisy round neither sets the figure nor hides.
                let pick = |slot: usize| {
                    let mut v: Vec<f64> = cells.iter().map(|c| c[slot]).collect();
                    v.sort_by(|x, y| x.total_cmp(y));
                    (v[ROUNDS / 2], v[0], v[ROUNDS - 1])
                };
                let (base, base_lo, base_hi) = pick(0);
                let (avx, avx_lo, avx_hi) = pick(1);
                let (disp, disp_lo, disp_hi) = pick(2);
                println!(
                    "{dim:5}  {metric:6}  {base:10.2}  {avx:6.2}  {disp:12.2}  \
                     {:16.2}  base {base_lo:.2}-{base_hi:.2} avx {avx_lo:.2}-{avx_hi:.2} \
                     dispatched {disp_lo:.2}-{disp_hi:.2}",
                    base / avx
                );
            }
        }
    }

    /// What the wider register is worth once a graph is around it.
    ///
    /// Ignored by default, for the same reason the kernel harness is. Run it
    /// with
    /// `cargo test --release --locked distance::tests::build_and_search -- --ignored --nocapture`.
    ///
    /// A build is dominated by the neighbour selection and a search by the
    /// pointer chasing through the layers, and the distance is one term inside
    /// both. This is the figure that says how much of a kernel gain survives
    /// that, measured over whole rounds so the spread between rounds is
    /// visible beside the median rather than hidden by it.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "timing harness, run with --ignored --nocapture on a release build"]
    fn build_and_search_baseline_against_avx() {
        use std::hint::black_box;
        use std::time::Instant;

        const N: usize = 8000;
        const DIM: usize = 768;
        const QUERIES: usize = 500;
        const ROUNDS: usize = 3;

        let mut r = rng(4242);
        let data: Vec<Vec<f32>> = (0..N)
            .map(|_| normalize(&random_vector(&mut r, DIM)))
            .collect();
        let queries: Vec<Vec<f32>> = (0..QUERIES)
            .map(|_| normalize(&random_vector(&mut r, DIM)))
            .collect();

        fn round<D>(dist: D, data: &[Vec<f32>], queries: &[Vec<f32>]) -> (f64, f64)
        where
            D: Distance<f32> + Send + Sync + Clone,
        {
            let t = Instant::now();
            let graph = TestGraph::build(16, 200, data, dist);
            let build = t.elapsed().as_secs_f64();

            for q in queries.iter().take(25) {
                black_box(graph.page(q, 10, 100));
            }
            let t = Instant::now();
            for q in queries {
                black_box(graph.page(q, 10, 100));
            }
            let search = t.elapsed().as_secs_f64() * 1e3 / queries.len() as f64;
            (build, search)
        }

        println!(
            "\navx detected {}\nrecords {N}  dim {DIM}  queries {QUERIES}  rounds {ROUNDS}\n\n\
             path      build s (median, range)        search ms (median, range)",
            feature::avx_detected()
        );

        let mut cells: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(ROUNDS);
        for _ in 0..ROUNDS {
            let (bb, bs) = round(paths::BaseCosine {}, &data, &queries);
            let (ab, asr) = round(paths::AvxCosine {}, &data, &queries);
            cells.push((bb, bs, ab, asr));
        }

        let pick = |f: fn(&(f64, f64, f64, f64)) -> f64| {
            let mut v: Vec<f64> = cells.iter().map(f).collect();
            v.sort_by(|a, b| a.total_cmp(b));
            (v[ROUNDS / 2], v[0], v[ROUNDS - 1])
        };
        let (bb, bb_lo, bb_hi) = pick(|c| c.0);
        let (bs, bs_lo, bs_hi) = pick(|c| c.1);
        let (ab, ab_lo, ab_hi) = pick(|c| c.2);
        let (asr, as_lo, as_hi) = pick(|c| c.3);

        println!("baseline  {bb:.2} ({bb_lo:.2}-{bb_hi:.2})   {bs:.4} ({bs_lo:.4}-{bs_hi:.4})");
        println!("avx       {ab:.2} ({ab_lo:.2}-{ab_hi:.2})   {asr:.4} ({as_lo:.4}-{as_hi:.4})");
        println!(
            "avx over baseline  build {:.3}  search {:.3}",
            bb / ab,
            bs / asr
        );
    }

    /// The arithmetic behind refusing quantization on an l1 index
    ///
    /// Against the query `[0, 0]`, the point `[2, 0]` is at L1 2.0 and squared
    /// L2 4.0 while `[1.1, 1.1]` is at L1 2.2 and squared L2 2.42. L1 ranks the
    /// first ahead of the second and squared L2 ranks them the other way round,
    /// so the two are not the same order and no rescaling makes them one.
    ///
    /// The codebook is installed rather than trained, and each of the two
    /// points is a centroid, so every reconstruction is exact and the test
    /// isolates the metric from every quantization error. What it pins is that
    /// `DistPQ::eval` answers on squared L2 whatever space the index declared,
    /// which is why `validate_space_supports_quantization` refuses the pair.
    #[test]
    fn the_l1_counterexample_is_ordered_by_squared_l2() {
        let query = [0.0f32, 0.0];
        let a = [2.0f32, 0.0];
        let b = [1.1f32, 1.1];

        // The two candidates, held as the only two centroids of a single
        // subvector, so code 0 reconstructs to `a` exactly and code 1 to `b`.
        let pq = Arc::new(PQ::new(2, 1, 1, 2, None));
        pq.set_centroids(vec![vec![a.to_vec(), b.to_vec()]])
            .expect("codebook installs");
        pq.set_trained(true);
        assert_eq!(pq.reconstruct(&[0]).unwrap(), a.to_vec());
        assert_eq!(pq.reconstruct(&[1]).unwrap(), b.to_vec());

        // What the index declares it ranks by.
        let l1_a = L1Dist {}.eval(&query, &a);
        let l1_b = L1Dist {}.eval(&query, &b);
        assert_eq!(l1_a, 2.0);
        assert_eq!(l1_b, 2.2);
        assert!(l1_a < l1_b, "L1 puts a first");

        // What the quantized search path actually ranks by. The guard installs
        // this query's table and the dummy first argument is what
        // `VectorGraph::search` passes.
        let dist = DistPQ::new(pq, PqMetric::SquaredL2);
        let _lut = dist.install_query_lut(&query).expect("query lut");
        let dummy = vec![0u8; dist.subvectors()];
        let adc_a = dist.eval(&dummy, &[0]);
        let adc_b = dist.eval(&dummy, &[1]);

        // Squared L2 and not L1, and not rooted.
        assert_eq!(adc_a, 4.0);
        assert!(
            (adc_b - 2.42).abs() < 1e-6,
            "expected the squared L2 2.42, got {adc_b}"
        );

        // The orders are opposite, which is the whole of the argument.
        assert!(adc_b < adc_a, "squared L2 puts b first");
        assert!(
            (l1_a < l1_b) != (adc_a < adc_b),
            "L1 and the quantized scorer must disagree on this pair"
        );
    }

    /// Graph construction reads the same quantity the search path does
    ///
    /// With no query table installed, `eval` takes the codebook's symmetric
    /// table, and that table holds squared L2 between centroids. So the
    /// construction branch orders by squared L2 as well, and a quantized l1
    /// graph is wired by the wrong metric before any query arrives.
    ///
    /// The separating pair is `[2, 0]` against the origin, where squared L2 is
    /// 4.0 and L1 is 2.0. The counterexample's own pair is 2.02 against 2.0,
    /// which is too close to tell the two quantities apart.
    #[test]
    fn the_construction_branch_is_squared_l2_too() {
        let a = [2.0f32, 0.0];
        let b = [1.1f32, 1.1];
        let origin = [0.0f32, 0.0];

        let pq = Arc::new(PQ::new(2, 1, 2, 4, None));
        pq.set_centroids(vec![vec![
            a.to_vec(),
            b.to_vec(),
            origin.to_vec(),
            vec![9.0, 9.0],
        ]])
        .expect("codebook installs");
        pq.set_trained(true);

        let dist = DistPQ::new(pq, PqMetric::SquaredL2);
        // No `install_query_lut`, so every call below is the construction
        // branch reading the symmetric table.
        let squared = |x: &[f32; 2], y: &[f32; 2]| -> f32 {
            x.iter().zip(y.iter()).map(|(p, q)| (p - q) * (p - q)).sum()
        };
        for (i, j, x, y) in [(0u8, 1u8, &a, &b), (0, 2, &a, &origin)] {
            let got = dist.eval(&[i], &[j]);
            let want = squared(x, y);
            assert!(
                (got - want).abs() < 1e-6,
                "centroids {i} and {j}: expected squared L2 {want}, got {got}"
            );
        }

        // And on the separating pair it is not the declared metric.
        assert_eq!(dist.eval(&[0], &[2]), 4.0);
        assert_eq!(L1Dist {}.eval(&a, &origin), 2.0);
    }

    /// A codebook whose two centroids per subvector differ in length
    ///
    /// The point of the fixture is that the reconstructions it produces are not
    /// unit vectors and not even of equal length, which is the whole reason the
    /// cosine distance and the squared L2 to the reconstruction part company.
    ///
    /// Against the query `[1, 0, 0, 0]` the four reconstructions are
    ///
    /// | codes | reconstruction | squared L2 | cosine |
    /// |---|---|---:|---:|
    /// | `[0, 0]` | `[0.2, 0, 0, 0]` | 0.64 | 0.0000 |
    /// | `[1, 0]` | `[0.5, 0.5, 0, 0]` | 0.50 | 0.2929 |
    /// | `[1, 1]` | `[0.5, 0.5, 0.5, 0.5]` | 1.00 | 0.5000 |
    /// | `[0, 1]` | `[0.2, 0, 0.5, 0.5]` | 1.14 | 0.7278 |
    ///
    /// The first two swap. `[0, 0]` points exactly where the query does and is
    /// far too short, so cosine calls it a perfect match and squared L2 charges
    /// it for the missing length.
    fn uneven_codebook() -> Arc<PQ> {
        // Two subvectors of two values, two centroids each.
        let pq = Arc::new(PQ::new(4, 2, 1, 2, None));
        pq.set_centroids(vec![
            vec![vec![0.2, 0.0], vec![0.5, 0.5]],
            vec![vec![0.0, 0.0], vec![0.5, 0.5]],
        ])
        .expect("codebook installs");
        pq.set_trained(true);
        pq
    }

    fn cosine_to(query: &[f32], point: &[f32]) -> f32 {
        let dot: f32 = query.iter().zip(point).map(|(a, b)| a * b).sum();
        let qn: f32 = query.iter().map(|x| x * x).sum::<f32>().sqrt();
        let pn: f32 = point.iter().map(|x| x * x).sum::<f32>().sqrt();
        1.0 - dot / (qn * pn)
    }

    /// The cosine scorer returns the cosine distance to the reconstruction
    ///
    /// Checked against the reconstruction itself rather than against a second
    /// formula over the tables, so the test would fail if the recovery identity
    /// the scorer rests on were wrong rather than only if the code were.
    #[test]
    fn the_cosine_scorer_returns_the_cosine_distance_to_the_reconstruction() {
        let pq = uneven_codebook();
        let dist = DistPQ::new(pq.clone(), PqMetric::Cosine);
        let query = [0.6f32, 0.8, 0.0, 0.0];
        let _lut = dist.install_query_lut(&query).expect("query lut");
        let dummy = vec![0u8; dist.subvectors()];

        for codes in [[0u8, 0], [0, 1], [1, 0], [1, 1]] {
            let recon = pq.reconstruct(&codes).expect("reconstruct");
            let want = cosine_to(&query, &recon);
            let got = dist.eval(&dummy, &codes);
            assert!(
                (got - want).abs() < 1e-6,
                "codes {codes:?}: expected {want}, got {got}"
            );
        }
    }

    /// The query's own length is taken rather than assumed to be one
    ///
    /// Every path into a cosine index normalises, so the assumption would hold
    /// today. Taking it costs one pass over the query per search and makes the
    /// scorer right for a caller that reaches it another way, which is a
    /// cheaper guarantee than a precondition nobody can check at the seam.
    #[test]
    fn the_cosine_scorer_takes_the_query_length_rather_than_assuming_it() {
        let pq = uneven_codebook();
        let dist = DistPQ::new(pq.clone(), PqMetric::Cosine);
        let unit = [0.6f32, 0.8, 0.0, 0.0];
        let long = [3.0f32, 4.0, 0.0, 0.0];
        let codes = [1u8, 1];
        let dummy = vec![0u8; dist.subvectors()];

        let a = {
            let _lut = dist.install_query_lut(&unit).expect("query lut");
            dist.eval(&dummy, &codes)
        };
        let b = {
            let _lut = dist.install_query_lut(&long).expect("query lut");
            dist.eval(&dummy, &codes)
        };
        assert!(
            (a - b).abs() < 1e-6,
            "a cosine distance is scale invariant in the query: {a} against {b}"
        );
    }

    /// The two metrics do not induce the same order
    ///
    /// Which is why the conversion cannot be applied to a finished page. A page
    /// ordered by squared L2 and scored by cosine would show hit two at a higher
    /// score than hit three.
    #[test]
    fn the_two_pq_metrics_rank_a_pair_in_opposite_orders() {
        let pq = uneven_codebook();
        // The query the table on `uneven_codebook` is worked out against.
        let query = [1.0f32, 0.0, 0.0, 0.0];
        let dummy = vec![0u8; pq.subvectors()];
        let all = [[0u8, 0], [0, 1], [1, 0], [1, 1]];

        let sq = DistPQ::new(pq.clone(), PqMetric::SquaredL2);
        let sq_scores: Vec<f32> = {
            let _lut = sq.install_query_lut(&query).expect("query lut");
            all.iter().map(|c| sq.eval(&dummy, c)).collect()
        };
        let cos = DistPQ::new(pq.clone(), PqMetric::Cosine);
        let cos_scores: Vec<f32> = {
            let _lut = cos.install_query_lut(&query).expect("query lut");
            all.iter().map(|c| cos.eval(&dummy, c)).collect()
        };

        // Every cosine value is the one its own reconstruction carries.
        for (i, codes) in all.iter().enumerate() {
            let recon = pq.reconstruct(codes).expect("reconstruct");
            assert!((cos_scores[i] - cosine_to(&query, &recon)).abs() < 1e-6);
        }

        // And somewhere among the four the two orders part company. Searched
        // rather than named, because which pair swaps is a property of this
        // codebook and naming one would pin the fixture instead of the claim.
        let swapped = (0..all.len())
            .flat_map(|i| (i + 1..all.len()).map(move |j| (i, j)))
            .filter(|&(i, j)| (sq_scores[i] < sq_scores[j]) != (cos_scores[i] < cos_scores[j]))
            .count();
        assert!(
            swapped > 0,
            "no pair swapped: squared L2 {sq_scores:?}, cosine {cos_scores:?}"
        );
    }

    /// Graph construction reads the same metric the search path does
    ///
    /// With no query table installed, `eval` takes the symmetric branch, and
    /// under `PqMetric::Cosine` that has to be the cosine distance between the
    /// two reconstructions rather than the squared L2 between them. A graph
    /// wired by one metric and searched by another is a graph whose neighbour
    /// lists answer a different question from the traversal that reads them.
    #[test]
    fn the_cosine_construction_branch_is_cosine_too() {
        let pq = uneven_codebook();
        let dist = DistPQ::new(pq.clone(), PqMetric::Cosine);
        // No `install_query_lut`, so every call below is the construction branch.
        for a in [[0u8, 0], [0, 1], [1, 0], [1, 1]] {
            for b in [[0u8, 0], [0, 1], [1, 0], [1, 1]] {
                let ra = pq.reconstruct(&a).expect("reconstruct");
                let rb = pq.reconstruct(&b).expect("reconstruct");
                let want = cosine_to(&ra, &rb);
                let got = dist.eval(&a, &b);
                assert!(
                    (got - want).abs() < 1e-6,
                    "codes {a:?} against {b:?}: expected {want}, got {got}"
                );
            }
        }
        // And a code is at distance zero from itself, which the strict upper
        // triangle answers without reading anything.
        assert_eq!(dist.eval(&[1, 1], &[1, 1]), 0.0);
    }

    /// A code scores, through [`CodeKernel`] under [`PqMetric::of_space`], the
    /// bits a traversal of a graph over the same codebook gives the node that
    /// holds it, on a graph made by `VectorGraph::new_pq` for each space it
    /// takes and for a name it does not recognise, so the kernel's metric is
    /// the one each such graph scores by.
    #[test]
    fn a_code_kernel_scores_a_code_as_a_traversal_scores_the_node_holding_it() {
        let (count, dim) = (300usize, 16usize);
        let unit = |v: &[f32]| -> Vec<f32> {
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter().map(|x| x / norm).collect()
        };
        let vectors: Vec<Vec<f32>> = crate::test_support::clustered(count + 8, dim, 0x0226)
            .iter()
            .map(|v| unit(v))
            .collect();
        let (records, queries) = vectors.split_at(count);
        let pq = Arc::new(PQ::new(dim, 4, 4, 128, None));
        pq.train(records).unwrap();
        let refs: Vec<&[f32]> = records.iter().map(Vec::as_slice).collect();
        let codes = pq.quantize_batch(&refs).unwrap();
        let batch: Vec<(&Vec<u8>, usize, crate::Position)> = codes
            .iter()
            .enumerate()
            .map(|(k, code)| (code, k + 1, crate::Position::from_slot(k)))
            .collect();
        let layers = crate::NB_LAYER_MAX as usize;
        for space in ["cosine", "l2", "l1", "angular"] {
            let mut graph = crate::VectorGraph::new_pq(space, 8, count, layers, 50, pq.clone());
            graph.insert_batch_pq(&batch).unwrap();
            for (q, query) in queries.iter().enumerate() {
                // Each code through the kernel, with its table dropped before
                // the graph installs its own on this thread.
                let kernel: Vec<u32> = {
                    let kernel =
                        CodeKernel::new(pq.clone(), PqMetric::of_space(space), query).unwrap();
                    (0..count as u32)
                        .map(|node| kernel.score(graph.codes_at(node).unwrap()).to_bits())
                        .collect()
                };
                let scores = graph.code_scores(query).unwrap().unwrap();
                for (node, &bits) in kernel.iter().enumerate() {
                    let traversed = scores.at(node as u32).unwrap();
                    assert_eq!(
                        bits,
                        traversed.to_bits(),
                        "{space} query {q} node {node}: the kernel scores {:e} and the \
                         traversal {traversed:e}",
                        f32::from_bits(bits)
                    );
                }
            }
        }
    }

    /// A reconstruction of no length is at distance one from everything
    ///
    /// Where `cosine_normalized` puts a zero vector too. The alternative is a
    /// division by zero, and a NaN in the neighbour selection heuristic is what
    /// left the graph with one edge per node when this branch returned infinity.
    #[test]
    fn a_zero_reconstruction_is_at_cosine_distance_one() {
        let pq = Arc::new(PQ::new(4, 2, 1, 2, None));
        pq.set_centroids(vec![
            vec![vec![0.0, 0.0], vec![1.0, 0.0]],
            vec![vec![0.0, 0.0], vec![0.0, 1.0]],
        ])
        .expect("codebook installs");
        pq.set_trained(true);

        let dist = DistPQ::new(pq.clone(), PqMetric::Cosine);
        let query = [1.0f32, 0.0, 0.0, 0.0];
        let zero = [0u8, 0];
        assert_eq!(pq.reconstruct(&zero).unwrap(), vec![0.0; 4]);

        // The construction branch.
        assert_eq!(dist.eval(&zero, &[1, 1]), 1.0);
        assert_eq!(dist.eval(&zero, &zero), 1.0);
        // And the search branch.
        let _lut = dist.install_query_lut(&query).expect("query lut");
        assert_eq!(dist.eval(&[0u8; 2], &zero), 1.0);
        // A zero query has no direction either.
        let _lut2 = dist.install_query_lut(&[0.0f32; 4]).expect("query lut");
        assert_eq!(dist.eval(&[0u8; 2], &[1, 1]), 1.0);
    }

    /// 2^62 as an `f32`, and the next `f32` above it.
    const AT_BOUND: f32 = f32::from_bits(0x5E80_0000);
    const PAST_BOUND: f32 = f32::from_bits(0x5E80_0001);

    /// The screen admits a vector whose norm is the bound and refuses the
    /// next `f32` above it, refuses two values each below the bound whose
    /// norm passes it, takes the norm in `f64` past the range of an `f32`
    /// square, finds the first value that is not finite, holds nothing to the
    /// bound where `bounded` is false, and takes the exact path past
    /// `SCREEN_WIDTH`.
    #[test]
    fn the_screen_holds_a_vector_to_the_bound_on_its_norm() {
        assert_eq!(f64::from(AT_BOUND), NORM_BOUND);
        assert_eq!(f64::from(NORM_BOUND_F32), NORM_BOUND);
        assert_eq!(screen(&[AT_BOUND, 0.0, 0.0], true), Screen::Admitted);
        assert_eq!(screen(&[0.0, -AT_BOUND], true), Screen::Admitted);
        assert_eq!(
            screen(&[PAST_BOUND, 0.0], true),
            Screen::PastBound {
                norm: f64::from(PAST_BOUND)
            }
        );
        // 1.5 * 2^61 twice is a norm of about 1.06 * 2^62.
        let three_quarters = f32::from_bits(0x5E40_0000);
        assert!(matches!(
            screen(&[three_quarters, three_quarters], true),
            Screen::PastBound { norm } if norm > NORM_BOUND
        ));
        assert_eq!(
            screen(&[three_quarters, three_quarters], false),
            Screen::Admitted
        );

        let largest = vec![f32::MAX; 8];
        match screen(&largest, true) {
            Screen::PastBound { norm } => {
                // Each square is exact in f64, and so is their sum of eight.
                let square = f64::from(f32::MAX) * f64::from(f32::MAX);
                assert_eq!(norm, (8.0 * square).sqrt());
            }
            other => panic!("the largest values gave {other:?}"),
        }
        assert_eq!(screen(&largest, false), Screen::Admitted);

        for bounded in [true, false] {
            assert!(matches!(
                screen(&[1.0, f32::NAN, f32::INFINITY], bounded),
                Screen::NotFinite { index: 1, value } if value.is_nan()
            ));
            assert_eq!(
                screen(&[f32::MAX, f32::NEG_INFINITY], bounded),
                Screen::NotFinite {
                    index: 1,
                    value: f32::NEG_INFINITY
                }
            );
        }

        let wide = vec![1.0f32; SCREEN_WIDTH + 1];
        assert_eq!(screen(&wide, true), Screen::Admitted);
        let mut wide_past = wide;
        wide_past[SCREEN_WIDTH] = PAST_BOUND;
        assert!(matches!(screen(&wide_past, true), Screen::PastBound { .. }));
    }

    /// The one pass in `f32` admits no vector the norm in `f64` refuses and
    /// refuses none it admits, for vectors whose norms lie either side of the
    /// bound, at every width the grid runs and at the widest one.
    #[test]
    fn the_screen_agrees_with_the_norm_in_f64_either_side_of_the_bound() {
        let mut generator = rng(0x5C2E_E400);
        let mut widths = DIMS.to_vec();
        widths.push(SCREEN_WIDTH);
        for &dim in &widths {
            for case in 0..64 {
                let vector = random_vector(&mut generator, dim);
                let norm = norm_f64(&vector);
                // A scale that puts the norm within a factor of two of the
                // bound on either side.
                let target = NORM_BOUND * (0.5 + f64::from(case) / 42.0);
                let scaled: Vec<f32> = vector
                    .iter()
                    .map(|&x| (f64::from(x) * target / norm) as f32)
                    .collect();
                let past = norm_f64(&scaled) > NORM_BOUND;
                match screen(&scaled, true) {
                    Screen::Admitted => assert!(!past, "dim {dim} case {case} admitted"),
                    Screen::PastBound { norm } => {
                        assert!(past, "dim {dim} case {case} refused");
                        assert_eq!(norm, norm_f64(&scaled));
                    }
                    other => panic!("dim {dim} case {case} gave {other:?}"),
                }
            }
        }
    }

    /// The words a refusal of a norm past the bound gives after it names the
    /// vector.
    #[test]
    fn a_norm_past_the_bound_is_named_with_the_bound() {
        assert_eq!(
            past_bound_words(1e19),
            "has a Euclidean norm of 1e19 (must be at most 2^62, 4.611686018427388e18, under \
             l2, dot or l1)"
        );
    }

    /// The widths the path tests run at. Every width from 0 to 136 holds
    /// every tail of 0 to 7 values after every count of blocks from 0 to 17,
    /// which reaches every remainder of a loop that takes 1, 2 or 4 blocks a
    /// turn, and 768 and 1,536 are widths the measured sets hold.
    fn path_widths() -> Vec<usize> {
        (0..=136).chain([768, 1536]).collect()
    }

    /// A metric by the name a space declares, with its distance.
    type NamedDistance = (&'static str, fn(&[f32], &[f32]) -> f32);

    /// The four metrics by the name a space declares, each with its distance
    /// on the scalar path, which accumulates eight lanes one value at a time
    /// and adds the tail one value at a time.
    fn scalar_paths() -> [NamedDistance; 4] {
        [
            ("cosine", previous::cosine_normalized),
            ("l2", previous::l2),
            ("l1", previous::l1),
            ("dot", |a, b| 1.0 - previous::dot(a, b)),
        ]
    }

    /// Every way the engine evaluates one raw distance of `space`, by name:
    /// the distance type's own call, the scorer of each kernel path this
    /// processor runs, the scorer a graph takes from each path, and the
    /// function `raw_distance` resolves, on the processor's path and with the
    /// baseline path forced.
    fn every_evaluation(space: &str, a: &[f32], b: &[f32]) -> Vec<(String, f32)> {
        let mut got: Vec<(String, f32)> = Vec::new();
        macro_rules! of {
            ($dist:expr, $on:ident) => {{
                got.push(("the distance's own call".into(), $dist.eval(a, b)));
                got.push(("the baseline scorer".into(), $on(Baseline).eval(a, b)));
                got.push((
                    "the baseline path's scorer of the distance".into(),
                    Path::scorer(Baseline, &$dist).eval(a, b),
                ));
                #[cfg(target_arch = "x86_64")]
                if let Some(avx) = Avx::detected() {
                    got.push(("the avx scorer".into(), $on(avx).eval(a, b)));
                    got.push((
                        "the avx path's scorer of the distance".into(),
                        Path::scorer(avx, &$dist).eval(a, b),
                    ));
                }
                got.push((
                    "the held path's scorer of the distance".into(),
                    Path::scorer(crate::graph::Held, &$dist).eval(a, b),
                ));
            }};
        }
        match space {
            "cosine" => of!(CosineDist {}, CosineOn),
            "l2" => of!(L2Dist {}, L2On),
            "l1" => of!(L1Dist {}, L1On),
            _ => of!(DotDist {}, DotOn),
        }
        got.push(("the resolved function".into(), raw_distance(space)(a, b)));
        got.push((
            "the resolved function with the baseline forced".into(),
            checks::on_baseline(|| raw_distance(space))(a, b),
        ));
        got
    }

    /// Every path of every raw distance returns the bits the scalar path
    /// returns, at every width of [`path_widths`], over five magnitudes, and
    /// for zero vectors, a lone value, a NaN and an infinity.
    #[test]
    fn every_kernel_path_returns_the_scalar_bits() {
        let mut r = rng(225);
        let mut compared = 0usize;
        let mut hold = |dim: usize, what: &str, a: &[f32], b: &[f32], ua: &[f32], ub: &[f32]| {
            for (space, scalar) in scalar_paths() {
                // Cosine takes unit vectors, as the index hands it them.
                let (x, y) = if space == "cosine" { (ua, ub) } else { (a, b) };
                let want = scalar(x, y);
                for (path, got) in every_evaluation(space, x, y) {
                    compared += 1;
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{space} at width {dim}, {what}: {path} returned {got:e} and the scalar \
                         path {want:e}"
                    );
                }
            }
        };

        for scale in [1.0e-15f32, 1.0e-6, 1.0, 1.0e6, 1.0e15] {
            for dim in path_widths() {
                let pairs = if dim <= 136 { 12 } else { 40 };
                for _ in 0..pairs {
                    let a: Vec<f32> = random_vector(&mut r, dim)
                        .iter()
                        .map(|x| x * scale)
                        .collect();
                    let b: Vec<f32> = random_vector(&mut r, dim)
                        .iter()
                        .map(|x| x * scale)
                        .collect();
                    let (ua, ub) = (normalize(&a), normalize(&b));
                    hold(dim, &format!("scale {scale:e}"), &a, &b, &ua, &ub);
                }
            }
        }

        for dim in path_widths().into_iter().filter(|&dim| dim > 0) {
            let zeros = vec![0.0f32; dim];
            let mut lone = vec![0.0f32; dim];
            lone[dim - 1] = 3.0;
            let mut nan = vec![0.1f32; dim];
            nan[0] = f32::NAN;
            let mut infinite = vec![0.1f32; dim];
            infinite[0] = f32::INFINITY;
            let tenths = vec![0.1f32; dim];
            for (what, u, v) in [
                ("two zero vectors", &zeros, &zeros),
                ("a lone value", &lone, &zeros),
                ("a NaN", &nan, &tenths),
                ("an infinity", &infinite, &tenths),
            ] {
                hold(dim, what, u, v, u, v);
            }
        }
        println!("every kernel path against the scalar path  compared {compared}  differing 0");
    }

    /// A raw graph of `space` over `data`, built by the seam's own insertion.
    fn seam_graph(space: &str, data: &[Vec<f32>]) -> crate::graph::VectorGraph {
        let mut graph =
            crate::graph::VectorGraph::new_raw(space, data[0].len(), 16, data.len(), 16, 200);
        for (id, vector) in data.iter().enumerate() {
            graph.insert(vector, id, crate::space::Position::from_slot(id));
        }
        graph
    }

    /// The bytes of the dump `graph` writes.
    fn dump_bytes(graph: &crate::graph::VectorGraph) -> Vec<u8> {
        let dir = tempfile::tempdir().unwrap();
        graph
            .dump(
                &crate::storage::FsDir::new(dir.path()),
                crate::graph::dump::DUMP_FILENAME,
            )
            .unwrap();
        std::fs::read(dir.path().join(crate::graph::dump::DUMP_FILENAME)).unwrap()
    }

    /// A graph the seam builds on the baseline path is the graph it builds on
    /// the processor's path, dump byte for dump byte, and each answers every
    /// query with the same page, ids and score bits, under no predicate and
    /// under one, for every raw space.
    #[test]
    fn the_seam_builds_and_searches_alike_on_every_kernel_path() {
        const N: usize = 1200;
        const DIM: usize = 43;
        let mut r = rng(2250);
        let data: Vec<Vec<f32>> = (0..N)
            .map(|_| normalize(&random_vector(&mut r, DIM)))
            .collect();
        let queries: Vec<Vec<f32>> = (0..150)
            .map(|_| normalize(&random_vector(&mut r, DIM)))
            .collect();
        let even = |at: &usize| at.is_multiple_of(2);

        for space in ["cosine", "l2", "l1", "dot"] {
            let resolved = seam_graph(space, &data);
            let baseline = checks::on_baseline(|| seam_graph(space, &data));
            assert!(
                dump_bytes(&resolved) == dump_bytes(&baseline),
                "{space}: the two paths built different graphs"
            );
            for (q, query) in queries.iter().enumerate() {
                let page =
                    |graph: &crate::graph::VectorGraph, filtered: bool| -> Vec<(usize, u32)> {
                        let hits = if filtered {
                            graph.search(query, 10, 100, Some(&even))
                        } else {
                            graph.search(query, 10, 100, None::<&fn(&usize) -> bool>)
                        };
                        hits.unwrap()
                            .into_iter()
                            .map(|hit| (hit.position, hit.distance.to_bits()))
                            .collect()
                    };
                for filtered in [false, true] {
                    let on_resolved = page(&resolved, filtered);
                    let on_baseline = checks::on_baseline(|| page(&resolved, filtered));
                    let of_baseline = page(&baseline, filtered);
                    assert_eq!(
                        on_resolved, on_baseline,
                        "{space}, query {q}, filtered {filtered}: the paths returned different pages"
                    );
                    assert_eq!(
                        on_resolved, of_baseline,
                        "{space}, query {q}, filtered {filtered}: the graphs returned different pages"
                    );
                    assert_eq!(on_resolved.len(), 10, "{space}, query {q}: a full page");
                }
            }
        }
    }

    /// A search, each phase of an insertion, a timing run and a resolved
    /// function each read the processor's feature once on a raw graph,
    /// whatever number of distances they evaluate, and the function a
    /// resolution hands back reads it never. A graph over scalar codes reads
    /// it never. A target with one kernel path reads it never.
    #[test]
    fn a_search_and_a_build_step_resolve_the_kernel_path_once() {
        const N: usize = 300;
        const DIM: usize = 24;
        // One read of the cached feature byte a resolution, on the one
        // target that chooses between two kernel paths at run time.
        let once = usize::from(cfg!(target_arch = "x86_64"));
        let mut r = rng(22500);
        let data: Vec<Vec<f32>> = (0..N)
            .map(|_| normalize(&random_vector(&mut r, DIM)))
            .collect();
        let query = normalize(&random_vector(&mut r, DIM));
        let extra = normalize(&random_vector(&mut r, DIM));

        for space in ["cosine", "l2", "l1", "dot"] {
            let mut graph = seam_graph(space, &data);
            checks::take();

            let hits = graph
                .search(&query, 10, 100, None::<&fn(&usize) -> bool>)
                .unwrap();
            assert_eq!(hits.len(), 10);
            assert_eq!(
                checks::take(),
                once,
                "{space}: the reads of the feature a search with no predicate makes"
            );

            let every = |_: &usize| true;
            graph.search(&query, 10, 100, Some(&every)).unwrap();
            assert_eq!(
                checks::take(),
                once,
                "{space}: the reads of the feature a search under a predicate makes"
            );

            let level = graph.draw_level();
            let planned = graph
                .plan_at_level(crate::graph::Record::Raw(&extra), level)
                .unwrap();
            assert_eq!(
                checks::take(),
                once,
                "{space}: the reads of the feature an insertion's plan makes"
            );
            graph.install(
                crate::graph::Record::Raw(&extra),
                N,
                crate::space::Position::from_slot(N),
                planned,
            );
            assert_eq!(
                checks::take(),
                once,
                "{space}: the reads of the feature an insertion's install makes"
            );

            graph.time_distance_ns(500, 2, &|_| true).unwrap();
            assert_eq!(
                checks::take(),
                once,
                "{space}: the reads of the feature a timing run makes"
            );

            let distance = raw_distance(space);
            assert_eq!(
                checks::take(),
                once,
                "{space}: the reads of the feature a resolution makes"
            );
            let mut sum = 0.0f32;
            for vector in &data {
                sum += distance(&query, vector);
            }
            assert!(sum.is_finite());
            assert_eq!(
                checks::take(),
                0,
                "{space}: the reads of the feature the resolved function makes over {N} calls"
            );
        }

        // A scalar quantized graph evaluates with the distance it holds.
        let codec = std::sync::Arc::new(Int8Codec::fit(DIM, &data).unwrap());
        let mut int8 = crate::graph::VectorGraph::new_int8("l2", 16, N, 16, 200, codec);
        let rows: Vec<Vec<i8>> = data.iter().map(|v| int8.int8_encode(v).unwrap()).collect();
        let batch: Vec<(&[i8], usize, crate::space::Position)> = rows
            .iter()
            .enumerate()
            .map(|(id, row)| (row.as_slice(), id, crate::space::Position::from_slot(id)))
            .collect();
        checks::take();
        int8.insert_batch_int8(&batch).unwrap();
        int8.search(&query, 10, 100, None::<&fn(&usize) -> bool>)
            .unwrap();
        assert_eq!(
            checks::take(),
            0,
            "the reads of the feature a graph over scalar codes makes"
        );
    }
}

#[cfg(test)]
mod int8_tests {
    use super::*;
    use crate::graph::test_graph::TestGraph;
    use crate::rng::SeededRng;
    use rand::{RngExt, SeedableRng};

    const DIMS: [usize; 11] = [1, 2, 3, 7, 8, 9, 15, 17, 128, 768, 1536];

    fn rng(seed: u64) -> SeededRng {
        SeededRng::seed_from_u64(seed)
    }

    fn random_vector(rng: &mut SeededRng, dim: usize) -> Vec<f32> {
        (0..dim).map(|_| rng.random_range(-1.0f32..1.0)).collect()
    }

    fn normalize(v: &[f32]) -> Vec<f32> {
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            v.iter().map(|x| x / norm).collect()
        } else {
            v.to_vec()
        }
    }

    /// A codec fitted to the sample, and for one metric the sample's rows
    /// and the vectors those rows' codes decode to.
    fn encode(sample: &[Vec<f32>], metric: Int8Metric) -> (Int8Dist, Vec<Vec<i8>>, Vec<Vec<f32>>) {
        let dim = sample[0].len();
        let codec = Arc::new(Int8Codec::fit(dim, sample).unwrap());
        let dist = Int8Dist::new(codec.clone(), metric);
        let rows: Vec<Vec<i8>> = sample.iter().map(|v| dist.encode(v).unwrap()).collect();
        let decoded: Vec<Vec<f32>> = rows
            .iter()
            .map(|r| codec.reconstruct(dist.codes_of_row(r)).unwrap())
            .collect();
        (dist, rows, decoded)
    }

    /// The reciprocal a cosine row carries, read back as a test reads it.
    fn inv_of(dist: &Int8Dist, row: &[i8]) -> f32 {
        dist.inv_norm(row)
    }

    /// The cosine the kernel computes, over the decoded vectors and the
    /// stored reciprocals, in the same order.
    fn normed_cosine(a: &[f32], inv_a: f32, b: &[f32], inv_b: f32) -> f32 {
        cosine_from_dot(dot(a, b) * (inv_a * inv_b))
    }

    /// Every scalar kernel returns the raw kernel's `f32` over the decoded
    /// vectors, bit for bit, on both the query branch and the code branch,
    /// over the dimension grid and at three magnitudes. The cosine kernel
    /// returns the raw dot kernel's `f32` scaled by the stored reciprocals in
    /// a fixed order, bit for bit.
    ///
    /// Compared as bit patterns. This is the assertion the memory case rests
    /// on: a graph holding codes scores exactly what a graph holding the
    /// decoded floats scores, so the recall measured on the second is the
    /// recall of the first, and the first holds one byte a value.
    #[test]
    fn the_scalar_kernels_match_the_raw_kernels_over_the_decoded_store_bit_for_bit() {
        let mut r = rng(156_156);
        let (mut compared, mut differing) = (0usize, 0usize);
        let mut first: Option<String> = None;
        let mut check = |name: &str, dim: usize, got: f32, want: f32| {
            compared += 1;
            if got.to_bits() != want.to_bits() {
                differing += 1;
                first.get_or_insert_with(|| {
                    format!("{name} at dim {dim} returned {got:e} where the raw kernel returned {want:e}")
                });
            }
        };
        for scale in [1.0e-3f32, 1.0, 1.0e3] {
            for dim in DIMS {
                let sample: Vec<Vec<f32>> = (0..40)
                    .map(|_| {
                        random_vector(&mut r, dim)
                            .iter()
                            .map(|x| x * scale)
                            .collect()
                    })
                    .collect();
                for metric in [
                    Int8Metric::Cosine,
                    Int8Metric::L2,
                    Int8Metric::L1,
                    Int8Metric::Dot,
                ] {
                    let (dist, rows, decoded) = encode(&sample, metric);
                    let scales = dist.codec().scales();
                    for pair in 0..20 {
                        let q: Vec<f32> = random_vector(&mut r, dim)
                            .iter()
                            .map(|x| x * scale)
                            .collect();
                        let (a, b) = (&rows[pair], &rows[pair + 20]);
                        let (ca, cb) = (dist.codes_of_row(a), dist.codes_of_row(b));
                        let (da, db) = (&decoded[pair], &decoded[pair + 20]);
                        if metric == Int8Metric::L2 {
                            check(
                                "dot query",
                                dim,
                                int8_dot_query(&q, cb, scales),
                                dot(&q, db),
                            );
                            check("l1 query", dim, int8_l1_query(&q, cb, scales), l1(&q, db));
                            check(
                                "l2 query",
                                dim,
                                int8_l2_squared_query(&q, cb, scales).sqrt(),
                                l2(&q, db),
                            );
                            check(
                                "dot codes",
                                dim,
                                int8_dot_codes(ca, cb, scales),
                                dot(da, db),
                            );
                            check("l1 codes", dim, int8_l1_codes(ca, cb, scales), l1(da, db));
                            check(
                                "l2 codes",
                                dim,
                                int8_l2_squared_codes(ca, cb, scales).sqrt(),
                                l2(da, db),
                            );
                        }
                        let (inv_a, inv_b) = (inv_of(&dist, a), inv_of(&dist, b));
                        let want_codes = match metric {
                            Int8Metric::Cosine => normed_cosine(da, inv_a, db, inv_b),
                            Int8Metric::L2 => L2Dist {}.eval(da, db),
                            Int8Metric::L1 => L1Dist {}.eval(da, db),
                            Int8Metric::Dot => DotDist {}.eval(da, db),
                        };
                        check("eval codes", dim, dist.eval(a, b), want_codes);
                        let want_query = match metric {
                            Int8Metric::Cosine => normed_cosine(&q, 1.0, db, inv_b),
                            Int8Metric::L2 => L2Dist {}.eval(&q, db),
                            Int8Metric::L1 => L1Dist {}.eval(&q, db),
                            Int8Metric::Dot => DotDist {}.eval(&q, db),
                        };
                        let _guard = dist.install_query(&q).unwrap();
                        check("eval query", dim, dist.eval(a, b), want_query);
                    }
                }
            }
        }
        println!("scalar kernel bit identity  compared {compared}  differing {differing}");
        assert_eq!(
            differing,
            0,
            "{differing} of {compared} results differ, the first being {}",
            first.unwrap_or_default()
        );
    }

    /// A cosine row's reciprocal is the reciprocal of its decoded length,
    /// the kernel's distance is the cosine distance to the renormalised
    /// decoded vector, `reconstruct` hands that vector back, and the other
    /// three metrics carry no tail.
    #[test]
    fn a_cosine_row_carries_the_reciprocal_of_its_decoded_length() {
        let mut r = rng(4_156);
        for dim in [3usize, 8, 100, 1536] {
            let sample: Vec<Vec<f32>> = (0..30)
                .map(|_| normalize(&random_vector(&mut r, dim)))
                .collect();
            let (dist, rows, decoded) = encode(&sample, Int8Metric::Cosine);
            assert_eq!(dist.row_width(), dim + 4);
            for (row, dec) in rows.iter().zip(&decoded) {
                assert_eq!(row.len(), dim + 4);
                let length: f64 = dec.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
                let inv = inv_of(&dist, row) as f64;
                assert!(
                    (inv * length - 1.0).abs() < 1e-5,
                    "dim {dim}: inv {inv} length {length}"
                );
                let back = dist.reconstruct(row).unwrap();
                let back_length: f64 = back.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
                assert!(
                    (back_length - 1.0).abs() < 1e-5,
                    "dim {dim}: reconstructed length {back_length}"
                );
            }
            // The kernel's cosine against an f64 cosine to the renormalised
            // decoded vector.
            let q = normalize(&random_vector(&mut r, dim));
            let mut worst = 0f64;
            for (row, dec) in rows.iter().zip(&decoded) {
                let length: f64 = dec.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
                let want = 1.0
                    - q.iter()
                        .zip(dec)
                        .map(|(x, y)| *x as f64 * *y as f64)
                        .sum::<f64>()
                        / length;
                let got = dist.query_distance(&q, row) as f64;
                worst = worst.max((got - want.max(0.0)).abs());
            }
            println!("cosine row at dim {dim}: worst deviation from the f64 cosine {worst:.3e}");
            assert!(worst < 2e-6, "dim {dim}: {worst:e}");
            for metric in [Int8Metric::L2, Int8Metric::L1, Int8Metric::Dot] {
                let (dist, rows, _) = encode(&sample, metric);
                assert_eq!(dist.row_width(), dim);
                assert!(rows.iter().all(|row| row.len() == dim));
            }
        }
        // A row whose codes decode to zero is at distance one from everything.
        let dist = Int8Dist::new(
            Arc::new(Int8Codec::from_scales(vec![1.0; 4]).unwrap()),
            Int8Metric::Cosine,
        );
        let zero = dist.encode(&[0.0; 4]).unwrap();
        assert_eq!(inv_of(&dist, &zero), 0.0);
        assert_eq!(dist.query_distance(&[1.0, 0.0, 0.0, 0.0], &zero), 1.0);
        assert!(dist.encode(&[0.0; 5]).is_err());
        assert!(dist.reconstruct(&[0i8; 4]).is_err());
    }

    /// The query is on the calling thread alone, it is refused at the wrong
    /// width, and dropping the guard returns the thread to the code branch.
    #[test]
    fn the_query_is_thread_local_and_leaves_with_its_guard() {
        let codec = Arc::new(Int8Codec::from_scales(vec![0.5, 0.25]).unwrap());
        let dist = Int8Dist::new(codec, Int8Metric::L2);
        let (a, b) = ([2i8, 4], [4i8, 8]);
        // Codes: (1.0, 1.0) against (2.0, 2.0).
        assert_eq!(dist.eval(&a, &b), 2f32.sqrt());
        assert!(dist.install_query(&[1.0, 2.0, 3.0]).is_err());
        {
            let _guard = dist.install_query(&[0.0, 0.0]).unwrap();
            // The query against b, which is (2.0, 2.0).
            assert_eq!(dist.eval(&a, &b), 8f32.sqrt());
            let on_other_thread = {
                let dist = dist.clone();
                std::thread::spawn(move || dist.eval(&a, &b))
                    .join()
                    .unwrap()
            };
            assert_eq!(on_other_thread, 2f32.sqrt(), "another thread sees no query");
        }
        assert_eq!(dist.eval(&a, &b), 2f32.sqrt());
    }

    /// The cosine the kernel computes, worn by a raw graph over rows of
    /// decoded values with the reciprocal as one more value at the end.
    #[derive(Clone)]
    struct NormedCosine {
        dim: usize,
    }

    impl Distance<f32> for NormedCosine {
        fn eval(&self, a: &[f32], b: &[f32]) -> f32 {
            normed_cosine(&a[..self.dim], a[self.dim], &b[..self.dim], b[self.dim])
        }
    }

    /// A graph built over rows is the graph built over the decoded vectors,
    /// edge for edge, and it returns the same page with the same score bits,
    /// on all four metrics. On cosine the raw side carries each record's
    /// stored reciprocal as one more value and scales by it in the order the
    /// kernel does.
    ///
    /// The level stream is seeded and the insertion is sequential, so the
    /// only thing that differs between the two builds is which kernel
    /// computed every distance. Bit identity of the kernels already implies
    /// this; it is measured because the graph is what the codes are held
    /// for.
    #[test]
    fn an_int8_graph_is_the_raw_graph_over_its_decoded_vectors() {
        // A thousand nodes a metric rather than the three thousand the two
        // dispatch graph tests build, because this builds eight graphs on
        // four metrics and a debug build of the scalar kernel is slow enough
        // that three thousand cost the gate two and a half minutes.
        const N: usize = 1000;
        const DIM: usize = 64;
        const QUERIES: usize = 200;

        let mut r = rng(2718);
        let unit: Vec<Vec<f32>> = (0..N)
            .map(|_| normalize(&random_vector(&mut r, DIM)))
            .collect();
        let spread: Vec<Vec<f32>> = (0..N).map(|_| random_vector(&mut r, DIM)).collect();
        let mut q = rng(999);
        let unit_queries: Vec<Vec<f32>> = (0..QUERIES)
            .map(|_| normalize(&random_vector(&mut q, DIM)))
            .collect();
        let spread_queries: Vec<Vec<f32>> =
            (0..QUERIES).map(|_| random_vector(&mut q, DIM)).collect();

        fn compare<D: Distance<f32> + Send + Sync>(
            name: &str,
            data: &[Vec<f32>],
            queries: &[Vec<f32>],
            metric: Int8Metric,
            raw: D,
            with_norm: bool,
        ) {
            let (dist, rows, decoded) = encode(data, metric);
            let raw_rows: Vec<Vec<f32>> = rows
                .iter()
                .zip(&decoded)
                .map(|(row, dec)| {
                    let mut out = dec.clone();
                    if with_norm {
                        out.push(inv_of(&dist, row));
                    }
                    out
                })
                .collect();
            let over_codes = TestGraph::build(16, 200, &rows, dist.clone());
            let over_floats = TestGraph::build(16, 200, &raw_rows, raw);
            assert_eq!(over_codes.nb_points(), over_floats.nb_points());

            let (a, b) = (over_codes.adjacency(), over_floats.adjacency());
            let (mut differing_nodes, mut total_edges) = (0usize, 0usize);
            for id in 0..data.len() {
                total_edges += a[id].iter().map(Vec::len).sum::<usize>();
                if a[id] != b[id] {
                    differing_nodes += 1;
                }
            }

            let dummy = vec![0i8; dist.row_width()];
            let (mut differing_ids, mut differing_scores) = (0usize, 0usize);
            for query in queries {
                let page_codes = {
                    let _guard = dist.install_query(query).unwrap();
                    over_codes.page(&dummy, 10, 100)
                };
                let mut query_row = query.clone();
                if with_norm {
                    query_row.push(1.0);
                }
                let page_floats = over_floats.page(&query_row, 10, 100);
                if page_codes
                    .iter()
                    .map(|&(id, _)| id)
                    .ne(page_floats.iter().map(|&(id, _)| id))
                {
                    differing_ids += 1;
                }
                if page_codes
                    .iter()
                    .map(|&(_, d)| d.to_bits())
                    .ne(page_floats.iter().map(|&(_, d)| d.to_bits()))
                {
                    differing_scores += 1;
                }
            }
            println!(
                "int8 graph {name}  nodes {}  edges {total_edges}  differing nodes {differing_nodes}  \
                 differing pages {differing_ids} of {}  differing score bits {differing_scores}",
                data.len(),
                queries.len()
            );
            assert_eq!(differing_nodes, 0, "{name}: {differing_nodes} nodes differ");
            assert_eq!(differing_ids, 0, "{name}: {differing_ids} pages differ");
            assert_eq!(
                differing_scores, 0,
                "{name}: {differing_scores} pages differ in score bits"
            );
        }

        compare(
            "cosine",
            &unit,
            &unit_queries,
            Int8Metric::Cosine,
            NormedCosine { dim: DIM },
            true,
        );
        compare(
            "l2",
            &spread,
            &spread_queries,
            Int8Metric::L2,
            L2Dist {},
            false,
        );
        compare(
            "l1",
            &spread,
            &spread_queries,
            Int8Metric::L1,
            L1Dist {},
            false,
        );
        compare(
            "dot",
            &spread,
            &spread_queries,
            Int8Metric::Dot,
            DotDist {},
            false,
        );
    }

    /// Every kernel is symmetric to the bit, so the distance between two
    /// stored vectors is the same whichever of the two is the query.
    ///
    /// This is the property the graph rests on since it stopped holding a
    /// distance beside every target. A distance the traversal computed from
    /// the new point to a neighbour is filed into the neighbour's list, and
    /// what places it there is recomputed from the neighbour to the new
    /// point. The raw and product quantized kernels are symmetric by
    /// construction, since a product commutes and a squared or absolute
    /// difference is even, and the scalar cosine kernel is symmetric because
    /// it multiplies the two stored reciprocals together before it scales the
    /// dot. It was not while it scaled by one reciprocal and then the other,
    /// which differed on a tenth of pairs by up to sixteen units in the last
    /// place at eight values. Measured over random pairs at every awkward
    /// width rather than argued, on all six kernels.
    #[test]
    fn every_kernel_is_symmetric_to_the_bit() {
        let mut r = rng(158);
        let mut checked = 0usize;
        for &dim in &DIMS {
            for _ in 0..100 {
                let a = random_vector(&mut r, dim);
                let b = random_vector(&mut r, dim);
                let (ua, ub) = (normalize(&a), normalize(&b));
                assert_eq!(
                    CosineDist {}.eval(&ua, &ub).to_bits(),
                    CosineDist {}.eval(&ub, &ua).to_bits()
                );
                assert_eq!(
                    L2Dist {}.eval(&a, &b).to_bits(),
                    L2Dist {}.eval(&b, &a).to_bits()
                );
                assert_eq!(
                    L1Dist {}.eval(&a, &b).to_bits(),
                    L1Dist {}.eval(&b, &a).to_bits()
                );
                assert_eq!(
                    DotDist {}.eval(&a, &b).to_bits(),
                    DotDist {}.eval(&b, &a).to_bits()
                );
                checked += 4;
            }
        }
        for &dim in &[7usize, 8, 17, 128] {
            let sample: Vec<Vec<f32>> = (0..200).map(|_| random_vector(&mut r, dim)).collect();
            let unit: Vec<Vec<f32>> = sample.iter().map(|v| normalize(v)).collect();
            for metric in [
                Int8Metric::Cosine,
                Int8Metric::L2,
                Int8Metric::L1,
                Int8Metric::Dot,
            ] {
                let source = if metric == Int8Metric::Cosine {
                    &unit
                } else {
                    &sample
                };
                let (dist, rows, _) = encode(source, metric);
                for i in 0..rows.len() {
                    let j = (i * 7 + 13) % rows.len();
                    assert_eq!(
                        dist.eval(&rows[i], &rows[j]).to_bits(),
                        dist.eval(&rows[j], &rows[i]).to_bits(),
                        "{} at dim {} row {} against {}",
                        metric.space(),
                        dim,
                        i,
                        j
                    );
                    checked += 1;
                }
            }
        }
        let data = crate::test_vectors::clustered(600, 32, 158);
        let pq = Arc::new(PQ::new(32, 8, 8, 300, None));
        pq.train(&data).unwrap();
        let refs: Vec<&[f32]> = data.iter().map(|v| v.as_slice()).collect();
        let codes = pq.quantize_batch(&refs).unwrap();
        for metric in [PqMetric::SquaredL2, PqMetric::Cosine] {
            let dist = DistPQ::new(pq.clone(), metric);
            for i in 0..codes.len() {
                let j = (i * 7 + 13) % codes.len();
                assert_eq!(
                    dist.eval(&codes[i], &codes[j]).to_bits(),
                    dist.eval(&codes[j], &codes[i]).to_bits()
                );
                checked += 1;
            }
        }
        println!("kernel symmetry: {checked} pairs compared both ways, none differing");
    }
}
