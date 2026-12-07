//! The level generator, whose stream is fixed draw for draw.
//!
//! A new point's top level is drawn from an exponential law, and the graph the
//! insertions build is a function of that sequence. Two generators that agree
//! on the distribution but not on the sequence build two different graphs from
//! the same data, and every reproducibility guarantee in the suite is a
//! statement about the sequence. So the sequence is fixed and not only the
//! distribution: every draw calls the same distributions on the same generator
//! in the same order, and `graph::structure` holds the stream to a recorded
//! one.
//!
//! # The draw
//!
//! One sample from `Uniform<f64>` over `[0, 1)`, which consumes exactly one
//! `u64` from the stream. The level is `floor(-ln(u) * scale)`. At or above
//! the cap, `maxlevel`, it is redrawn from `Uniform<usize>` over
//! `[0, maxlevel)`, which consumes from the same generator and so shifts
//! everything after it. That redraw is why a generator cannot be written as a
//! pure function of a draw counter.
//!
//! # The scale is installed absolutely
//!
//! The generator takes the scale value itself and no modification factor to
//! multiply into the default `1 / ln(m)`, because a dump records what the
//! generator held rather than how it was derived.
//!
//! # What `rand` promises
//!
//! Nothing about `StdRng`, which is why this does not draw from it. `rand`
//! documents `StdRng` as non-portable, meaning any future library version may
//! replace the algorithm and results may be platform dependent, and it points a
//! caller who needs a stable stream at `rand_chacha` directly. The stream this
//! generator produces is the graph, so it draws from [`SeededRng`], which names
//! ChaCha12 rather than accepting whatever `StdRng` is on the day. See
//! `crate::rng` for what it does and does not cover.

use crate::rng::SeededRng;
use rand::distr::Uniform;
use rand::prelude::*;

/// Seed used for level assignment unless another one is set.
///
/// The value is fixed, because a generator seeded differently draws a
/// different level sequence and so builds a different graph from the same
/// data.
pub(super) const DEFAULT_LEVEL_SEED: u64 = 0x5A45_5553_4442_5F30;

/// Draws a point's top level from an exponential law of parameter `scale`,
/// constrained to `[0, maxlevel)`.
///
/// This draws through `&mut self` and takes no lock of its own. `Backend`
/// holds it behind a `Mutex`, because the draw runs under the index's graph
/// read guard, and the index's `writers` mutex admits one mutator at a time,
/// so the stream advances in insertion order.
pub(super) struct LevelGenerator {
    rng: SeededRng,
    unif: Uniform<f64>,
    /// Drives the number of levels generated.
    scale: f64,
    maxlevel: usize,
    /// Draws that landed at or above the cap and were redispatched. Kept
    /// because the redraw is the part of the stream that is easiest to get
    /// wrong and hardest to see: it consumes a second value, so a generator
    /// that redraws at a different rate diverges from that point on rather
    /// than at the draw itself.
    redraws: usize,
}

impl LevelGenerator {
    /// A generator whose scale is the given value itself, seeded at
    /// [`DEFAULT_LEVEL_SEED`].
    ///
    /// There is deliberately no constructor taking a modification factor. The
    /// only value ZeusDB ever installs is either `1 / ln(m)` at creation or the
    /// scale a dump recorded, and both are values rather than factors.
    pub(super) fn new(scale: f64, maxlevel: usize) -> Self {
        LevelGenerator {
            rng: SeededRng::seed_from_u64(DEFAULT_LEVEL_SEED),
            unif: Uniform::<f64>::new(0., 1.).expect("zero is below one"),
            scale,
            maxlevel,
            redraws: 0,
        }
    }

    /// The scale a fresh graph at `max_nb_connection` draws with, which is
    /// `1 / ln(max_nb_connection)`.
    pub(super) fn default_scale(max_nb_connection: usize) -> f64 {
        1. / (max_nb_connection as f64).ln()
    }

    /// Reseed the stream. Resets it rather than extending it, so a caller that
    /// wants a chosen seed calls this before the first insertion.
    pub(super) fn set_seed(&mut self, seed: u64) {
        self.rng = SeededRng::seed_from_u64(seed);
    }

    /// The scale, which a dump records.
    pub(super) fn scale(&self) -> f64 {
        self.scale
    }

    /// Draws so far that hit the cap and were redispatched.
    pub(super) fn redraws(&self) -> usize {
        self.redraws
    }

    /// Draw one level.
    ///
    /// `P(l = n) = exp(-n / S) - exp(-(n + 1) / S)` for scale `S`, and a draw
    /// at or above `maxlevel` is redispatched uniformly over the range. The
    /// redraw consumes from the same stream, which is behaviour rather than an
    /// implementation detail: it advances the sequence for every later point.
    pub(super) fn generate(&mut self) -> usize {
        let xsi = self.rng.sample(self.unif);
        let level = -xsi.ln() * self.scale;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a drawn level from f64, a cast that saturates, and a level at or above the ceiling is drawn again below"
        )]
        let mut ulevel = level.floor() as usize;
        // Very low probability at the default scale. Cf the law above.
        if ulevel >= self.maxlevel {
            self.redraws += 1;
            ulevel = self
                .rng
                .sample(Uniform::<usize>::new(0, self.maxlevel).expect("maxlevel is at least one"));
        }
        ulevel
    }
}
