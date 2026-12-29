//! Platform-abstracted vectorized exponential.
//!
//! Public surface: [`batch_exp`] — `dst[i] = exp(src[i])` for all `i`.
//!
//! A kernel calls [`exp_in_pieces`], which works on pieces of [`PIECE`] points in buffers on
//! the stack, so that the evaluation of a curve takes no memory from the heap.
//!
//! # Bits
//!
//! The scalar loop gives every element the same bits wherever it stands. For `vvexp` that is a property of
//! the library, which takes several elements at a time. The length of a piece is a multiple of
//! every vector width, so that an element has the same place in its vector as in the whole slice and only
//! the last piece has a remainder, of the same length as that of the whole.
//! The test `pieces_have_the_bits_of_the_whole_slice` decides it on the platform it runs on.
//!
//! # Backend selection
//!
//! | Platform                 | Backend                  | Notes                              |
//! |--------------------------|--------------------------|-------------------------------------|
//! | macOS (any arch)         | Apple Accelerate `vvexp` | NEON-vectorized on Apple Silicon    |
//! | everything else          | scalar `f64::exp` loop   | portable fallback; opt-in SIMD later |
//!
//! # Aliasing contract
//! `dst` and `src` **must not overlap** in memory.  This is enforced by the
//! Rust borrow checker for safe callers: `&mut [f64]` and `&[f64]` cannot
//! refer to the same allocation.

use std::ops::Range;

/// Compute `dst[i] = exp(src[i])` for every element.
///
/// Uses the platform-optimal backend (see module docs).
///
/// # Panics
/// Panics if `dst.len() != src.len()` or if the slice exceeds `i32::MAX`
/// elements (macOS vvexp limit).
#[inline]
pub fn batch_exp(dst: &mut [f64], src: &[f64]) {
    assert_eq!(
        dst.len(),
        src.len(),
        "batch_exp: dst and src must have the same length"
    );
    platform::batch_exp_impl(dst, src);
}

/// The number of points [`exp_in_pieces`] takes at a time.
const PIECE: usize = 256;

/// `K` exponentials at every point of `xs`, without memory from the heap.
///
/// `arguments(x)` gives the `K` exponents at `x`. `piece(at, exps)` is called for one piece of
/// the points after the other: `at` is its range in `xs` and `exps[k]` holds its `k`-th exponentials.
#[inline]
pub(crate) fn exp_in_pieces<const K: usize>(
    xs: &[f64],
    arguments: impl Fn(f64) -> [f64; K],
    mut piece: impl FnMut(Range<usize>, [&[f64]; K]),
) {
    let mut args = [[0.0_f64; PIECE]; K];
    let mut exps = [[0.0_f64; PIECE]; K];
    let mut start = 0;
    for xs in xs.chunks(PIECE) {
        let n = xs.len();
        for (i, &x) in xs.iter().enumerate() {
            for (args, argument) in args.iter_mut().zip(arguments(x)) {
                args[i] = argument;
            }
        }
        for (exps, args) in exps.iter_mut().zip(&args) {
            batch_exp(&mut exps[..n], &args[..n]);
        }
        piece(start..start + n, exps.each_ref().map(|e| &e[..n]));
        start += n;
    }
}

// ── macOS: Apple Accelerate / vForce ─────────────────────────────────────────
#[cfg(target_os = "macos")]
mod platform {
    // vvexp lives in the Accelerate / vecLib framework.
    // Linked via `cargo:rustc-link-lib=framework=Accelerate` in build.rs.
    // Signature: `void vvexp(double *y, const double *x, const int *n);`
    // Both `y` and `x` carry `__restrict__`; they must not alias.
    // The workspace denies `unsafe_code` (see `[workspace.lints.rust]` in the
    // root Cargo.toml). This is the single sanctioned exception: calling into
    // Accelerate's `vvexp` is an FFI boundary and cannot be expressed in safe
    // Rust. The `unsafe` block below carries the SAFETY argument; the aliasing
    // contract it relies on is documented in this module's header.
    //
    // `allow(unsafe_code)` is needed at BOTH sites: the attribute is
    // item-scoped, so the one on this `extern` block covers only the
    // declaration, not the call in `batch_exp_impl` below. The allow there sits
    // on the function rather than the `unsafe` block itself because attributes
    // on a trailing expression need the unstable `stmt_expr_attributes`.
    #[allow(unsafe_code)]
    extern "C" {
        fn vvexp(y: *mut f64, x: *const f64, n: *const i32);
    }

    #[inline]
    #[allow(unsafe_code)]
    pub fn batch_exp_impl(dst: &mut [f64], src: &[f64]) {
        // Short-circuit the empty case: an empty slice's `as_ptr()` /
        // `as_mut_ptr()` is a dangling (NonNull but unallocated) pointer, and we
        // do not rely on vvexp tolerating n==0 with such pointers. Nothing to
        // compute, so return before touching the FFI boundary.
        if src.is_empty() {
            return;
        }
        assert!(
            src.len() <= i32::MAX as usize,
            "batch_exp: slice length exceeds vvexp's i32 limit"
        );
        let n = src.len() as i32;
        // SAFETY: dst and src are guaranteed non-overlapping by the `&mut` /
        // `&` borrow rules; lengths are equal (asserted in `batch_exp`); and
        // `src` is non-empty (the empty case short-circuits above), so both
        // pointers reference a live `n`-element allocation with `n >= 1`.
        unsafe { vvexp(dst.as_mut_ptr(), src.as_ptr(), &n) }
    }
}

// ── all other platforms: portable scalar fallback ────────────────────────────
#[cfg(not(target_os = "macos"))]
mod platform {
    #[inline]
    pub fn batch_exp_impl(dst: &mut [f64], src: &[f64]) {
        // TODO: add x86-64 AVX2/SVML or ARM NEON backends here as feature flags.
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s.exp();
        }
    }
}

// ── tests ─────────────────────────────────────────────────────────────────────
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_exp_matches_scalar() {
        let src: Vec<f64> = (-10..=10).map(|i| i as f64 * 0.5).collect();
        let mut dst = vec![0.0_f64; src.len()];
        batch_exp(&mut dst, &src);
        for (&s, &d) in src.iter().zip(dst.iter()) {
            let expected = s.exp();
            let rel = (d - expected).abs() / expected.abs().max(1e-300);
            assert!(rel < 1e-12, "batch_exp({s}) = {d}, expected {expected}");
        }
    }

    /// Lengths around those of a piece and of a vector; arguments over the whole range of `exp`.
    #[test]
    fn pieces_have_the_bits_of_the_whole_slice() {
        for n in [0, 1, 3, 7, 21, 255, 256, 257, 259, 512, 1003] {
            let xs: Vec<f64> = (0..n)
                .map(|i| -745.0 + 1454.0 * f64::from(i) / 1003.0)
                .collect();
            let mut whole = vec![0.0; xs.len()];
            batch_exp(&mut whole, &xs);
            let half: Vec<f64> = xs.iter().map(|x| 0.5 * x).collect();
            let mut whole_half = vec![0.0; xs.len()];
            batch_exp(&mut whole_half, &half);
            let mut seen = 0;
            exp_in_pieces(
                &xs,
                |x| [x, 0.5 * x],
                |at, [one, two]| {
                    assert_eq!(at.start, seen);
                    seen = at.end;
                    for (i, (one, two)) in at.zip(one.iter().zip(two)) {
                        assert_eq!(one.to_bits(), whole[i].to_bits(), "{n}: {i}");
                        assert_eq!(two.to_bits(), whole_half[i].to_bits(), "{n}: {i}");
                    }
                },
            );
            assert_eq!(seen, xs.len());
        }
    }

    #[test]
    fn batch_exp_empty_slice() {
        let mut dst: Vec<f64> = vec![];
        batch_exp(&mut dst, &[]);
    }

    #[test]
    #[should_panic(expected = "same length")]
    fn batch_exp_length_mismatch_panics() {
        let mut dst = vec![0.0_f64; 3];
        batch_exp(&mut dst, &[1.0, 2.0]);
    }
}
