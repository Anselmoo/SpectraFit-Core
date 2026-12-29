//! Correlated noise with a banded covariance matrix: the factor, the whitening and the condition number
//! against dense linear algebra and closed forms.

use faer::{Mat, Side};
use spectrafit_types::noise::{correlation_condition, BandedFactor};

/// Pseudo-random numbers in −1 to 1 (the generator of Lehmer with the multiplier 48271).
struct Lehmer(u64);

impl Lehmer {
    fn next(&mut self) -> f64 {
        self.0 = self.0 * 48271 % 2_147_483_647;
        self.0 as f64 / 1_073_741_823.5 - 1.0
    }
}

/// The diagonals of `W Wᵀ` for a random lower band matrix `W` whose diagonal lies in 1 to 2 and whose other
/// entries are at most `0.5 / b`: positive definite, with a small condition number.
fn covariance(n: usize, b: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut random = Lehmer(seed);
    let w: Vec<Vec<f64>> = (0..n)
        .map(|_| {
            let diagonal = 1.5 + 0.5 * random.next();
            let others = (0..b).map(|_| 0.5 / b as f64 * random.next());
            std::iter::once(diagonal).chain(others).collect()
        })
        .collect();
    let entry = |i: usize, j: usize| {
        let first = i.saturating_sub(b);
        (first..=j).map(|k| w[i][i - k] * w[j][j - k]).sum()
    };
    (0..=b)
        .map(|d| (0..n - d).map(|j| entry(j + d, j)).collect())
        .collect()
}

fn dense(diagonals: &[Vec<f64>]) -> Mat<f64> {
    let n = diagonals[0].len();
    Mat::from_fn(n, n, |i, j| {
        let d = i.abs_diff(j);
        diagonals.get(d).map_or(0.0, |v| v[i.min(j)])
    })
}

/// The factor and the whitened rows are those of the dense Cholesky factorisation of `faer`.
#[test]
fn banded_cholesky_vs_dense() {
    const N: usize = 200;
    const P: usize = 3;
    for b in [1, 2, 4, 8] {
        let diagonals = covariance(N, b, 34 + b as u64);
        let banded = BandedFactor::new(&diagonals).expect("positive definite");
        let llt = dense(&diagonals).llt(Side::Lower).expect("faer agrees");
        let reference = llt.L();
        let largest = diagonals[0].iter().copied().fold(0.0, f64::max);
        let mut worst = 0.0_f64;
        for i in 0..N {
            for j in 0..=i {
                worst = worst.max((banded.entry(i, j) - reference[(i, j)]).abs());
            }
        }
        assert!(worst <= 1e-13 * largest, "b = {b}: L differs by {worst:e}");

        let mut random = Lehmer(7);
        let rows: Vec<f64> = (0..N * P).map(|_| random.next()).collect();
        let mut want = Mat::from_fn(N, P, |i, c| rows[i * P + c]);
        reference.solve_lower_triangular_in_place(want.as_mut());
        let mut whitened = rows.clone();
        banded.whiten_rows(&mut whitened, P);
        // The norm that a matrix has by its row sums.
        let norm = |entry: &dyn Fn(usize, usize) -> f64| {
            let row = |i| (0..P).map(|c| entry(i, c).abs()).sum::<f64>();
            (0..N).map(row).fold(0.0, f64::max)
        };
        let off = norm(&|i, c| whitened[i * P + c] - want[(i, c)]) / norm(&|i, c| want[(i, c)]);
        assert!(off <= 1e-12, "b = {b}: the rows differ by {off:e}");
        // One that only divides by the pivots is off by the correlations.
        let pivots: Vec<f64> = banded.pivots().collect();
        let undone = norm(&|i, c| rows[i * P + c] / pivots[i] - want[(i, c)]);
        assert!(undone > 0.1, "b = {b}: the data show no correlation");
    }
}

/// The multiply-adds of the factor for `b = 4`, and of the whitening of 10 columns, for `n` points.
fn counted(n: usize) -> [u64; 2] {
    let factor = BandedFactor::new(&covariance(n, 4, 34)).expect("positive definite");
    let mut rows = vec![1.0; n * 10];
    [factor.multiply_adds(), factor.whiten_rows(&mut rows, 10)]
}

/// Ten times the points take ten times the work.
#[test]
fn banded_operations_grow_with_the_points() {
    let (few, many) = (counted(10_000), counted(100_000));
    for (what, few, many) in [("factor", few[0], many[0]), ("whitening", few[1], many[1])] {
        let factor = many as f64 / few as f64;
        assert!((9.5..=10.5).contains(&factor), "{what}: {factor}");
    }
    // Row i has w(w+1)/2 products for the factor, w = min(i, b), and w p for the whitening.
    let first = [1 + 3 + 6, (1 + 2 + 3) * 10];
    let rest = 10_000 - 4;
    assert_eq!(few, [first[0] + rest * 10, first[1] + rest * 40]);
}

/// The times of ten times the points, to be run alone on an idle machine:
/// `cargo test --release -p spectrafit-solver banded_scaling -- --ignored`.
#[test]
#[ignore = "measures time"]
fn banded_scaling() {
    let median = |n: usize| {
        let diagonals = covariance(n, 4, 34);
        let mut times: Vec<f64> = (0..5)
            .map(|_| {
                let mut rows = vec![1.0; n * 10];
                let start = std::time::Instant::now();
                let factor = BandedFactor::new(&diagonals).expect("positive definite");
                factor.whiten_rows(&mut rows, 10);
                std::hint::black_box(&rows);
                start.elapsed().as_secs_f64()
            })
            .collect();
        times.sort_unstable_by(f64::total_cmp);
        times[2]
    };
    let ratio = median(100_000) / median(10_000);
    println!("ratio of the times {ratio}");
    assert!(ratio <= 12.0, "{ratio}");
}

/// A matrix that is not positive definite is refused at the point where it stops being so.
#[test]
fn an_indefinite_matrix_has_no_factor() {
    // The leading 3 x 3 part has the determinant 1 - 0.8^2 - 0.8^2 < 0.
    let refused = BandedFactor::new(&[vec![1.0; 4], vec![0.8; 3]]);
    assert_eq!(refused, Err(2));
    assert_eq!(BandedFactor::new(&[vec![1.0, 0.0]]), Err(1));
    assert_eq!(BandedFactor::new(&[vec![-1.0]]), Err(0));
}

fn condition(diagonals: &[Vec<f64>]) -> f64 {
    let factor = BandedFactor::new(diagonals).expect("positive definite");
    correlation_condition(diagonals, &factor)
}

/// The estimate against the exact value for the noise of linear interpolation half a step off, whose
/// correlation matrix has 1 on the diagonal and 1/2 beside it: its eigenvalues are `1 + cos(kπ/(N+1))`, and
/// its condition number `cot²(π/(2(N+1)))`.
#[test]
fn the_condition_number_of_interpolated_noise_is_that_of_the_closed_form() {
    for n in [2, 10, 100, 1000] {
        let found = condition(&[vec![0.5; n], vec![0.25; n - 1]]);
        let angle = std::f64::consts::FRAC_PI_2 / (n + 1) as f64;
        let exact = angle.tan().powi(-2);
        let ratio = found / exact;
        assert!(
            (0.5..=1.0 + 1e-9).contains(&ratio),
            "N = {n}: {found} of {exact}"
        );
    }
}

/// Pairs of points with the correlation `ρ` have the condition number `(1 + ρ)/(1 − ρ)`, whatever their
/// errors are.
#[test]
fn different_errors_do_not_change_the_condition_number() {
    let rho = 0.6;
    let sigma = |i: usize| 10_f64.powf(i as f64 * 7.0 / 39.0);
    let variances: Vec<f64> = (0..40).map(|i| sigma(i).powi(2)).collect();
    let pairs = |i: usize| if i.is_multiple_of(2) { rho } else { 0.0 };
    let beside = (0..39)
        .map(|i| pairs(i) * sigma(i) * sigma(i + 1))
        .collect();
    let found = condition(&[variances.clone(), beside]);
    assert!((found - 4.0).abs() < 0.05, "{found}");
    // Independent points, with an entry for each neighbour that is zero.
    let found = condition(&[variances, vec![0.0; 39]]);
    assert!((found - 1.0).abs() < 1e-12, "{found}");
}
