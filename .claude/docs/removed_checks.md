# Removed: Ruiz equilibration, sign and size checks of the pivots (2026-12-09)

Implemented on 2026-12-09 and removed the same day (user): they only diagnose bad inputs and enlarge the source without
helping a solver. Kept in the library: the moved ordering (`movedOrder()` in `schur.cpp`), the exception on an exactly
zero pivot, the blocked-contact test of `SchurComplement::delassusBlock()`. Report: `reports/LaTeX/data/perfect_rows.tex`
(sections "The inertia as a check", "Signs are not enough", "Equilibration"); data in `reports/LaTeX/data/perfect_rows/`.
Restore from here if needed.

## Findings

- **Ruiz equilibration** of K does not change W (`(S Hh)^T (S K S)^-1 (S Hh) = Hh^T K^-1 Hh`), hence not the Schur
  Gauss–Seidel iterates (prototype with the scaling inside the factorization: identical sweeps and errors on
  chain_fountain, cilia_walker, rubber_band, slinky, strandbeest). Use: a diagnostic of badly balanced units (ratio of
  the largest to the smallest factor 1e5 chain_fountain … 5e13 cilia_walker), and for factorizations that pick pivots by
  value (MultifrontalLDLT). Scaling the contacts (one factor per contact) leaves the iterates unchanged as well.
- **Sign check.** In the moved ordering (Proposition prop:moved of the report) D_kk > 0 on velocities and D_kk < 0 on
  bilateral rows if the rows without compliance are independent. A wrong sign means K is singular to working precision
  (redundant rows). All 300 files of the six scenes with bilateral rows pass; the perfect net_detailed of the report's
  multifrontal section fails (pivot +8.4e-4 where < 0 is expected).
- **Size (cancellation) check.** A redundant row's pivot is rounding noise of either sign: 10,000 random singular
  3-mass K (rows v2-v1, v3-v1, v3-v2, masses in [0.1, 10], AMD): 3,553 zero pivots, 3,264 wrong signs, 3,183 pass the
  sign check with γ = |d_k| / Σ_j L_kj²|d_j| = 3.5e-18 … 5.6e-15. Well-posed rows without compliance: γ ≥ 1.3e-6
  (strandbeest, printer3d; 0.14 chain_fountain, 0.5 cilia_walker); compliant rows go down to 1.5e-9 legitimately, so
  only rows with C_kk = 0 are tested. Threshold √ε. Cost: one pass over L, 1–3 % of `LdltFactor`
  (`perfect_rows/cancel_cost.txt`). contactRho() on all 550 library files unchanged with it. Unit test with 1,000
  random masses: all reported with it, 684 with the signs alone.
- Without the checks, redundant rows without compliance are detected only when a pivot is exactly zero; otherwise W is
  meaningless (no current scene has redundant rows).

## Code

`schur.hpp`, declaration and documentation:

```cpp
// Symmetric Ruiz equilibration (Ruiz 2001; symmetric form: Knight, Ruiz and Ucar 2014) of a symmetric matrix A given
// by its lower triangle: s > 0 such that every row of S A S, S = diag(s), has its largest absolute entry in
// [1 - tolerance, 1 + tolerance]. Each iteration divides row and column i by the square root of the largest absolute
// entry of row i; it stops at the tolerance or after maxIterations (rows without entries keep s_i = 1). For the
// Delassus matrix the scaling is invisible, B^T A^-1 B = (S B)^T (S A S)^-1 (S B), and so is it for the Schur
// Gauss-Seidel iteration, which sees only W; the spread of s shows how far the units of a problem are from balanced.
Vector ruizScaling(const CSC& lowerA, double tolerance, int maxIterations);

// in class LdltFactor, private:
    // Throws if the pivot d_k of a row with a zero diagonal entry is below sqrt(eps) times the size of its updates.
    void checkCancellation(const CSC& lowerA, const Vector& d) const;
```

Documentation of the checks (the "Factorization" paragraph of `schur.hpp`):

```
// ... A zero pivot or one of the wrong sign means that K is singular to working precision: linearly dependent rows
// without compliance (redundant constraints); the constructor throws. Rounding can leave the right sign on such a
// pivot: for a row without compliance d_k = -sum_{j<k} L_kj^2 d_j, and for dependent rows the terms cancel to rounding
// noise. The constructor therefore also throws if
//
//   |d_k| < sqrt(eps) sum_{j<k} L_kj^2 |d_j|       (C_kk = 0),
//
// one pass over L. Only rows without compliance are tested: a compliant row's pivot is small when its compliance is.
// On the CardilloCxx problems the ratio is >= 1e-6 for every row without compliance; for dependent rows it is
// rounding noise, below 1e-14.
```

`schur.cpp` (needs `<cmath>`, `<cstdio>`, `<limits>`, `<string>`):

```cpp
Vector ruizScaling(const CSC& lowerA, double tolerance, int maxIterations) {
    Vector s = Vector::Ones(lowerA.rows());
    Vector rowMax(lowerA.rows());
    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        rowMax.setZero();
        for (int j = 0; j < lowerA.outerSize(); ++j)
            for (CSC::InnerIterator it(lowerA, j); it; ++it) {
                const double a = std::abs(s[it.row()] * it.value() * s[j]);
                rowMax[it.row()] = std::max(rowMax[it.row()], a);
                rowMax[j] = std::max(rowMax[j], a);
            }
        bool balanced = true;
        for (Eigen::Index i = 0; i < s.size(); ++i)
            if (rowMax[i] > 0) {
                balanced = balanced && std::abs(rowMax[i] - 1) <= tolerance;
                s[i] /= std::sqrt(rowMax[i]);
            }
        if (balanced) break;
    }
    return s;
}

// anonymous namespace
[[noreturn]] void throwSingular(const std::string& pivot) {
    throw std::invalid_argument("ffclib LDL^T: " + pivot +
                                ": the matrix is singular to working precision (for K = [M, G; G^T, -C]: rows without compliance that are linearly dependent, i.e. redundant "
                                "constraints)");
}

void LdltFactor::checkCancellation(const CSC& lowerA, const Vector& d) const {
    const Vector diagonal = lowerA.diagonal();
    if ((diagonal.array() != 0).all()) return;
    // terms[k] = sum_{j<k} L_kj^2 |d_j|: the size of the updates whose sum is the pivot d_k of a row with a zero diagonal.
    const CSC& L = matrixL();
    Vector terms = Vector::Zero(d.size());
    for (int j = 0; j < L.outerSize(); ++j)
        for (CSC::InnerIterator it(L, j); it; ++it)
            if (it.row() > j) terms[it.row()] += it.value() * it.value() * std::abs(d[j]);
    static const double kCancellation = std::sqrt(std::numeric_limits<double>::epsilon());
    for (Eigen::Index i = 0; i < d.size(); ++i) {
        if (diagonal[i] != 0) continue;
        const int k = m_permutation[i];
        if (std::abs(d[k]) < kCancellation * terms[k]) {
            char text[200];
            std::snprintf(text, sizeof text, "the pivot of row %ld (zero diagonal) is %.3e, %.1e of the size of its updates (< sqrt(eps))", static_cast<long>(i), d[k],
                          std::abs(d[k]) / terms[k]);
            throwSingular(text);
        }
    }
}

// in LdltFactor::LdltFactor, after m_ldlt.compute(...):
    if (m_ldlt.info() != Eigen::Success) throwSingular("a zero pivot");
    const Vector d = m_ldlt.vectorD();
    for (Eigen::Index i = 0; i < d.size(); ++i) {
        const double pivot = d[m_permutation[i]];
        if (lowerA.coeff(i, i) > 0 ? !(pivot > 0) : !(pivot < 0)) {
            char text[160];
            std::snprintf(text, sizeof text, "the pivot of row %ld is %.3e, expected %s", static_cast<long>(i), pivot, lowerA.coeff(i, i) > 0 ? "> 0" : "< 0");
            throwSingular(text);
        }
    }
    checkCancellation(lowerA, d);
    m_inverseD = d.cwiseInverse();
```

`examples/solve.cpp` (`--equilibration`, a switch; needs `<ffclib/schur.hpp>`):

```cpp
// help text
"  --equilibration        print the symmetric Ruiz scaling of K = [M, G; G^T, -C]: the range of the\n"
"                         scale factors of the velocities and of the bilateral rows (a large spread:\n"
"                         badly balanced units); a diagnostic, the solvers do not use it; a switch\n"
"                         without value\n"

// The symmetric Ruiz scaling s of K (schur.hpp: S K S has rows with largest entry one): the ranges of s over the
// velocities and over the bilateral rows. The scaling stops when every row is within kTolerance of one; a diagnostic
// needs no more, and it takes about log2(log(spread) / kTolerance) iterations, far below kMaxIterations.
void printEquilibration(const ffclib::Problem& pb) {
    const double kTolerance = 1e-3;
    const int kMaxIterations = 50;
    const ffclib::Vector s = ffclib::ruizScaling(ffclib::kktMatrix(pb), kTolerance, kMaxIterations);
    std::printf("Ruiz equilibration of K: scale factors of the velocities %.1e .. %.1e", s.head(pb.nv()).minCoeff(), s.head(pb.nv()).maxCoeff());
    if (pb.nb() > 0) std::printf(", of the bilateral rows %.1e .. %.1e", s.tail(pb.nb()).minCoeff(), s.tail(pb.nb()).maxCoeff());
    std::printf(" (largest / smallest %.1e)\n", s.maxCoeff() / s.minCoeff());
}

// option parsing: bool equilibration = false; ... if (arg == "--equilibration") { equilibration = true; continue; }
// after reading the file: if (equilibration) printEquilibration(pb);
```

`tests/test_ordering.cpp` (`testFactor()` still checks the signs of D in the moved ordering, as a test of the
ordering, not of the input):

```cpp
// Three masses and the rows without compliance v2 - v1, v3 - v1 and v3 - v2, the third the difference of the first
// two: K is singular, and every ordering meets a zero pivot or one of the wrong sign. Without the third row K is
// nonsingular and factorized.
void testRedundantRows() {
    auto kktOf = [](int rows, const double(&masses)[3]) {
        const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        std::vector<Eigen::Triplet<double>> t = {{0, 0, masses[0]}, {1, 1, masses[1]}, {2, 2, masses[2]}};
        for (int k = 0; k < rows; ++k) {
            t.emplace_back(3 + k, pairs[k][0], -1.0);
            t.emplace_back(3 + k, pairs[k][1], 1.0);
        }
        ffclib::CSC K(3 + rows, 3 + rows);
        K.setFromTriplets(t.begin(), t.end());
        return K;
    };
    auto singular = [](const ffclib::CSC& K, ffclib::Ordering ordering) {
        try {
            ffclib::LdltFactor factor(K, ordering);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    const double simple[3] = {1, 2, 4};
    for (const auto& [ordering, name] : orderings()) {
        expect(singular(kktOf(3, simple), ordering), name + ": linearly dependent rows without compliance are reported");
        const ffclib::LdltFactor independent(kktOf(2, simple), ordering);
        expect((independent.inverseD().array() != 0).all(), name + ": independent rows without compliance are factorized");
    }
    // Random masses: the pivot of the dependent row is rounding noise, often of the expected sign (about a third of the
    // cases); the cancellation test reports these too.
    std::mt19937 random(5);
    std::uniform_real_distribution<double> mass(0.1, 10.0);
    int reported = 0, factorized = 0;
    const int cases = 1000;
    for (int i = 0; i < cases; ++i) {
        const double masses[3] = {mass(random), mass(random), mass(random)};
        reported += singular(kktOf(3, masses), ffclib::Ordering::AMD);
        factorized += !singular(kktOf(2, masses), ffclib::Ordering::AMD);
    }
    expect(reported == cases && factorized == cases, "random masses: every dependent set of rows reported, every independent one factorized (" +
                                                         std::to_string(reported) + ", " + std::to_string(factorized) + " of " + std::to_string(cases) + ")");
}

// The KKT matrix of a random problem with rows and columns scaled by 10^-6 .. 10^6: after ruizScaling() every row of
// S K S has its largest entry within the tolerance of one.
void testRuizScaling() {
    const ffclib::CSC K = kkt(test::randomRecord(6, 8, 10, true, true, 11).problem);
    const int n = static_cast<int>(K.rows());
    ffclib::Vector bad(n);
    for (int i = 0; i < n; ++i) bad[i] = std::pow(10.0, -6 + 12.0 * i / (n - 1));
    ffclib::CSC badK = K;
    for (int j = 0; j < n; ++j)
        for (ffclib::CSC::InnerIterator it(badK, j); it; ++it) it.valueRef() *= bad[it.row()] * bad[j];
    const double tolerance = 1e-6;
    const ffclib::Vector s = ffclib::ruizScaling(badK, tolerance, 100);
    const Eigen::MatrixXd scaled = s.asDiagonal() * Eigen::MatrixXd(ffclib::CSC(badK.selfadjointView<Eigen::Lower>())) * s.asDiagonal();
    const Eigen::VectorXd rowMax = scaled.cwiseAbs().rowwise().maxCoeff();
    expect((rowMax.array() - 1).abs().maxCoeff() <= tolerance && (s.array() > 0).all(), "Ruiz scaling: every row of S K S has its largest entry at one");
}
```
