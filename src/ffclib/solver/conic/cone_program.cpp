#include <ffclib/solver/conic/cone_program.hpp>

#include <stdexcept>

namespace ffclib {

namespace {

using Triplets = std::vector<Eigen::Triplet<double>>;

// Number of rows of the cone of contact c.
int coneRows(const Problem& pb, int c) {
    return pb.mu[c] > 0 ? 3 : 1;
}

}  // namespace

bool actsOnVelocity(const Problem& pb, int c) {
    for (int j = 0; j < 3; ++j)
        for (CSC::InnerIterator it(pb.H, 3 * c + j); it; ++it)
            if (it.value() != 0) return true;
    return false;
}

ConeProgram coneProgram(const Problem& pb, const Vector& rho) {
    if (rho.size() != pb.nc()) throw std::invalid_argument("ffclib: rho does not match the problem");
    const int nv = pb.nv(), nb = pb.nb();
    ConeProgram cp;
    // The contacts in the order of their cones: those without friction, then those with friction.
    for (const bool frictional : {false, true})
        for (int c = 0; c < pb.nc(); ++c)
            if (actsOnVelocity(pb, c) && (pb.mu[c] > 0) == frictional) cp.contacts.push_back(c);

    // pi_k for every bilateral row with a nonzero column of C; -1 otherwise.
    std::vector<int> pi(static_cast<std::size_t>(nb), -1);
    int npi = 0;
    for (int k = 0; k < nb; ++k)
        for (CSC::InnerIterator it(pb.C, k); it; ++it)
            if (it.value() != 0) {
                pi[k] = npi++;
                break;
            }

    Triplets P, A;
    for (int j = 0; j < nv; ++j)
        for (CSC::InnerIterator it(pb.M, j); it; ++it)
            if (it.row() <= j) P.emplace_back(static_cast<int>(it.row()), j, it.value());
    for (int k = 0; k < nb; ++k)
        for (CSC::InnerIterator it(pb.C, k); it; ++it)
            if (it.row() <= k && it.value() != 0) P.emplace_back(nv + pi[it.row()], nv + pi[k], it.value());

    int rows = nb;
    for (int c : cp.contacts) rows += coneRows(pb, c);
    cp.b.resize(rows);
    // Zero rows: row k is column k of G and the entries C_kl of the rows l with pi_l.
    for (int k = 0; k < nb; ++k)
        for (CSC::InnerIterator it(pb.G, k); it; ++it) A.emplace_back(k, static_cast<int>(it.row()), it.value());
    for (int l = 0; l < nb; ++l)
        for (CSC::InnerIterator it(pb.C, l); it; ++it)
            if (it.value() != 0) A.emplace_back(static_cast<int>(it.row()), nv + pi[l], it.value());
    cp.b.head(nb) = -pb.b;
    // Contact rows: -s H_cj^T v + s_row = s w_cj with the scale s = sigma_c (times mu_c for the tangential rows).
    cp.sigma = rho.cwiseSqrt();
    int row = nb;
    auto contactRow = [&](int c, int j, double scale) {
        for (CSC::InnerIterator it(pb.H, 3 * c + j); it; ++it) A.emplace_back(row, static_cast<int>(it.row()), -scale * it.value());
        cp.b[row++] = scale * pb.w[3 * c + j];
    };
    for (int c : cp.contacts) {
        contactRow(c, 0, cp.sigma[c]);
        for (int j = 1; j < coneRows(pb, c); ++j) contactRow(c, j, cp.sigma[c] * pb.mu[c]);
    }

    cp.P.resize(nv + npi, nv + npi);
    cp.P.setFromTriplets(P.begin(), P.end());
    cp.A.resize(rows, nv + npi);
    cp.A.setFromTriplets(A.begin(), A.end());
    cp.q = Vector::Zero(nv + npi);
    cp.q.head(nv) = -pb.f;
    cp.dims.zero = nb;
    for (int c : cp.contacts) {
        if (coneRows(pb, c) == 1)
            ++cp.dims.nonneg;
        else
            cp.dims.soc.push_back(3);
    }
    return cp;
}

Solution solutionFromConeProgram(const Problem& pb, const ConeProgram& cp, const Vector& x, const Vector& z) {
    const int nb = pb.nb();
    if (x.size() < pb.nv() || z.size() != cp.A.rows()) throw std::invalid_argument("ffclib: x or z does not match the cone program");
    const Vector lambda = -z.head(nb);
    Vector r = Vector::Zero(3 * pb.nc());
    int row = nb;
    for (int c : cp.contacts) {
        r[3 * c] = cp.sigma[c] * z[row++];
        for (int j = 1; j < coneRows(pb, c); ++j) r[3 * c + j] = cp.sigma[c] * pb.mu[c] * z[row++];
    }
    return {x.head(pb.nv()), r, lambda};
}

ConeProgram dualProgram(const ConeProgram& cp) {
    const int n = static_cast<int>(cp.A.cols()), m = static_cast<int>(cp.A.rows()), nz = cp.dims.zero;
    Triplets P, A;
    for (int j = 0; j < n; ++j)
        for (CSC::InnerIterator it(cp.P, j); it; ++it) {
            const int i = static_cast<int>(it.row());
            P.emplace_back(i, j, it.value());  // upper triangle, as cp.P
            A.emplace_back(i, j, it.value());  // zero rows: P x, both triangles
            if (i != j) A.emplace_back(j, i, it.value());
        }
    for (int j = 0; j < n; ++j)
        for (CSC::InnerIterator it(cp.A, j); it; ++it) A.emplace_back(j, n + static_cast<int>(it.row()), it.value());  // A'z
    for (int i = nz; i < m; ++i) A.emplace_back(n + i - nz, n + i, -1.0);                                              // -z_K + s = 0

    ConeProgram dual;
    dual.P.resize(n + m, n + m);
    dual.P.setFromTriplets(P.begin(), P.end());
    dual.A.resize(n + m - nz, n + m);
    dual.A.setFromTriplets(A.begin(), A.end());
    dual.q = Vector::Zero(n + m);
    dual.q.tail(m) = cp.b;
    dual.b = Vector::Zero(n + m - nz);
    dual.b.head(n) = -cp.q;
    dual.dims.zero = n;
    dual.dims.nonneg = cp.dims.nonneg;
    dual.dims.soc = cp.dims.soc;
    return dual;
}

ConeProgram reducedDualProgram(const Problem& pb, const ConeProgram& cp) {
    const int nv = pb.nv(), nb = pb.nb(), mK = static_cast<int>(cp.A.rows()) - nb;
    const int n = nv + nb + mK;
    Triplets P, A;
    for (int j = 0; j < nv; ++j)
        for (CSC::InnerIterator it(pb.M, j); it; ++it) {
            if (it.row() <= j) P.emplace_back(static_cast<int>(it.row()), j, it.value());
            A.emplace_back(static_cast<int>(it.row()), j, it.value());  // M v
        }
    for (int k = 0; k < nb; ++k) {
        for (CSC::InnerIterator it(pb.C, k); it; ++it)
            if (it.row() <= k && it.value() != 0) P.emplace_back(nv + static_cast<int>(it.row()), nv + k, it.value());
        for (CSC::InnerIterator it(pb.G, k); it; ++it) A.emplace_back(static_cast<int>(it.row()), nv + k, -it.value());  // -G lambda
    }
    // -sigma_c H_c S_c t_c: the transposed cone rows of cp, which act on v only.
    for (int j = 0; j < nv; ++j)
        for (CSC::InnerIterator it(cp.A, j); it; ++it)
            if (it.row() >= nb) A.emplace_back(j, nv + nb + static_cast<int>(it.row()) - nb, it.value());
    for (int i = 0; i < mK; ++i) A.emplace_back(nv + i, nv + nb + i, -1.0);  // -t + s = 0

    ConeProgram reduced;
    reduced.P.resize(n, n);
    reduced.P.setFromTriplets(P.begin(), P.end());
    reduced.A.resize(nv + mK, n);
    reduced.A.setFromTriplets(A.begin(), A.end());
    reduced.q = Vector::Zero(n);
    reduced.q.segment(nv, nb) = pb.b;
    reduced.q.tail(mK) = cp.b.tail(mK);  // sigma_c S_c w_c
    reduced.b = Vector::Zero(nv + mK);
    reduced.b.head(nv) = pb.f;
    reduced.dims.zero = nv;
    reduced.dims.nonneg = cp.dims.nonneg;
    reduced.dims.soc = cp.dims.soc;
    reduced.sigma = cp.sigma;
    reduced.contacts = cp.contacts;
    return reduced;
}

Solution solutionFromConeProgram(const Problem& pb, const ConeProgram& cp, ConicForm form, const Vector& x, const Vector& z) {
    if (form == ConicForm::Primal) return solutionFromConeProgram(pb, cp, x, z);
    if (form == ConicForm::ReducedDual) {
        const int nv = pb.nv(), nb = pb.nb();
        const Eigen::Index mK = cp.A.rows() - nb;
        if (x.size() != nv + nb + mK) throw std::invalid_argument("ffclib: x does not match the reduced dual cone program");
        Vector zp(cp.A.rows());  // cp's duals: -lambda on the zero rows, t on the cone rows
        zp.head(nb) = -x.segment(nv, nb);
        zp.tail(mK) = x.tail(mK);
        return solutionFromConeProgram(pb, cp, x.head(nv), zp);
    }
    const Eigen::Index n = cp.A.cols(), m = cp.A.rows();
    if (x.size() != n + m) throw std::invalid_argument("ffclib: x does not match the dual cone program");
    return solutionFromConeProgram(pb, cp, x.head(n), x.tail(m));
}

}  // namespace ffclib
