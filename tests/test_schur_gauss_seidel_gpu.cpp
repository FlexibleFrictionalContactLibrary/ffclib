// The Schur-complement Gauss-Seidel solver on the GPU (schur_gauss_seidel_gpu.hpp), against the CPU solver with the
// same settings (exit code 77, a skipped test, without a CUDA device):
//   1. the final balance of the Device setup (cuDSS solve with refinement) for a given r: the CPU's (v, lambda);
//   2. the colored, relaxed and Jacobi sweep after 1, 5 and 50 sweeps, with and without Nesterov, both setups, the shared
//      rows by row and by contact (atomic_shared_rows): the CPU's iterates up to rounding (the sums run in another
//      order; the Device setup's Y and rho come from cuDSS);
//   3. converged runs: both converge, with about as many sweeps, to the same r;
//   4. the closed-form sliding point mass; the limits (a sweep limit of 0, invalid settings).

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <ffclib/solver/gpu/schur_gauss_seidel_gpu.hpp>
#include <ffclib/solver/schur_gauss_seidel.hpp>

#include "common.hpp"

namespace {

using test::expect;

double relativeDifference(const ffclib::Vector& a, const ffclib::Vector& b) {
    const double scale = std::max(a.lpNorm<Eigen::Infinity>(), b.lpNorm<Eigen::Infinity>());
    return a.size() != b.size() ? 1 : scale == 0 ? 0 : (a - b).lpNorm<Eigen::Infinity>() / scale;
}

const char* setupName(ffclib::GpuSetup setup) {
    return setup == ffclib::GpuSetup::Device ? "device setup" : "host setup";
}
const char* sweepName(ffclib::Sweep sweep) {
    return sweep == ffclib::Sweep::Colored ? "colored" : sweep == ffclib::Sweep::Relaxed ? "relaxed" : "Jacobi";
}

void testBalance() {
    const ffclib::Problem pb = test::feasibleProblem(30, 120, 20, 7);
    ffclib::Solution guess;
    guess.r = ffclib::Vector::LinSpaced(3 * pb.nc(), 0.1, 1.0);
    ffclib::SchurGaussSeidelSettings st;
    st.sweep = ffclib::Sweep::Colored;
    st.max_sweeps = 0;
    const ffclib::Result cpu = ffclib::schurGaussSeidel(pb, st, &guess);
    for (const ffclib::GpuSetup setup : {ffclib::GpuSetup::Device, ffclib::GpuSetup::Host}) {
        ffclib::GpuSettings gs;
        gs.setup = setup;
        const ffclib::Result res = ffclib::schurGaussSeidelGpu(pb, st, gs, &guess);
        expect(res.iterations == 0 && res.solution.r == guess.r, std::string("no sweep keeps the guess, ") + setupName(setup));
        expect(relativeDifference(res.solution.v, cpu.solution.v) <= 1e-12 && relativeDifference(res.solution.lambda, cpu.solution.lambda) <= 1e-12,
               std::string("final balance = the CPU's, ") + setupName(setup));
    }
}

void testAgainstCpu() {
    struct Case {
        std::string name;
        ffclib::Problem pb;
        ffclib::Law law;
    };
    const std::vector<Case> cases = {
        {"many bodies, convexified law", test::feasibleProblem(30, 120, 20, 7), ffclib::Law::Convexified},
        {"many bodies, Coulomb's law", test::feasibleProblem(30, 120, 20, 7), ffclib::Law::Coulomb},
        {"mixed chain", test::mixedChain(30, 1e-6, 3), ffclib::Law::Coulomb},
    };
    for (const Case& c : cases)
        for (const ffclib::Sweep sweep : {ffclib::Sweep::Colored, ffclib::Sweep::Relaxed, ffclib::Sweep::Jacobi})
            for (const ffclib::GpuSetup setup : {ffclib::GpuSetup::Host, ffclib::GpuSetup::Device})
                for (const bool nesterov : {false, true})
                    for (const bool atomic : {false, true}) {
                        if (atomic && (sweep == ffclib::Sweep::Colored || setup == ffclib::GpuSetup::Device)) continue;  // no shared rows; the setup does not matter
                        ffclib::SchurGaussSeidelSettings st;
                        st.law = c.law;
                        st.sweep = sweep;
                        st.interface_multiplicity = 4;
                        st.nesterov = nesterov;
                        st.threads = 1;
                        ffclib::GpuSettings gs;
                        gs.setup = setup;
                        gs.check_interval = 3;  // batches that end inside the sweep limits
                        gs.atomic_shared_rows = atomic;
                        const std::string what = ", " + c.name + ", " + sweepName(sweep) + ", " + setupName(setup) + (nesterov ? ", Nesterov" : "") + (atomic ? ", atomic shared rows" : "");
                        const double tolerance = setup == ffclib::GpuSetup::Host ? 1e-10 : 1e-8;
                        for (const int sweeps : {1, 5, 50}) {
                            st.atol = 1e-300;
                            st.max_sweeps = sweeps;
                            const ffclib::Result cpu = ffclib::schurGaussSeidel(c.pb, st);
                            const ffclib::Result gpu = ffclib::schurGaussSeidelGpu(c.pb, st, gs);
                            const double difference = relativeDifference(gpu.solution.r, cpu.solution.r);
                            expect(gpu.iterations == sweeps && difference <= tolerance,
                                   "GPU = CPU after " + std::to_string(sweeps) + " sweeps" + what + " (difference " + std::to_string(difference) + ")");
                        }
                        st.atol = 1e-8;
                        st.max_sweeps = 20000;
                        const ffclib::Result cpu = ffclib::schurGaussSeidel(c.pb, st);
                        const ffclib::Result gpu = ffclib::schurGaussSeidelGpu(c.pb, st, gs);
                        std::cout << "converged" << what << ": CPU " << cpu.iterations << " sweeps (" << cpu.status.substr(0, cpu.status.find(' ')) << "), GPU " << gpu.iterations << " sweeps\n";
                        expect(gpu.converged == cpu.converged && std::abs(gpu.iterations - cpu.iterations) <= 2 + cpu.iterations / 10 && relativeDifference(gpu.solution.r, cpu.solution.r) <= 1e-5,
                               "converged run as on the CPU" + what);
                    }
}

void testClosedForm() {
    for (const ffclib::Sweep sweep : {ffclib::Sweep::Colored, ffclib::Sweep::Relaxed, ffclib::Sweep::Jacobi})
        for (const ffclib::GpuSetup setup : {ffclib::GpuSetup::Host, ffclib::GpuSetup::Device}) {
            ffclib::SchurGaussSeidelSettings st;
            st.atol = 1e-12;
            st.sweep = sweep;
            ffclib::GpuSettings gs;
            gs.setup = setup;
            const ffclib::Result res = ffclib::schurGaussSeidelGpu(test::pointMass(test::kSliding), st, gs);
            expect(res.converged && (res.solution.r - Eigen::Vector3d(1, -0.5, 0)).lpNorm<Eigen::Infinity>() <= 1e-10,
                   std::string("sliding contact, Coulomb's law, ") + sweepName(sweep) + ", " + setupName(setup));
        }
}

void testLimits() {
    auto rejects = [](const ffclib::SchurGaussSeidelSettings& st, const ffclib::GpuSettings& gs) {
        try {
            ffclib::schurGaussSeidelGpu(test::feasibleProblem(), st, gs);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    ffclib::SchurGaussSeidelSettings st;
    expect(rejects(st, {}), "the sequential sweep is rejected");
    st.sweep = ffclib::Sweep::Colored;
    st.local_solver = ffclib::LocalSolver::Exact;
    expect(rejects(st, {}), "local solvers other than the projection are rejected");
    st.local_solver = ffclib::LocalSolver::ProjectSoc;
    ffclib::GpuSettings gs;
    gs.check_interval = 0;
    expect(rejects(st, gs), "a check interval of 0 is rejected");
}

// A contact between two masses welded by rows without compliance is rejected by both setups, as on the CPU (the
// Device setup factorizes K in the CPU's order: the rows behind their velocities).
void testBlockedContact() {
    for (const ffclib::GpuSetup setup : {ffclib::GpuSetup::Host, ffclib::GpuSetup::Device}) {
        ffclib::SchurGaussSeidelSettings st;
        st.sweep = ffclib::Sweep::Colored;
        ffclib::GpuSettings gs;
        gs.setup = setup;
        bool blocked = false;
        try {
            ffclib::schurGaussSeidelGpu(test::weldedPair(0, true), st, gs);
        } catch (const std::invalid_argument& e) {
            blocked = std::string(e.what()).find("ill-posed") != std::string::npos;
        }
        expect(blocked, std::string("contact between welded masses rejected, ") + setupName(setup));
        const ffclib::Result res = ffclib::schurGaussSeidelGpu(test::weldedPair(0, false), st, gs);
        expect(res.converged, std::string("the welded pair against the ground, ") + setupName(setup));
    }
}

}  // namespace

int main() {
    if (!ffclib::gpuAvailable()) {
        std::cout << "test_schur_gauss_seidel_gpu: no CUDA device, skipped\n";
        return 77;
    }
    testBalance();
    testAgainstCpu();
    testClosedForm();
    testLimits();
    testBlockedContact();
    return test::finish("test_schur_gauss_seidel_gpu");
}
