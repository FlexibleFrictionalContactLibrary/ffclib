// Reads a problem, solves it and prints the errors of the solution (and of the solution stored in the file, if
// any): balance (momentum units), bilateral rows and contacts with both laws (velocity units), error.hpp.
//
//   ffclib_solve FILE [options]     (ffclib_solve --help lists the options)
//
// Exit status: 0 converged, 1 not converged or an error (e.g. an unreadable file, a zero pivot of the KKT matrix, a contact
// blocked by the bilateral rows), 2 invalid usage (also an invalid number).

#include <algorithm>
#include <cstdio>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ffclib/error.hpp>
#include <ffclib/io.hpp>
#include <ffclib/solver/conic/cone_program.hpp>
#include <ffclib/solver/gauss_seidel.hpp>
#include <ffclib/solver/gpu/schur_gauss_seidel_gpu.hpp>  // its functions exist with FFCLIB_WITH_CUDA
#include <ffclib/solver/schur_gauss_seidel.hpp>
#ifdef FFCLIB_WITH_CLARABEL
#include <ffclib/solver/conic/clarabel.hpp>
#endif
#ifdef FFCLIB_WITH_SCS
#include <ffclib/solver/conic/scs.hpp>
#endif
#ifdef FFCLIB_WITH_QOCO
#include <ffclib/solver/conic/qoco.hpp>
#endif
#ifdef FFCLIB_WITH_CONICXX
#include <ffclib/solver/conic/conicxx.hpp>
#endif
#ifdef FFCLIB_WITH_CUOPT
#include <ffclib/solver/conic/cuopt.hpp>
#endif

namespace {

// The usage and the options, with the solvers of this build.
void printHelp(std::FILE* stream, const char* program) {
    std::fprintf(stream,
                 "usage: %s FILE [options]\n"
                 "\n"
                 "Reads a frictional contact problem (HDF5), solves it and prints the errors of the solution and of the\n"
                 "solution stored in the file, if any: balance (momentum units), bilateral rows and contacts with both\n"
                 "laws (velocity units).\n"
                 "\n"
                 "options:\n"
                 "  --solver NAME          schur-gauss-seidel-project-soc (default),\n"
                 "                         schur-gauss-seidel-project-alart-curnier, schur-gauss-seidel-exact-quartic,\n"
                 "                         gauss-seidel",
                 program);
#ifdef FFCLIB_WITH_CLARABEL
    std::fprintf(stream, ", clarabel");
#endif
#ifdef FFCLIB_WITH_SCS
    std::fprintf(stream, ", scs");
#endif
#ifdef FFCLIB_WITH_QOCO
    std::fprintf(stream, ", qoco");
#endif
#ifdef FFCLIB_WITH_CONICXX
    std::fprintf(stream, ", conicxx");
#endif
#ifdef FFCLIB_WITH_CUOPT
    std::fprintf(stream, ", cuopt");
#endif
#ifdef FFCLIB_WITH_CUDA
    std::fprintf(stream, ", schur-gauss-seidel-gpu");
#endif
    std::fprintf(stream,
                 "\n"
                 "                           schur-gauss-seidel-*: Gauss-Seidel on the contacts, bilateral rows eliminated\n"
                 "                             exactly at every contact update; local solver project-soc (one\n"
                 "                             projection onto the friction cone), project-alart-curnier (normal and\n"
                 "                             tangential part projected separately; Coulomb's law only) or\n"
                 "                             exact-quartic (the exact solution)\n"
                 "                           schur-gauss-seidel-gpu (as built): project-soc on a CUDA device, with the\n"
                 "                             colored (default), relaxed or jacobi sweep\n"
                 "                           gauss-seidel: naive projected Gauss-Seidel on contacts and bilateral rows\n"
                 "                           conic solvers (as built): the convexified law\n"
                 "  --atol A               absolute tolerance of the solver's own stopping test\n"
                 "  --rtol R               relative tolerance of the solver's own stopping test\n"
                 "  --max-iterations N     sweeps (Gauss-Seidel solvers) or iterations (conic solvers)\n"
                 "  --law coulomb|convexified\n"
                 "                         friction law of the Gauss-Seidel solvers (default coulomb)\n"
                 "  --relaxation W         relaxation of the Gauss-Seidel solvers, 0 < W < 2 (default 1)\n"
                 "  --ordering amd|nd|metis\n"
                 "                         fill-reducing ordering of the schur-* solvers (default nd)\n"
                 "  --sweep sequential|colored|relaxed|jacobi\n"
                 "                         order of the contact visits of the schur-* solvers: one after another\n"
                 "                         (default); color by color with the contacts of a color in parallel (colored:\n"
                 "                         the same iterates as the sequential sweep in color order; relaxed: colors\n"
                 "                         that may share interface rows, with a smaller step); or all contacts at\n"
                 "                         once (jacobi, step 1 / L)\n"
                 "  --threads N            threads of the parallel sweeps (default 0: OMP_NUM_THREADS; a build without\n"
                 "                         OpenMP runs serially)\n"
                 "  --interface-multiplicity N\n"
                 "                         relaxed sweep: rows shared by more than N contacts do not separate the\n"
                 "                         colors (default 64)\n"
                 "  --step-bound S         relaxed and jacobi sweeps: relaxation of a group of coupled contacts\n"
                 "                         min(W, S / L_chi), 0 < S < 2 (default 1)\n"
                 "  --no-nesterov          switch off Nesterov's extrapolation between the sweeps (Gauss-Seidel solvers,\n"
                 "                         on by default); a switch without value\n"
                 "  --form primal|dual|reduced-dual\n"
                 "                         the program the conic solvers get: the cone program (velocity form), its\n"
                 "                         dual (v and the percussions as variables), or the dual without the copies\n"
                 "                         of the compliant multipliers; default primal (cuopt: dual; it takes\n"
                 "                         dual or reduced-dual)\n"
                 "  --gpu-setup host|device\n"
                 "                         schur-gauss-seidel-gpu: factorization and Y by the CPU, copied to the\n"
                 "                         device (default), or by cuDSS on the device (much slower)\n"
                 "  --check-interval N     schur-gauss-seidel-gpu: sweeps between two reads of the device's state\n"
                 "                         (default 10)\n"
                 "  --no-graphs            schur-gauss-seidel-gpu: launch the kernels one by one, without CUDA graphs\n"
                 "  --timings              schur-gauss-seidel-gpu: print the timings as \"name value\" lines\n"
                 "  --cold                 start from zero instead of the file's first guess (Gauss-Seidel solvers);\n"
                 "                         a switch without value\n"
                 "  --out FILE             write the problem with the new solution to FILE\n"
                 "  --help                 print this help\n");
}

// An invalid command line (exit status 2).
struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The program; main() turns an exception into a message and exit status 1 (2 for a UsageError).
int run(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
            printHelp(stdout, argv[0]);
            return 0;
        }
    if (argc < 2 || std::string(argv[1]).rfind("--", 0) == 0) {
        std::fprintf(stderr, "missing FILE\n\n");
        printHelp(stderr, argv[0]);
        return 2;
    }
    std::string name = "schur-gauss-seidel-project-soc", out;
    ffclib::GaussSeidelSettings gs;
    ffclib::ConicSettings conic;
    bool formGiven = false;  // cuopt's default form is dual, not primal
    bool cold = false;
    ffclib::Ordering ordering = ffclib::Ordering::NestedDissection;
    ffclib::Sweep sweep = ffclib::Sweep::Sequential;
    int threads = 0, interfaceMultiplicity = ffclib::SchurGaussSeidelSettings{}.interface_multiplicity;
    double stepBound = ffclib::SchurGaussSeidelSettings{}.step_bound;
    // schur-gauss-seidel-gpu (unused in a build without CUDA)
    std::string gpuSetup = "host";
    [[maybe_unused]] int checkInterval = ffclib::GpuSettings{}.check_interval;
    [[maybe_unused]] bool graphs = true, timings = false;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const char* value = i + 1 < argc ? argv[i + 1] : "";
        if (arg == "--cold") {
            cold = true;
            continue;
        }
        if (arg == "--no-nesterov") {
            gs.nesterov = false;
            continue;
        }
        if (arg == "--no-graphs") {
            graphs = false;
            continue;
        }
        if (arg == "--timings") {
            timings = true;
            continue;
        }
        static const std::vector<std::string> kValued = {"--solver",   "--atol",  "--rtol",    "--max-iterations",         "--out",        "--law",       "--relaxation",    "--form",
                                                         "--ordering", "--sweep", "--threads", "--interface-multiplicity", "--step-bound", "--gpu-setup", "--check-interval"};
        if (std::find(kValued.begin(), kValued.end(), arg) == kValued.end()) {
            if (arg.rfind("--", 0) != 0)
                std::fprintf(stderr, "unexpected argument %s (the switches --cold and --no-nesterov take no value)\n\n", arg.c_str());
            else
                std::fprintf(stderr, "unknown option %s\n\n", arg.c_str());
            printHelp(stderr, argv[0]);
            return 2;
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for option %s\n\n", arg.c_str());
            printHelp(stderr, argv[0]);
            return 2;
        }
        // A number that std::stod / std::stoi cannot read (std::invalid_argument, std::out_of_range) is a usage error.
        auto number = [&](auto convert) {
            try {
                return convert(std::string(value));
            } catch (const std::logic_error&) {
                throw UsageError("invalid value " + std::string(value) + " for option " + arg);
            }
        };
        if (arg == "--solver")
            name = value;
        else if (arg == "--atol")
            gs.atol = conic.atol = number([](const std::string& v) { return std::stod(v); });
        else if (arg == "--rtol")
            gs.rtol = conic.rtol = number([](const std::string& v) { return std::stod(v); });
        else if (arg == "--max-iterations")
            gs.max_sweeps = conic.max_iterations = number([](const std::string& v) { return std::stoi(v); });
        else if (arg == "--out")
            out = value;
        else if (arg == "--law") {
            if (std::string(value) != "coulomb" && std::string(value) != "convexified") {
                std::fprintf(stderr, "unknown law %s\n\n", value);
                printHelp(stderr, argv[0]);
                return 2;
            }
            gs.law = std::string(value) == "convexified" ? ffclib::Law::Convexified : ffclib::Law::Coulomb;
        } else if (arg == "--form") {
            if (std::string(value) != "primal" && std::string(value) != "dual" && std::string(value) != "reduced-dual") {
                std::fprintf(stderr, "unknown form %s\n\n", value);
                printHelp(stderr, argv[0]);
                return 2;
            }
            formGiven = true;
            conic.form = std::string(value) == "dual" ? ffclib::ConicForm::Dual : std::string(value) == "reduced-dual" ? ffclib::ConicForm::ReducedDual : ffclib::ConicForm::Primal;
        } else if (arg == "--ordering") {
            if (std::string(value) != "amd" && std::string(value) != "nd" && std::string(value) != "metis") {
                std::fprintf(stderr, "unknown ordering %s\n\n", value);
                printHelp(stderr, argv[0]);
                return 2;
            }
            ordering = std::string(value) == "amd" ? ffclib::Ordering::AMD : std::string(value) == "metis" ? ffclib::Ordering::METIS : ffclib::Ordering::NestedDissection;
        } else if (arg == "--sweep") {
            static const std::vector<std::pair<std::string, ffclib::Sweep>> kSweeps = {{"sequential", ffclib::Sweep::Sequential},
                                                                                       {"colored", ffclib::Sweep::Colored},
                                                                                       {"relaxed", ffclib::Sweep::Relaxed},
                                                                                       {"jacobi", ffclib::Sweep::Jacobi}};
            const auto found = std::find_if(kSweeps.begin(), kSweeps.end(), [&](const auto& entry) { return entry.first == value; });
            if (found == kSweeps.end()) {
                std::fprintf(stderr, "unknown sweep %s\n\n", value);
                printHelp(stderr, argv[0]);
                return 2;
            }
            sweep = found->second;
        } else if (arg == "--threads")
            threads = number([](const std::string& v) { return std::stoi(v); });
        else if (arg == "--interface-multiplicity")
            interfaceMultiplicity = number([](const std::string& v) { return std::stoi(v); });
        else if (arg == "--step-bound")
            stepBound = number([](const std::string& v) { return std::stod(v); });
        else if (arg == "--gpu-setup") {
            gpuSetup = value;
            if (gpuSetup != "device" && gpuSetup != "host") {
                std::fprintf(stderr, "unknown GPU setup %s\n\n", value);
                printHelp(stderr, argv[0]);
                return 2;
            }
        } else if (arg == "--check-interval")
            checkInterval = number([](const std::string& v) { return std::stoi(v); });
        else if (arg == "--relaxation")
            gs.relaxation = number([](const std::string& v) { return std::stod(v); });
        else {
            std::fprintf(stderr, "unknown option %s\n\n", arg.c_str());
            printHelp(stderr, argv[0]);
            return 2;
        }
        ++i;
    }

    auto schurSettings = [&](ffclib::LocalSolver local) {
        ffclib::SchurGaussSeidelSettings schur;
        schur.law = gs.law;
        schur.atol = gs.atol;
        schur.rtol = gs.rtol;
        schur.max_sweeps = gs.max_sweeps;
        schur.relaxation = gs.relaxation;
        schur.local_solver = local;
        schur.ordering = ordering;
        schur.nesterov = gs.nesterov;
        schur.sweep = sweep;
        schur.threads = threads;
        schur.interface_multiplicity = interfaceMultiplicity;
        schur.step_bound = stepBound;
        return schur;
    };

    // The solvers of this build: a problem and a starting point (used by the Gauss-Seidel solvers) to a result.
    using Solve = std::function<ffclib::Result(const ffclib::Problem&, const ffclib::Solution*)>;
    auto schurSolver = [&](ffclib::LocalSolver local) {
        return Solve([&, local](const ffclib::Problem& pb, const ffclib::Solution* guess) { return ffclib::schurGaussSeidel(pb, schurSettings(local), guess); });
    };
    const std::vector<std::pair<std::string, Solve>> solvers = {
        {"schur-gauss-seidel-project-soc", schurSolver(ffclib::LocalSolver::ProjectSoc)},
        {"schur-gauss-seidel-project-alart-curnier", schurSolver(ffclib::LocalSolver::ProjectAlartCurnier)},
        {"schur-gauss-seidel-exact-quartic", schurSolver(ffclib::LocalSolver::Exact)},
        {"gauss-seidel", [&](const ffclib::Problem& pb, const ffclib::Solution* guess) { return ffclib::gaussSeidel(pb, gs, guess); }},
#ifdef FFCLIB_WITH_CLARABEL
        {"clarabel", [&](const ffclib::Problem& pb, const ffclib::Solution*) { return ffclib::clarabel(pb, conic); }},
#endif
#ifdef FFCLIB_WITH_SCS
        {"scs", [&](const ffclib::Problem& pb, const ffclib::Solution*) { return ffclib::scs(pb, conic); }},
#endif
#ifdef FFCLIB_WITH_QOCO
        {"qoco", [&](const ffclib::Problem& pb, const ffclib::Solution*) { return ffclib::qoco(pb, conic); }},
#endif
#ifdef FFCLIB_WITH_CONICXX
        {"conicxx", [&](const ffclib::Problem& pb, const ffclib::Solution*) { return ffclib::conicxx(pb, conic); }},
#endif
#ifdef FFCLIB_WITH_CUDA
        {"schur-gauss-seidel-gpu",
         [&](const ffclib::Problem& pb, const ffclib::Solution* guess) {
             ffclib::GpuSettings gpu;
             gpu.setup = gpuSetup == "device" ? ffclib::GpuSetup::Device : ffclib::GpuSetup::Host;
             gpu.check_interval = checkInterval;
             gpu.cuda_graphs = graphs;
             ffclib::SchurGaussSeidelSettings settings = schurSettings(ffclib::LocalSolver::ProjectSoc);
             if (settings.sweep == ffclib::Sweep::Sequential) settings.sweep = ffclib::Sweep::Colored;
             ffclib::GpuTimings timing;
             const ffclib::Result res = ffclib::schurGaussSeidelGpu(pb, settings, gpu, guess, &timing);
             if (timings) std::printf("%s", ffclib::timingReport(timing).c_str());
             return res;
         }},
#endif
#ifdef FFCLIB_WITH_CUOPT
        {"cuopt",
         [&](const ffclib::Problem& pb, const ffclib::Solution*) {
             ffclib::ConicSettings settings = conic;
             if (!formGiven) settings.form = ffclib::ConicForm::Dual;
             return ffclib::cuopt(pb, settings);
         }},
#endif
    };
    const Solve* solve = nullptr;
    for (const auto& [solverName, function] : solvers)
        if (solverName == name) solve = &function;
    if (!solve) {
        std::fprintf(stderr, "unknown solver %s\n\n", name.c_str());
        printHelp(stderr, argv[0]);
        return 2;
    }
    if (name == "cuopt" && formGiven && conic.form == ffclib::ConicForm::Primal) {
        std::fprintf(stderr, "cuopt takes --form dual or reduced-dual (it returns no duals, so the percussions must be variables)\n");
        return 2;
    }

    auto print = [](const char* what, const ffclib::Errors& e) {
        std::printf("%-16s balance %.3e, bilateral %.3e, contacts Coulomb %.3e, convexified %.3e\n", what, e.balance, e.bilateral, e.coulomb, e.convexified);
    };
    const ffclib::Record rec = ffclib::read(argv[1]);
    const ffclib::Problem& pb = rec.problem;
    std::printf("%s: nv %d, nc %d, nb %d\n", argv[1], pb.nv(), pb.nc(), pb.nb());
    if (rec.solution) {
        print("stored solution", ffclib::errors(pb, *rec.solution));
    }

    const ffclib::Result res = (*solve)(pb, !cold && !rec.guesses.empty() ? &rec.guesses.front() : nullptr);
    std::printf("%s: %s, %d iterations, %.3f s\n", name.c_str(), res.status.c_str(), res.iterations, res.seconds);
    print("solution", res.errors);

    if (!out.empty()) {
        ffclib::Record solved = rec;
        solved.solution = res.solution;
        ffclib::write(out, solved);
    }
    return res.converged ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const UsageError& e) {
        std::fprintf(stderr, "%s\n\n", e.what());
        printHelp(stderr, argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::fflush(stdout);
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
