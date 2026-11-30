// Reads a problem, solves it and prints the errors of the solution (and of the solution stored in the file, if
// any): balance (momentum units), bilateral rows and contacts with both laws (velocity units), error.hpp.
//
//   ffclib_solve FILE [options]     (ffclib_solve --help lists the options)

#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <ffclib/error.hpp>
#include <ffclib/io.hpp>
#include <ffclib/solver/conic/cone_program.hpp>
#include <ffclib/solver/gauss_seidel.hpp>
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
                 "  --solver NAME          gauss-seidel (default), schur-pgs, schur-nsgs",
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
    std::fprintf(stream,
                 "\n"
                 "                           gauss-seidel: projected Gauss-Seidel on contacts and bilateral rows\n"
                 "                           schur-pgs:    projected Gauss-Seidel on the contacts, bilateral rows exact\n"
                 "                           schur-nsgs:   as schur-pgs with the exact local solver per contact\n"
                 "                           conic solvers (as built): the convexified law\n"
                 "  --atol A               absolute tolerance of the solver's own stopping test\n"
                 "  --rtol R               relative tolerance of the solver's own stopping test\n"
                 "  --max-iterations N     sweeps (Gauss-Seidel solvers) or iterations (conic solvers)\n"
                 "  --law coulomb|convexified\n"
                 "                         friction law of the Gauss-Seidel solvers (default coulomb)\n"
                 "  --relaxation W         relaxation of the Gauss-Seidel solvers, 0 < W < 2 (default 1)\n"
                 "  --cold                 start from zero instead of the file's first guess (Gauss-Seidel solvers)\n"
                 "  --out FILE             write the problem with the new solution to FILE\n"
                 "  --help                 print this help\n");
}

}  // namespace

int main(int argc, char** argv) {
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
    std::string name = "gauss-seidel", out;
    ffclib::GaussSeidelSettings gs;
    ffclib::ConicSettings conic;
    bool cold = false;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const char* value = i + 1 < argc ? argv[i + 1] : "";
        if (arg == "--cold") {
            cold = true;
            continue;
        }
        static const std::vector<std::string> kValued = {"--solver", "--atol", "--rtol", "--max-iterations", "--out", "--law", "--relaxation"};
        if (std::find(kValued.begin(), kValued.end(), arg) == kValued.end()) {
            std::fprintf(stderr, "unknown option %s\n\n", arg.c_str());
            printHelp(stderr, argv[0]);
            return 2;
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for option %s\n\n", arg.c_str());
            printHelp(stderr, argv[0]);
            return 2;
        }
        if (arg == "--solver")
            name = value;
        else if (arg == "--atol")
            gs.atol = conic.atol = std::stod(value);
        else if (arg == "--rtol")
            gs.rtol = conic.rtol = std::stod(value);
        else if (arg == "--max-iterations")
            gs.max_sweeps = conic.max_iterations = std::stoi(value);
        else if (arg == "--out")
            out = value;
        else if (arg == "--law") {
            if (std::string(value) != "coulomb" && std::string(value) != "convexified") {
                std::fprintf(stderr, "unknown law %s\n\n", value);
                printHelp(stderr, argv[0]);
                return 2;
            }
            gs.law = std::string(value) == "convexified" ? ffclib::Law::Convexified : ffclib::Law::Coulomb;
        } else if (arg == "--relaxation")
            gs.relaxation = std::stod(value);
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
        return schur;
    };

    // The solvers of this build: a problem and a starting point (used by the Gauss-Seidel solvers) to a result.
    using Solve = std::function<ffclib::Result(const ffclib::Problem&, const ffclib::Solution*)>;
    const std::vector<std::pair<std::string, Solve>> solvers = {
        {"gauss-seidel", [&](const ffclib::Problem& pb, const ffclib::Solution* guess) { return ffclib::gaussSeidel(pb, gs, guess); }},
        {"schur-pgs", [&](const ffclib::Problem& pb, const ffclib::Solution* guess) { return ffclib::schurGaussSeidel(pb, schurSettings(ffclib::LocalSolver::Projection), guess); }},
        {"schur-nsgs", [&](const ffclib::Problem& pb, const ffclib::Solution* guess) { return ffclib::schurGaussSeidel(pb, schurSettings(ffclib::LocalSolver::Exact), guess); }},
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
#ifdef FFCLIB_WITH_CUOPT
        {"cuopt", [&](const ffclib::Problem& pb, const ffclib::Solution*) { return ffclib::cuopt(pb, conic); }},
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