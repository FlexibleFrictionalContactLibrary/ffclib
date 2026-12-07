// Reads problems, solves them one after the other and prints the errors of each solution (and of the solution stored
// in the file, if any): balance (momentum units), bilateral rows and contacts with both laws (velocity units),
// error.hpp. The schur-* solvers keep their analysis of K from file to file while K keeps its pattern
// (SchurGaussSeidel), as in a simulation that solves its time steps one after the other.
//
//   ffclib_solve FILE... [options]     (ffclib_solve --help lists the options)

#include <algorithm>
#include <cstdio>
#include <functional>
#include <memory>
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
                 "usage: %s FILE... [options]\n"
                 "\n"
                 "Reads frictional contact problems (HDF5), solves them one after the other and prints the errors of each\n"
                 "solution and of the solution stored in the file, if any: balance (momentum units), bilateral rows and\n"
                 "contacts with both laws (velocity units). The schur-* solvers reuse their analysis of K from file to\n"
                 "file while K keeps its pattern (e.g. the time steps of one simulation, given in order).\n"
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
    std::fprintf(stream,
                 "\n"
                 "                           schur-gauss-seidel-*: Gauss-Seidel on the contacts, bilateral rows eliminated\n"
                 "                             exactly at every contact update; local solver project-soc (one\n"
                 "                             projection onto the friction cone), project-alart-curnier (normal and\n"
                 "                             tangential part projected separately; Coulomb's law only) or\n"
                 "                             exact-quartic (the exact solution)\n"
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
                 "  --no-nesterov          switch off Nesterov's extrapolation between the sweeps (Gauss-Seidel solvers,\n"
                 "                         on by default); a switch without value\n"
                 "  --form primal|dual|reduced-dual\n"
                 "                         the program the conic solvers get: the cone program (velocity form), its\n"
                 "                         dual (v and the percussions as variables), or the dual without the copies\n"
                 "                         of the compliant multipliers; default primal (cuopt: dual; it takes\n"
                 "                         dual or reduced-dual)\n"
                 "  --cold                 start from zero instead of the file's first guess (Gauss-Seidel solvers);\n"
                 "                         a switch without value\n"
                 "  --out FILE             write the problem with the new solution to FILE (one FILE only)\n"
                 "  --help                 print this help\n");
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
            printHelp(stdout, argv[0]);
            return 0;
        }
    std::vector<std::string> files;  // the arguments before the first option
    int firstOption = 1;
    for (; firstOption < argc && std::string(argv[firstOption]).rfind("--", 0) != 0; ++firstOption) files.emplace_back(argv[firstOption]);
    if (files.empty()) {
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
    for (int i = firstOption; i < argc; ++i) {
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
        static const std::vector<std::string> kValued = {"--solver", "--atol", "--rtol", "--max-iterations", "--out", "--law", "--relaxation", "--form", "--ordering"};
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
        } else if (arg == "--form") {
            if (std::string(value) != "primal" && std::string(value) != "dual" && std::string(value) != "reduced-dual") {
                std::fprintf(stderr, "unknown form %s\n\n", value);
                printHelp(stderr, argv[0]);
                return 2;
            }
            formGiven = true;
            conic.form = std::string(value) == "dual"           ? ffclib::ConicForm::Dual
                         : std::string(value) == "reduced-dual" ? ffclib::ConicForm::ReducedDual
                                                                : ffclib::ConicForm::Primal;
        } else if (arg == "--ordering") {
            if (std::string(value) != "amd" && std::string(value) != "nd" && std::string(value) != "metis") {
                std::fprintf(stderr, "unknown ordering %s\n\n", value);
                printHelp(stderr, argv[0]);
                return 2;
            }
            ordering = std::string(value) == "amd" ? ffclib::Ordering::AMD : std::string(value) == "metis" ? ffclib::Ordering::METIS : ffclib::Ordering::NestedDissection;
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
        schur.ordering = ordering;
        schur.nesterov = gs.nesterov;
        return schur;
    };

    // The solvers of this build: a problem and a starting point (used by the Gauss-Seidel solvers) to a result.
    using Solve = std::function<ffclib::Result(const ffclib::Problem&, const ffclib::Solution*)>;
    // One SchurGaussSeidel for all files, created at its first solve (its settings are checked then).
    auto schurSolver = [&](ffclib::LocalSolver local) {
        return Solve([&, local, solver = std::shared_ptr<ffclib::SchurGaussSeidel>()](const ffclib::Problem& pb, const ffclib::Solution* guess) mutable {
            if (!solver) solver = std::make_shared<ffclib::SchurGaussSeidel>(schurSettings(local));
            return solver->solve(pb, guess);
        });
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
    if (!out.empty() && files.size() > 1) {
        std::fprintf(stderr, "--out needs a single FILE\n");
        return 2;
    }

    auto print = [](const char* what, const ffclib::Errors& e) {
        std::printf("%-16s balance %.3e, bilateral %.3e, contacts Coulomb %.3e, convexified %.3e\n", what, e.balance, e.bilateral, e.coulomb, e.convexified);
    };
    bool allConverged = true;
    double seconds = 0;
    for (const std::string& file : files) {
        const ffclib::Record rec = ffclib::read(file);
        const ffclib::Problem& pb = rec.problem;
        std::printf("%s: nv %d, nc %d, nb %d\n", file.c_str(), pb.nv(), pb.nc(), pb.nb());
        if (rec.solution) print("stored solution", ffclib::errors(pb, *rec.solution));

        const ffclib::Result res = (*solve)(pb, !cold && !rec.guesses.empty() ? &rec.guesses.front() : nullptr);
        std::printf("%s: %s, %d iterations, %.3f s\n", name.c_str(), res.status.c_str(), res.iterations, res.seconds);
        print("solution", res.errors);
        allConverged = allConverged && res.converged;
        seconds += res.seconds;

        if (!out.empty()) {
            ffclib::Record solved = rec;
            solved.solution = res.solution;
            ffclib::write(out, solved);
        }
    }
    if (files.size() > 1) std::printf("%zu problems, %.3f s in the solver\n", files.size(), seconds);
    return allConverged ? 0 : 1;
}
