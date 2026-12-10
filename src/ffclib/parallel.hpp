#pragma once

// OpenMP as an option (FFCLIB_WITH_OPENMP). FFCLIB_OMP(directive) is `#pragma directive` in a build with OpenMP and
// nothing without it: the code then runs serially, the same loops in the same order, and compiles without warnings
// about unknown pragmas.
#ifdef _OPENMP
#include <omp.h>
#define FFCLIB_OMP(directive) _Pragma(#directive)
#else
#define FFCLIB_OMP(directive)
#endif

namespace ffclib {

// The threads of a parallel region: `requested` if positive, otherwise OpenMP's default (OMP_NUM_THREADS); 1 without
// OpenMP.
// threadIndex(): the number of the calling thread in its parallel region (0 outside, and without OpenMP).
#ifdef _OPENMP
inline int threadCount(int requested) {
    return requested > 0 ? requested : omp_get_max_threads();
}
inline int threadIndex() {
    return omp_get_thread_num();
}
#else
inline int threadCount(int /*requested*/) {
    return 1;
}
inline int threadIndex() {
    return 0;
}
#endif

}  // namespace ffclib
