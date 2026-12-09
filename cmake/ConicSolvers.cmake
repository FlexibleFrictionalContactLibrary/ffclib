# The conic solvers, each behind FFCLIB_WITH_<NAME>: its source joins the library, which then defines
# FFCLIB_WITH_<NAME> for its users. Clarabel, SCS, QOCO and ConicXX are fetched (a local checkout:
# -DFETCHCONTENT_SOURCE_DIR_<NAME>=<path>), cuOpt is found in an installation (FindCUOPT.cmake, CUOPT_ROOT).
include(FetchContent)
# The statically linked solvers end up in the shared ffclib.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# _ffclib_exclude (cmake/Dependencies.cmake): build only what ffclib links, skip the solvers' install rules.

if(FFCLIB_WITH_CLARABEL)
    # Needs Rust/cargo. Clarabel.cpp builds its Rust core in cargo's release profile only for CMAKE_BUILD_TYPE
    # Release; the other optimized build types are presented as Release (cargo's debug profile is 15-60x slower).
    FetchContent_Declare(clarabel GIT_REPOSITORY https://github.com/oxfordcontrol/Clarabel.cpp.git GIT_TAG v0.11.1 ${_ffclib_exclude})
    set(_ffclib_build_type "${CMAKE_BUILD_TYPE}")
    if(CMAKE_BUILD_TYPE MATCHES "^(RelWithDebInfo|MinSizeRel)$")
        set(CMAKE_BUILD_TYPE Release)
    endif()
    FetchContent_MakeAvailable(clarabel)
    set(CMAKE_BUILD_TYPE "${_ffclib_build_type}")
    target_sources(ffclib PRIVATE src/ffclib/solver/conic/clarabel.cpp)
    find_package(Threads REQUIRED)
    target_link_libraries(ffclib PRIVATE libclarabel_c_static Threads::Threads ${CMAKE_DL_LIBS})  # a Rust static library
    target_compile_definitions(ffclib PUBLIC FFCLIB_WITH_CLARABEL)
endif()

# SCS with its direct linear-system solver only (scsdir: AMD + QDLDL), serial (every CPU solver runs on one
# thread). SCS vendors AMD and QDLDL under their original symbol names, which other solvers bring into the same
# process too (QOCO, ConicXX); scsdir is therefore a shared library that exports only the scs_* API.
if(FFCLIB_WITH_SCS)
    find_package(LAPACK QUIET)  # SCS compiles its Anderson acceleration only with LAPACK
    set(USE_LAPACK ${LAPACK_FOUND})
    set(BUILD_SHARED_LIBS ON)
    set(DLONG OFF)
    set(SFLOAT OFF)
    set(BUILD_TESTING OFF)  # SCS's test programs need the symbols that the version script hides
    set(_ffclib_openmp "${OpenMP_C_FOUND}")
    set(OpenMP_C_FOUND FALSE)
    FetchContent_Declare(scs GIT_REPOSITORY https://github.com/cvxgrp/scs.git GIT_TAG 3.3.1 GIT_SHALLOW TRUE ${_ffclib_exclude})
    FetchContent_MakeAvailable(scs)
    set(OpenMP_C_FOUND "${_ffclib_openmp}")
    unset(USE_LAPACK)
    unset(BUILD_SHARED_LIBS)
    unset(DLONG)
    unset(SFLOAT)
    unset(BUILD_TESTING)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_link_options(scsdir PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_LIST_DIR}/scs_exports.map")
    endif()
    target_sources(ffclib PRIVATE src/ffclib/solver/conic/scs.cpp)
    target_link_libraries(ffclib PRIVATE scsdir)
    target_compile_definitions(ffclib PUBLIC FFCLIB_WITH_SCS)
endif()

# QOCO, statically linked (its AMD and QDLDL do not clash: SCS hides its copies).
if(FFCLIB_WITH_QOCO)
    FetchContent_Declare(qoco GIT_REPOSITORY https://github.com/qoco-org/qoco.git GIT_TAG v0.3.2 ${_ffclib_exclude})
    FetchContent_MakeAvailable(qoco)
    target_sources(ffclib PRIVATE src/ffclib/solver/conic/qoco.cpp)
    target_link_libraries(ffclib PRIVATE qocostatic)
    target_compile_definitions(ffclib PUBLIC FFCLIB_WITH_QOCO)
endif()

# ConicXX (C++, Eigen).
if(FFCLIB_WITH_CONICXX)
    set(CONICXX_BUILD_TESTS OFF)
    set(CONICXX_BUILD_EXAMPLES OFF)
    set(CONICXX_BUILD_BENCHMARKS OFF)
    set(CONICXX_INSTALL OFF)
    # ConicXX calls find_package(Eigen3 3.4) without looking for an existing Eigen3::Eigen and would take a second
    # Eigen (e.g. the system's 3.4) next to ffclib's Eigen 5. An empty package configuration in the build tree,
    # compatible with every requested version, hands it ffclib's target instead.
    set(_ffclib_eigen3_dir ${CMAKE_CURRENT_BINARY_DIR}/ffclib_eigen3)
    file(WRITE ${_ffclib_eigen3_dir}/Eigen3Config.cmake "# Eigen3::Eigen is ffclib's target.\n")
    file(WRITE ${_ffclib_eigen3_dir}/Eigen3ConfigVersion.cmake "set(PACKAGE_VERSION_COMPATIBLE TRUE)\n")
    set(Eigen3_DIR ${_ffclib_eigen3_dir})
    FetchContent_Declare(conicxx GIT_REPOSITORY https://github.com/ConicXX/ConicXX.git GIT_TAG bba8063b964fb2c7e97986520aa3336901634f07 ${_ffclib_exclude})
    FetchContent_MakeAvailable(conicxx)
    unset(Eigen3_DIR)
    target_sources(ffclib PRIVATE src/ffclib/solver/conic/conicxx.cpp)
    target_link_libraries(ffclib PRIVATE conicxx::conicxx)
    target_compile_definitions(ffclib PUBLIC FFCLIB_WITH_CONICXX)
endif()

# cuOpt: the C API of its mathematical-optimization component; its header needs no CUDA toolkit.
if(FFCLIB_WITH_CUOPT)
    find_package(CUOPT 26.10.1 REQUIRED)
    message(STATUS "ffclib: cuOpt ${CUOPT_VERSION} (${CUOPT_LIBRARY})")
    target_sources(ffclib PRIVATE src/ffclib/solver/conic/cuopt.cpp)
    target_link_libraries(ffclib PRIVATE CUOPT::CUOPT)
    target_compile_definitions(ffclib PUBLIC FFCLIB_WITH_CUOPT)
endif()

# The solvers' headers are not ours to fix.
foreach(_target libclarabel_c_static scsdir qocostatic conicxx)
    if(TARGET ${_target})
        get_target_property(_dirs ${_target} INTERFACE_INCLUDE_DIRECTORIES)
        if(_dirs)
            set_target_properties(${_target} PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_dirs}")
        endif()
    endif()
endforeach()
