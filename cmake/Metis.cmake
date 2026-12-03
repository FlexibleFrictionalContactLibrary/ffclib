# METIS for Ordering::Metis (FFCLIB_WITH_METIS): an installed METIS 5 (metis.h and the library, e.g. Debian/Ubuntu
# libmetis-dev; another prefix: -DCMAKE_PREFIX_PATH=<prefix>), otherwise METIS and GKlib fetched from KarypisLab and compiled
# here into the static library ffclib_metis (a local checkout: -DFETCHCONTENT_SOURCE_DIR_FFCLIB_METIS=<path>, likewise
# _FFCLIB_GKLIB). Their own CMake projects are not used: METIS's needs an installed GKlib and a generated include
# directory, GKlib's sets global options (DEBUG, SHARED, OPENMP, ...). Both are Apache 2.0.
find_path(METIS_INCLUDE_DIR metis.h)
find_library(METIS_LIBRARY metis)
if(METIS_INCLUDE_DIR AND METIS_LIBRARY)
    message(STATUS "ffclib: METIS ${METIS_LIBRARY}")
    add_library(ffclib_metis INTERFACE)
    target_include_directories(ffclib_metis INTERFACE ${METIS_INCLUDE_DIR})
    target_link_libraries(ffclib_metis INTERFACE ${METIS_LIBRARY})
else()
    message(STATUS "ffclib: METIS not found, fetching METIS 5.2.1 and GKlib")
    FetchContent_Declare(ffclib_metis GIT_REPOSITORY https://github.com/KarypisLab/METIS.git GIT_TAG v5.2.1 GIT_SHALLOW TRUE SOURCE_SUBDIR do-not-configure)
    FetchContent_Declare(ffclib_gklib GIT_REPOSITORY https://github.com/KarypisLab/GKlib.git GIT_TAG v0.0.1 GIT_SHALLOW TRUE SOURCE_SUBDIR do-not-configure)
    FetchContent_MakeAvailable(ffclib_metis ffclib_gklib)
    file(GLOB _ffclib_metis_sources ${ffclib_metis_SOURCE_DIR}/libmetis/*.c ${ffclib_gklib_SOURCE_DIR}/src/*.c)
    add_library(ffclib_metis STATIC ${_ffclib_metis_sources})
    target_include_directories(ffclib_metis PUBLIC ${ffclib_metis_SOURCE_DIR}/include PRIVATE ${ffclib_metis_SOURCE_DIR}/libmetis ${ffclib_gklib_SOURCE_DIR}/include)
    # metis.h leaves the widths to the build: 32-bit indices and reals, as the distributions' packages.
    target_compile_definitions(ffclib_metis PUBLIC IDXTYPEWIDTH=32 REALTYPEWIDTH=32 PRIVATE NDEBUG NDEBUG2 "$<$<PLATFORM_ID:Linux>:LINUX;_POSIX_C_SOURCE=200809L>")
    target_link_libraries(ffclib_metis PRIVATE $<$<NOT:$<BOOL:${WIN32}>>:m>)
    set_target_properties(ffclib_metis PROPERTIES C_STANDARD 99 POSITION_INDEPENDENT_CODE ON)
endif()
target_link_libraries(ffclib PRIVATE ffclib_metis)
target_compile_definitions(ffclib PRIVATE FFCLIB_WITH_METIS)
