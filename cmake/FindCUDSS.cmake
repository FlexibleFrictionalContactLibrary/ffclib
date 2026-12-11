# Finds NVIDIA cuDSS (library cudss, header cudss.h): its own CMake package if present, otherwise below CUDSS_ROOT
# (CMake or environment variable), VIRTUAL_ENV and CONDA_PREFIX. Each may be a cuDSS installation, a conda prefix, a
# Python virtual environment with the pip package nvidia-cudss-cu12 (headers and libcudss.so.1 in nvidia/cu12) or its
# site-packages directory.
#
# Defines CUDSS_FOUND, CUDSS_VERSION, CUDSS_INCLUDE_DIR, CUDSS_LIBRARY and the imported target CUDSS::CUDSS.

set(_cudss_hints)
foreach(_r IN ITEMS "${CUDSS_ROOT}" "$ENV{CUDSS_ROOT}" "$ENV{VIRTUAL_ENV}" "$ENV{CONDA_PREFIX}")
    if(_r)
        list(APPEND _cudss_hints "${_r}" "${_r}/nvidia/cu12" "${_r}/nvidia/cu13")
        file(GLOB _site LIST_DIRECTORIES true "${_r}/lib/python3*/site-packages")
        foreach(_s IN LISTS _site)
            list(APPEND _cudss_hints "${_s}/nvidia/cu12" "${_s}/nvidia/cu13")
        endforeach()
    endif()
endforeach()

find_path(CUDSS_INCLUDE_DIR cudss.h HINTS ${_cudss_hints} PATH_SUFFIXES include)
find_library(CUDSS_LIBRARY NAMES cudss libcudss.so.1 HINTS ${_cudss_hints} PATH_SUFFIXES lib64 lib)

if(CUDSS_INCLUDE_DIR AND EXISTS "${CUDSS_INCLUDE_DIR}/cudss.h")
    file(STRINGS "${CUDSS_INCLUDE_DIR}/cudss.h" _cudss_ver REGEX "^#define CUDSS_VERSION_(MAJOR|MINOR|PATCH) +[0-9]+")
    string(REGEX REPLACE ".*CUDSS_VERSION_MAJOR +([0-9]+).*" "\\1" _cudss_major "${_cudss_ver}")
    string(REGEX REPLACE ".*CUDSS_VERSION_MINOR +([0-9]+).*" "\\1" _cudss_minor "${_cudss_ver}")
    string(REGEX REPLACE ".*CUDSS_VERSION_PATCH +([0-9]+).*" "\\1" _cudss_patch "${_cudss_ver}")
    set(CUDSS_VERSION "${_cudss_major}.${_cudss_minor}.${_cudss_patch}")
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(CUDSS REQUIRED_VARS CUDSS_LIBRARY CUDSS_INCLUDE_DIR VERSION_VAR CUDSS_VERSION
    REASON_FAILURE_MESSAGE "set CUDSS_ROOT to a cuDSS installation or to a Python venv with pip nvidia-cudss-cu12")

if(CUDSS_FOUND AND NOT TARGET CUDSS::CUDSS)
    add_library(CUDSS::CUDSS UNKNOWN IMPORTED)
    set_target_properties(CUDSS::CUDSS PROPERTIES IMPORTED_LOCATION "${CUDSS_LIBRARY}" INTERFACE_INCLUDE_DIRECTORIES "${CUDSS_INCLUDE_DIR}")
endif()

mark_as_advanced(CUDSS_INCLUDE_DIR CUDSS_LIBRARY)
