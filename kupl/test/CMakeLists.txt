cmake_minimum_required(VERSION 3.14)

project(kupl_test VERSION 1.0.0)

set(KUPL_INSTALL_BIN_PATH ${CMAKE_INSTALL_PREFIX}/bin)

include_directories(${CMAKE_INSTALL_PREFIX}/include)
link_directories(${CMAKE_INSTALL_PREFIX}/lib)

if(ENABLE_KUPL_MMA)
    message("-- enable kupl mma")
    add_definitions(-DENABLE_KUPL_MMA)
endif()

# Search both LIBRARY_PATH and LD_LIBRARY_PATH for GTestConfig.cmake.
set(KUPL_GTEST_HINTS "")
foreach(_env_var LIBRARY_PATH LD_LIBRARY_PATH)
    if(DEFINED ENV{${_env_var}})
        string(REPLACE ":" ";" _env_paths "$ENV{${_env_var}}")
        list(APPEND KUPL_GTEST_HINTS ${_env_paths})
    endif()
endforeach()
list(REMOVE_DUPLICATES KUPL_GTEST_HINTS)

find_path(GTest_DIR
    NAMES GTestConfig.cmake
    HINTS ${KUPL_GTEST_HINTS}
    PATH_SUFFIXES cmake/GTest lib/cmake/GTest lib64/cmake/GTest
)
find_package(GTest CONFIG)

if("${GTest_FOUND}")
    set(GTEST_LIB "GTest::gtest")
    message(STATUS "Found GTest: TRUE")
    get_target_property(_gtest_inc GTest::gtest INTERFACE_INCLUDE_DIRECTORIES)
    get_target_property(_gtest_lib GTest::gtest IMPORTED_LOCATION_NOCONFIG)
    message(STATUS "GTest config dir: ${GTest_DIR}")
    message(STATUS "GTest include: ${_gtest_inc}")
    message(STATUS "GTest lib: ${_gtest_lib}")
else()
    set(GTEST_LIB "gtest")
endif()

if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU")
    set(COV_LIB "gcov")
endif()

add_compile_options(-O0 -g -gdwarf-4)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fprofile-arcs -ftest-coverage -std=c++17")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fprofile-arcs -ftest-coverage")

# SME (ZA/mma) code generation required by kupl_mma.h; applies to both GCC and Clang.
# -msve-vector-bits=512 is mandatory for the arm_sve_vector_bits(512) types.
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=armv9-a+sme-f64f64+sve -msve-vector-bits=512")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -march=armv9-a+sme-f64f64+sve -msve-vector-bits=512")

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Keep the compiler-rt runtime and use libunwind instead of libgcc:
    # compiler-rt and libgcc.a both define __aarch64_have_lse_atomics, so libgcc
    # must not be pulled in. Requires gtest (and other static deps) built with clang.
    # Link-only options: keep them out of CMAKE_CXX_FLAGS to avoid
    # "-unwindlib=libunwind argument unused during compilation" warnings.
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} --rtlib=compiler-rt -unwindlib=libunwind")
endif()

file(GLOB_RECURSE TEST_PTHREAD_FILES ./*.cpp)

add_executable(test_main ${TEST_PTHREAD_FILES})
target_link_libraries(test_main
    -Wl,--start-group
    ${GTEST_LIB} kupl dl pthread ${COV_LIB}
    -Wl,--end-group
)
install(TARGETS test_main DESTINATION ${KUPL_INSTALL_BIN_PATH})