cmake_minimum_required(VERSION 3.16)
project(tableturf_core C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(CORE_DIR "${REPO_ROOT}/core")
set(TESTS_DIR "${REPO_ROOT}/tests")

set(CORE_SOURCES
    "${CORE_DIR}/tableturf_ai.c"
    "${CORE_DIR}/tableturf_fsm.c"
    "${CORE_DIR}/tableturf_nnue.c"
    "${CORE_DIR}/tableturf_rollout.c"
)

# Shared library for Python ctypes bridge (libtableturf_core.dll / .so / .dylib)
add_library(tableturf_core SHARED ${CORE_SOURCES})
target_include_directories(tableturf_core PUBLIC "${CORE_DIR}")
target_compile_definitions(tableturf_core PRIVATE TT_CORE_EXPORTS)

# Static library for C99 unit tests
add_library(tableturf_core_static STATIC ${CORE_SOURCES})
target_include_directories(tableturf_core_static PUBLIC "${CORE_DIR}")

if(MSVC)
    target_compile_options(tableturf_core PRIVATE /W4 /WX)
    target_compile_options(tableturf_core_static PRIVATE /W4 /WX)
else()
    target_compile_options(tableturf_core PRIVATE -Wall -Wextra -Werror -Wpedantic -O2)
    target_compile_options(tableturf_core_static PRIVATE -Wall -Wextra -Werror -Wpedantic -O2)
endif()

# C99 unit test suite (Checklist Step 1)
enable_testing()
add_executable(test_core_c99 "${TESTS_DIR}/test_core_c99.c")
target_link_libraries(test_core_c99 PRIVATE tableturf_core_static)
if(MSVC)
    target_compile_options(test_core_c99 PRIVATE /W4 /WX)
else()
    target_compile_options(test_core_c99 PRIVATE -Wall -Wextra -Werror -Wpedantic -O2)
endif()

add_test(NAME test_core_c99 COMMAND test_core_c99)
