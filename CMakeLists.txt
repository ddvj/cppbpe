cmake_minimum_required(VERSION 3.20)
project(cppbpe CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

# --- Homebrew deps (PCRE2, utf8proc) --------------------------------------
execute_process(COMMAND brew --prefix pcre2
  OUTPUT_VARIABLE PCRE2_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
find_library(PCRE2_LIB pcre2-8 PATHS ${PCRE2_PREFIX}/lib NO_DEFAULT_PATH REQUIRED)
message(STATUS "PCRE2: ${PCRE2_LIB} (prefix ${PCRE2_PREFIX})")

execute_process(COMMAND brew --prefix utf8proc
  OUTPUT_VARIABLE UTF8PROC_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
find_library(UTF8PROC_LIB utf8proc PATHS ${UTF8PROC_PREFIX}/lib NO_DEFAULT_PATH REQUIRED)
message(STATUS "utf8proc: ${UTF8PROC_LIB} (prefix ${UTF8PROC_PREFIX})")

# --- core library ---------------------------------------------------------
add_library(cppbpe_core
  src/vocab.cpp
  src/bpe.cpp
  src/pretok_regex.cpp
  src/categorize.cpp
  src/simd_categorize.cpp
  src/pretok_peek2.cpp
  src/encoder.cpp
)
target_include_directories(cppbpe_core PUBLIC
  src third_party ${PCRE2_PREFIX}/include ${UTF8PROC_PREFIX}/include)
target_link_libraries(cppbpe_core PUBLIC ${PCRE2_LIB} ${UTF8PROC_LIB})

# --- cppbpe CLI -----------------------------------------------------------
add_executable(cppbpe examples/cli.cpp)
target_link_libraries(cppbpe PRIVATE cppbpe_core)

# --- tests ----------------------------------------------------------------
enable_testing()

add_executable(unit_tests tests/test_bpe.cpp)
target_link_libraries(unit_tests PRIVATE cppbpe_core)
target_compile_definitions(unit_tests PRIVATE PROJECT_DATA_DIR="${CMAKE_SOURCE_DIR}/data")
add_test(NAME unit_tests COMMAND unit_tests)

add_executable(exact_match tests/exact_match.cpp)
target_link_libraries(exact_match PRIVATE cppbpe_core)
add_test(NAME exact_match
  COMMAND exact_match ${CMAKE_SOURCE_DIR}/data/cl100k_base.tiktoken ${CMAKE_SOURCE_DIR}/data/oracle.tsv)

add_executable(peek2_match tests/peek2_match.cpp)
target_link_libraries(peek2_match PRIVATE cppbpe_core)
add_test(NAME peek2_match
  COMMAND peek2_match ${CMAKE_SOURCE_DIR}/data/cl100k_base.tiktoken ${CMAKE_SOURCE_DIR}/data/oracle.tsv)

# --- benchmarks -----------------------------------------------------------
add_executable(bench_pretok bench/bench_pretok.cpp)
target_link_libraries(bench_pretok PRIVATE cppbpe_core)

add_executable(bench_probe bench/probe.cpp)
target_link_libraries(bench_probe PRIVATE cppbpe_core)

add_executable(bench_batch bench/bench_batch.cpp)
target_link_libraries(bench_batch PRIVATE cppbpe_core)

add_executable(dump_pieces bench/dump_pieces.cpp)
target_link_libraries(dump_pieces PRIVATE cppbpe_core)

add_executable(bench_qos bench/bench_qos.cpp)  # macOS QoS core-type experiment
target_link_libraries(bench_qos PRIVATE cppbpe_core)
