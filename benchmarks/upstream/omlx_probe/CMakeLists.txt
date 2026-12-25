cmake_minimum_required(VERSION 3.27)
project(mlxboost_upstream_probe LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -c
  "import importlib.util; print(next(iter(importlib.util.find_spec('mlx').submodule_search_locations)))"
  OUTPUT_VARIABLE MLX_PACKAGE OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(MLX 0.32.2 EXACT CONFIG REQUIRED PATHS "${MLX_PACKAGE}/share/cmake/MLX" NO_DEFAULT_PATH)
if(NOT DEFINED OMLX_SOURCE OR NOT DEFINED PROBE_OUTPUT)
  message(FATAL_ERROR "Pass pinned OMLX_SOURCE and ignored PROBE_OUTPUT")
endif()
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROBE_OUTPUT}")
set(CMAKE_BUILD_RPATH "${MLX_PACKAGE}/lib")
nanobind_add_module(_upstream_probe NB_STATIC NB_DOMAIN mlx probe.cpp)
target_link_libraries(_upstream_probe PRIVATE mlx)
target_compile_options(_upstream_probe PRIVATE -fno-fast-math -ffp-contract=off)
set(QMM_SOURCE "${OMLX_SOURCE}/omlx/custom_kernels/quant_matmul/csrc")
# Compile the pinned original shader/header, without importing the oMLX server
# or building NAX, attention, MoE, ANE or speculative runtime components.
mlx_build_metallib(TARGET upstream_affine_metallib TITLE upstream_affine
  SOURCES "${QMM_SOURCE}/affine_qmm.metal"
  INCLUDE_DIRS "${QMM_SOURCE}" ${MLX_INCLUDE_DIRS}
  OUTPUT_DIRECTORY "${PROBE_OUTPUT}")
add_dependencies(_upstream_probe upstream_affine_metallib)
