cmake_minimum_required(VERSION 4.5.0 FATAL_ERROR)

set(KokkosExecution_VERSION_MAJOR 0)
set(KokkosExecution_VERSION_MINOR 0)
set(KokkosExecution_VERSION_PATCH 1)
set(KokkosExecution_VERSION
    "${KokkosExecution_VERSION_MAJOR}.${KokkosExecution_VERSION_MINOR}.${KokkosExecution_VERSION_PATCH}"
)

project(kokkos-execution VERSION ${KokkosExecution_VERSION} LANGUAGES CXX)

# Options.
option(KokkosExecution_ENABLE_CLANG_TIDY "Enable clang-tidy checks" OFF)
option(KokkosExecution_ENABLE_CXX26_REFLECTION "Enable C++26 reflection" OFF)
option(KokkosExecution_ENABLE_DEBUG_LOGGING "Enable debug logging" OFF)
option(KokkosExecution_ENABLE_DOCS "Enable documentation" OFF)
option(KokkosExecution_ENABLE_EXAMPLES "Enable examples" ON)
option(KokkosExecution_ENABLE_EXTRA_TYPE_CHECKING "Enable extra type checking, but increases compile time" OFF)
option(KokkosExecution_ENABLE_EXAMPLES "Enable examples" ON)
option(KokkosExecution_ENABLE_TESTS "Enable tests" ON)

include(CMakeDependentOption)
cmake_dependent_option(
  KokkosExecution_ENABLE_EVENT_DISPATCH "Enable event dispatch à la Kokkos Tools" ON
  "(KokkosExecution_ENABLE_EXAMPLES OR KokkosExecution_ENABLE_TESTS)" OFF
)

foreach(KE_OPTION IN ITEMS CLANG_TIDY DEBUG_LOGGING DOCS TESTS EVENT_DISPATCH)
  message(STATUS "KokkosExecution_ENABLE_${KE_OPTION} is ${KokkosExecution_ENABLE_${KE_OPTION}}.")
endforeach()

# Read the dependencies file.
file(READ dependencies.json DEPENDENCIES_JSON)

# Enable further debugging by exporting compile commands.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Find Kokkos.
find_package(Kokkos REQUIRED COMPONENTS kokkoscore)

# Unless explicitly requested, use the standard of the installed Kokkos.
if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD "${Kokkos_CXX_STANDARD}")
endif()

# Support for std::mdspan.
include(cmake/modules/mdspan.cmake)

# Support for constexpr exceptions.
include(cmake/modules/constexpr_exception.cmake)

# Support for reflection.
include(cmake/modules/reflection.cmake)
if(KokkosExecution_ENABLE_CXX26_REFLECTION)
  if(NOT CXX_COMPILER_SUPPORTS_CXX26_REFLECTION)
    message(FATAL_ERROR "C++26 reflection is not supported by ${CMAKE_CXX_COMPILER} (${CMAKE_CXX_COMPILER_VERSION}).")
  endif()
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -freflection")
endif()

if(KokkosExecution_ENABLE_CLANG_TIDY)
  # Setup clang-tidy configuration.
  configure_file(${CMAKE_SOURCE_DIR}/.clang-tidy ${CMAKE_BINARY_DIR}/.clang-tidy @ONLY)
  set(CMAKE_CXX_CLANG_TIDY "clang-tidy" "--config-file=${CMAKE_BINARY_DIR}/.clang-tidy")
endif()

# Find stdexec. Look for the copy of stdexec bundled as a submodule in this repository. The stdexec repository is the
# reference implementation for the C++26 additions to std::execution. It changes frequently. The submodule SHA thus
# records the exact version that this repository currently works with.
string(JSON CPM_VERSION GET "${DEPENDENCIES_JSON}" "github" "cpm")
include(/opt/cpm-${CPM_VERSION}/CPM.cmake)

# Apply any stdexec patch here.
include(cmake/functions/patch.cmake)

cpmaddpackage(
  NAME
  stdexec
  SOURCE_DIR
  "${CMAKE_SOURCE_DIR}/external/stdexec"
  OPTIONS
  "STDEXEC_BUILD_TESTS OFF"
  "STDEXEC_BUILD_EXAMPLES OFF"
  "STDEXEC_INSTALL ON"
  "STDEXEC_ENABLE_EXTRA_TYPE_CHECKING ${KokkosExecution_ENABLE_EXTRA_TYPE_CHECKING}"
)

# Compiler warnings.
include(cmake/modules/warnings.cmake)

if(KokkosExecution_ENABLE_DEBUG_LOGGING OR KokkosExecution_ENABLE_EXAMPLES OR KokkosExecution_ENABLE_TESTS)
  # Add Plog logging library.
  include(cmake/modules/BuildPlog.cmake)
endif()

# Build the Kokkos::Execution library.
add_library(kokkosexecution INTERFACE)
add_library(Kokkos::Execution ALIAS kokkosexecution)

target_sources(
  kokkosexecution
  INTERFACE FILE_SET
            headers
            TYPE
            HEADERS
            BASE_DIRS
            ${CMAKE_CURRENT_SOURCE_DIR}/
            FILES
            kokkos-execution/execution_space.hpp
            kokkos-execution/graph.hpp
            kokkos-execution/parallel_for.hpp
            kokkos-execution/parallel_reduce.hpp
            kokkos-execution/stdexec.hpp
            kokkos-execution/execution_space/bulk.hpp
            kokkos-execution/execution_space/continues_on.hpp
            kokkos-execution/execution_space/diagnostics.hpp
            kokkos-execution/execution_space/domain.hpp
            kokkos-execution/execution_space/execution_space_fwd.hpp
            kokkos-execution/execution_space/operation_state.hpp
            kokkos-execution/execution_space/parallel_for.hpp
            kokkos-execution/execution_space/parallel_reduce.hpp
            kokkos-execution/execution_space/schedule_from.hpp
            kokkos-execution/execution_space/scoped_region.hpp
            kokkos-execution/execution_space/sender_concepts.hpp
            kokkos-execution/execution_space/sync_wait.hpp
            kokkos-execution/execution_space/then.hpp
            kokkos-execution/execution_space/when_all.hpp
            kokkos-execution/graph/bulk.hpp
            kokkos-execution/graph/continues_on.hpp
            kokkos-execution/graph/diagnostics.hpp
            kokkos-execution/graph/domain.hpp
            kokkos-execution/graph/events.hpp
            kokkos-execution/graph/get_graph.hpp
            kokkos-execution/graph/get_node.hpp
            kokkos-execution/graph/graph_fwd.hpp
            kokkos-execution/graph/node_props.hpp
            kokkos-execution/graph/operation_state.hpp
            kokkos-execution/graph/parallel_for.hpp
            kokkos-execution/graph/parallel_reduce.hpp
            kokkos-execution/graph/schedule_from.hpp
            kokkos-execution/graph/sender_concepts.hpp
            kokkos-execution/graph/sync_wait.hpp
            kokkos-execution/graph/then.hpp
            kokkos-execution/graph/when_all.hpp
            kokkos-execution/impl/attributes.hpp
            kokkos-execution/impl/bulk.hpp
            kokkos-execution/impl/compile_time_optional.hpp
            kokkos-execution/impl/completion_signal.hpp
            kokkos-execution/impl/completion_signatures.hpp
            kokkos-execution/impl/continues_on.hpp
            kokkos-execution/impl/Cuda/dependency.hpp
            kokkos-execution/impl/Cuda/event.hpp
            kokkos-execution/impl/dependency.hpp
            kokkos-execution/impl/diagnostics.hpp
            kokkos-execution/impl/dispatch_label.hpp
            kokkos-execution/impl/domain.hpp
            kokkos-execution/impl/empty.hpp
            kokkos-execution/impl/env.hpp
            kokkos-execution/impl/event.hpp
            kokkos-execution/impl/fixed_string.hpp
            kokkos-execution/impl/get_exec.hpp
            kokkos-execution/impl/HIP/dependency.hpp
            kokkos-execution/impl/HIP/event.hpp
            kokkos-execution/impl/HPX/dependency.hpp
            kokkos-execution/impl/HPX/event.hpp
            kokkos-execution/impl/immovable.hpp
            kokkos-execution/impl/iteration_space.hpp
            kokkos-execution/impl/join_env_with_exec.hpp
            kokkos-execution/impl/label.hpp
            kokkos-execution/impl/macros.hpp
            kokkos-execution/impl/make_op_state.hpp
            kokkos-execution/impl/make_policy.hpp
            kokkos-execution/impl/optional_ref.hpp
            kokkos-execution/impl/optional_storage.hpp
            kokkos-execution/impl/pack.hpp
            kokkos-execution/impl/profiling.hpp
            kokkos-execution/impl/properties.hpp
            kokkos-execution/impl/queryable.hpp
            kokkos-execution/impl/receiver.hpp
            kokkos-execution/impl/sender_concepts.hpp
            kokkos-execution/impl/sender_introspection.hpp
            kokkos-execution/impl/SYCL/dependency.hpp
            kokkos-execution/impl/SYCL/event.hpp
            kokkos-execution/impl/schedule_from.hpp
            kokkos-execution/impl/schedulers.hpp
            kokkos-execution/impl/state.hpp
            kokkos-execution/impl/submitted.hpp
            kokkos-execution/impl/sync_wait.hpp
            kokkos-execution/impl/type_info.hpp
            kokkos-execution/impl/type_traits.hpp
            kokkos-execution/utils/ignore_warnings.hpp
            kokkos-execution/utils/streamers.hpp
)

target_compile_features(kokkosexecution INTERFACE cxx_std_20)

target_compile_definitions(kokkosexecution INTERFACE KOKKOS_IMPL_PUBLIC_INCLUDE)

target_link_libraries(kokkosexecution INTERFACE Kokkos::kokkoscore STDEXEC::stdexec)

# To be removed when either Kokkos properly ships mdspan as a module, or when Kokkos supports an external mdspan, see
# also https://github.com/kokkos/kokkos/issues/9545.
if(Kokkos_ENABLE_EXPERIMENTAL_CXX20_MODULES)
  add_library(kokkosexecutionmdspan)
  add_library(Kokkos::Execution::mdspan ALIAS kokkosexecutionmdspan)
  target_sources(
    kokkosexecutionmdspan PUBLIC FILE_SET cxx_modules TYPE CXX_MODULES FILES kokkos-execution/impl/mdspan.cppm
  )
  target_link_libraries(kokkosexecutionmdspan PUBLIC Kokkos::kokkoscore)
  target_link_libraries(kokkosexecution INTERFACE kokkosexecutionmdspan)
  install(
    TARGETS kokkosexecutionmdspan
    EXPORT KokkosExecutionTargets
    FILE_SET cxx_modules
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/KokkosExecution/src
  )
endif()

# Fix for the same issue as in https://github.com/kokkos/kokkos/issues/8977.
if(HPX IN_LIST Kokkos_DEVICES)
  target_link_options(kokkosexecution INTERFACE -latomic)
endif()

if(KokkosExecution_ENABLE_DEBUG_LOGGING)
  target_compile_definitions(kokkosexecution INTERFACE KOKKOS_EXECUTION_ENABLE_DEBUG_LOGGING)
  target_link_libraries(kokkosexecution INTERFACE $<BUILD_INTERFACE:plog::plog>)
endif()

# Find kokkos-utils.
if(KokkosExecution_ENABLE_EVENT_DISPATCH OR KokkosExecution_ENABLE_EXAMPLES OR KokkosExecution_ENABLE_TESTS)
  string(
    JSON
    KOKKOS_UTILS_VERSION
    GET
    "${DEPENDENCIES_JSON}"
    "github"
    "kokkos-utils"
    "version"
  )
  find_package(KokkosUtils ${KOKKOS_UTILS_VERSION} CONFIG REQUIRED)
  target_compile_definitions(kokkosexecution INTERFACE KOKKOS_EXECUTION_ENABLE_EVENT_DISPATCH)
  target_link_libraries(kokkosexecution INTERFACE $<BUILD_INTERFACE:Kokkos::kokkosutils>)
endif()

# Install.
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

configure_package_config_file(
  cmake/KokkosExecutionConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/KokkosExecutionConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/KokkosExecution
)

write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/KokkosExecutionConfigVersion.cmake" VERSION "${KokkosExecution_VERSION}"
  COMPATIBILITY ExactVersion
)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/KokkosExecutionConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/KokkosExecutionConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/KokkosExecution
)

install(
  TARGETS kokkosexecution
  EXPORT KokkosExecutionTargets
  FILE_SET headers
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

if(Kokkos_ENABLE_EXPERIMENTAL_CXX20_MODULES)
  install(
    EXPORT KokkosExecutionTargets
    FILE KokkosExecutionTargets.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/KokkosExecution
    NAMESPACE Kokkos::
    CXX_MODULES_DIRECTORY .
  )
else()
  install(
    EXPORT KokkosExecutionTargets
    FILE KokkosExecutionTargets.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/KokkosExecution
    NAMESPACE Kokkos::
  )
endif()

# Find Google Test.
if(KokkosExecution_ENABLE_EXAMPLES OR KokkosExecution_ENABLE_TESTS OR KokkosExecution_ENABLE_DOCS)
  string(JSON GTest_REQUIRED_VERSION GET "${DEPENDENCIES_JSON}" github googletest)

  find_package(GTest ${GTest_REQUIRED_VERSION} CONFIG REQUIRED)
endif()

# Helpers.
if(KokkosExecution_ENABLE_EXAMPLES OR KokkosExecution_ENABLE_TESTS)
  include(${CMAKE_SOURCE_DIR}/cmake/functions/path.cmake)
  include(${CMAKE_SOURCE_DIR}/cmake/modules/kokkos_exec_mapping.cmake)
endif()

# Testing.
if(KokkosExecution_ENABLE_TESTS)
  enable_testing()
  include(cmake/functions/environment.cmake)

  # Ask CMake to dump file-based detailed information about the build system. See also
  # https://cmake.org/cmake/help/latest/manual/cmake-file-api.7.html.
  cmake_file_api(
    QUERY
    API_VERSION
    1
    CACHE
    2
    TOOLCHAINS
    1
    CODEMODEL
    2
  )

  add_subdirectory(tests)
endif()

# Examples.
if(KokkosExecution_ENABLE_EXAMPLES)
  enable_testing()
  add_subdirectory(examples)
endif()

# Documentation.
if(KokkosExecution_ENABLE_DOCS)
  include(cmake/modules/doxygen.cmake)
  add_subdirectory(docs)
endif()
