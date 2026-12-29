find_package(Python 3.10 REQUIRED Interpreter)

# find_package( KokkosTools REQUIRED COMPONENTS kp_nvtx_connector )

add_one_basic_test(NAME continues_on ADDITIONAL_LINK_LIBRARIES Kokkos::Execution)
add_test(NAME tests_execution_space_Cuda_continues_on.trace
         COMMAND ${Python_EXECUTABLE} -m pytest -vvv --log-cli-level=info -s
                 ${CMAKE_CURRENT_SOURCE_DIR}/test_continues_on.py
)
test_environment(tests_execution_space_Cuda_continues_on.trace CMAKE_BINARY_DIR set ${CMAKE_BINARY_DIR})
test_environment(tests_execution_space_Cuda_continues_on.trace CMAKE_CURRENT_BINARY_DIR set ${CMAKE_CURRENT_BINARY_DIR})
test_environment(
  tests_execution_space_Cuda_continues_on.trace KOKKOS_TOOLS_NVTX_CONNECTOR_LIB set
  "/opt/kokkos-tools-e2b8dc1a7b2fe8ad094b02662133799223d862b1/clang-HPX-Cuda/lib/libkp_nvtx_connector.so"
)
# test_environment(KOKKOS_TOOLS_NVTX_CONNECTOR_LIB set $<TARGET_FILE:KokkosTools::kp_nvtx_connector>)
