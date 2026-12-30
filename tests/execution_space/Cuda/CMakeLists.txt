find_package(Python 3.12 REQUIRED Interpreter)

find_package(KokkosTools REQUIRED COMPONENTS kp_nvtx_connector)

add_one_basic_test(NAME continues_on ADDITIONAL_LINK_LIBRARIES Kokkos::Execution)
add_test(NAME tests_execution_space_Cuda_continues_on.trace
         COMMAND ${Python_EXECUTABLE} -m pytest -vvv --log-cli-level=info -s
                 ${CMAKE_CURRENT_SOURCE_DIR}/test_continues_on.py
)
test_environment(tests_execution_space_Cuda_continues_on.trace CMAKE_BINARY_DIR set ${CMAKE_BINARY_DIR})
test_environment(tests_execution_space_Cuda_continues_on.trace CMAKE_CURRENT_BINARY_DIR set ${CMAKE_CURRENT_BINARY_DIR})
test_environment(
  tests_execution_space_Cuda_continues_on.trace KOKKOS_TOOLS_NVTX_CONNECTOR_LIB set
  $<TARGET_FILE:KokkosTools::kp_nvtx_connector>
)
