if(CMAKE_BUILD_TYPE MATCHES "^(Release|RelWithDebInfo)$")

  cmake_path(SET SOURCE_FILE "test_move_elision.cpp")
  cmake_path(ABSOLUTE_PATH SOURCE_FILE)

  get_parent_relpath_repr(DIRECTORY "${PROJECT_SOURCE_DIR}" FILENAME "${SOURCE_FILE}")

  set(TEST_NAME "${gprr_PARENT_RELPATH_REPR}_move_elision")

  # The test compiles the source file itself, for each length of the composition of senders that it needs. This object
  # library tells it how.
  add_library(${TEST_NAME} OBJECT ${SOURCE_FILE})
  target_compile_definitions(${TEST_NAME} PRIVATE COMPOSITION_LENGTH=1)
  target_link_libraries(${TEST_NAME} PRIVATE Kokkos::Execution)

  find_package(Python REQUIRED COMPONENTS Interpreter)

  add_test(NAME ${TEST_NAME} COMMAND ${Python_EXECUTABLE} -m pytest -vvv --log-cli-level=info -s
                                     ${CMAKE_CURRENT_SOURCE_DIR}/test_move_elision.py
  )

  test_environment(${TEST_NAME} PYTHONPATH path_list_prepend ${CMAKE_SOURCE_DIR})
  test_environment(${TEST_NAME} CMAKE_BINARY_DIR set ${CMAKE_BINARY_DIR})
  test_environment(${TEST_NAME} CMAKE_CURRENT_BINARY_DIR set ${CMAKE_CURRENT_BINARY_DIR})
  test_environment(${TEST_NAME} TARGET_NAME set ${TEST_NAME})

  set_tests_properties(${TEST_NAME} PROPERTIES LABELS "codegen")
else()
  message(WARNING "Tests on the elision of moves are disabled because CMAKE_BUILD_TYPE is '${CMAKE_BUILD_TYPE}'.")
endif()
