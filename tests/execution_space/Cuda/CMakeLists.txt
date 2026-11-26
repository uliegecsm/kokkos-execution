find_package(Python 3.10 REQUIRED Interpreter)

add_one_simple_test(NAME continues_on)
add_test(NAME tests_execution_space_Cuda_continues_on.trace
         COMMAND ${Python_EXECUTABLE} -m pytest -vvv --log-cli-level=info -s
                 ${CMAKE_CURRENT_SOURCE_DIR}/test_continues_on.py
)
