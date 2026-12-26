.. _install:

Installing `kokkos-execution`
=============================

`kokkos-execution` is a header-only library.
It is configured and installed with CMake_, and is consumed through the ``Kokkos::Execution`` target.

Requirements
------------

`kokkos-execution` requires:

- a compiler that supports C++20 (the :ref:`CI/CD pipelines <cicd>` also exercise C++23 and C++26);
- CMake_;
- a Kokkos_ installation;
- stdexec_, which is bundled as a ``git`` submodule in ``external/stdexec``;
- `CPM.cmake`_ |cpm_version|, which is expected in ``/opt/cpm-<version>/CPM.cmake``.

The tests and the examples additionally require GoogleTest_ and kokkos-utils_.
Debug logging requires plog_, which is bundled as a ``git`` submodule in ``external/plog``.

The library is developed against the latest version of stdexec_.
The versions of Kokkos_ and of the other dependencies using in the CI/CD pipelines are recorded in :repofile:`dependencies.json`:

.. literalinclude:: ../../dependencies.json
   :language: json

The CI/CD pipelines build Kokkos_ from the commit |kokkos_sha|_ and apply the patches in :repofile:`patches`, if any.

Installing
----------

Unless you intend to run the tests and the examples, they can be disabled together with the debug logging.
The installation then only depends on Kokkos_ and on stdexec_, which is installed alongside `kokkos-execution`:

.. code-block:: bash

   cmake -S . --preset=gnu-OpenMP \
       -DKokkosExecution_ENABLE_DEBUG_LOGGING=OFF \
       -DKokkosExecution_ENABLE_EXAMPLES=OFF \
       -DKokkosExecution_ENABLE_TESTS=OFF

   cmake --build --preset=gnu-OpenMP
   cmake --install build-with-gnu-OpenMP --prefix /opt/kokkos-execution

Here, ``/opt/kokkos-execution`` stands for the installation prefix of your choice,
and ``gnu-OpenMP`` for the preset matching your compiler toolchain and Kokkos_ configuration.

Using `kokkos-execution` in your project
----------------------------------------

Once installed, `kokkos-execution` is found with ``find_package``,
and is used by linking against the ``Kokkos::Execution`` target:

.. code-block:: cmake

   cmake_minimum_required(VERSION 4.0.0)

   project(my-project LANGUAGES CXX)

   find_package(KokkosExecution CONFIG REQUIRED)

   add_executable(my-app main.cpp)
   target_link_libraries(my-app PRIVATE Kokkos::Execution)

To ensure that `kokkos-execution` was installed correctly, the following ``main.cpp`` can be used.
It runs an empty operation on each of the two execution contexts that `kokkos-execution` provides
(see :ref:`overview`):

.. code-block:: c++

   #include "Kokkos_Core.hpp"

   #include "kokkos-execution/execution_space.hpp"
   #include "kokkos-execution/graph.hpp"

   int main(int argc, char* argv[]) {
       const Kokkos::ScopeGuard guard{argc, argv};
       {
           const Kokkos::DefaultExecutionSpace exec{};
           const Kokkos::Execution::ExecutionSpaceContext ctx{exec};
           stdexec::sync_wait(stdexec::schedule(ctx.get_scheduler()) | stdexec::then(KOKKOS_LAMBDA(){}));
       }
       {
           const Kokkos::DefaultExecutionSpace exec{};
           const Kokkos::Execution::GraphContext ctx{exec};
           stdexec::sync_wait(stdexec::schedule(ctx.get_scheduler()) | stdexec::then(KOKKOS_LAMBDA(){}));
       }
       return EXIT_SUCCESS;
   }

The project is then configured, built and run as follows:

.. code-block:: bash

   cmake -S . -B build -DCMAKE_CXX_COMPILER=g++ -DKokkosExecution_ROOT=/opt/kokkos-execution
   cmake --build build
   ./build/my-app

The CI/CD pipelines run the same verification for each tested configuration (see :repofile:`tests/install_test.sh`).

CMake options
-------------

The following options are available when configuring `kokkos-execution`:

.. literalinclude:: ../../CMakeLists.txt
   :language: cmake
   :start-at: option(KokkosExecution_ENABLE_CLANG_TIDY
   :end-before: foreach(KE_OPTION
