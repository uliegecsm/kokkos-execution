.. _cicd:

CI/CD
=====

The CI/CD pipelines build `kokkos-execution` and run its tests and examples for a variety of configurations.

The current CI/CD strategy matrix (see :repofile:`.github/workflows/test.yml`) covers:

- Kokkos_ backends: ``Serial``, ``Threads``, ``OpenMP``, ``HPX``, ``Cuda``, ``HIP`` and ``SYCL``
- compilers: ``g++``, ``clang++``, ``nvcc``, ``hipcc`` and ``icpx``
- C++20, C++23 and C++26, including C++20 modules and C++26 reflection
- ``Debug`` and ``Release`` builds
- the address, leak and thread sanitizers
- the ``linux/amd64`` and ``linux/arm64`` platforms

For each entry in the strategy matrix, the CI/CD pipelines:

1. configure and build `kokkos-execution` with the matching CMake_ preset, treating compiler warnings as errors;
2. run the tests and the examples;
3. install `kokkos-execution`, and build and run a small project that uses the installation (see :repofile:`tests/install_test.sh`).

Tests
-----

Tests do not rely solely on result correctness.
Through the `Kokkos Tools`_ hooks,
they also assert that the expected sequence of Kokkos_ API calls (such as parallel dispatch or fence)
actually takes place.
Such Kokkos_ API tracing assertions are made by using kokkos-utils_,
which provides the matcher machinery used to express and check the expected sequences.

For instance, the following test checks that lowering a ``parallel_for`` to a graph creates a graph,
adds one node after its root node, submits the graph and fences only once:

.. literalinclude:: ../../tests/graph/test_parallel_for.cpp
   :language: c++
   :start-at: TEST_F(TEST_CATEGORY(ParallelForTest), parallel_for_schedule)
   :end-before: //! @test Check that @ref Kokkos::Execution::parallel_for with a @c stdexec::starts_on works.

Tests can be found in :repofile:`tests`.
What each of them checks is listed in the :doxygenpage:`reference manual <test.html>`.

.. _images:

Images
------

The CI/CD pipelines run in `Docker` containers.
For each configuration, an image contains the compiler toolchain
and the dependencies of `kokkos-execution`, including a Kokkos_ installation (see :repofile:`docker/dockerfile`).

The tag of an image is made of the compiler and its version, the Kokkos_ backends enabled in addition to ``Serial``,
the build type and, if any, the architectures that Kokkos_ is built for.
The C++ standard is the one that Kokkos_ is built with.

The images are public and can be pulled anonymously from the GitHub Container Registry:

.. code-block:: bash

   docker pull ghcr.io/uliegecsm/kokkos-execution/kokkos-execution:TAG

This documentation is built in the documentation image, which adds the Python packages
listed in :repofile:`requirements/requirements.python.docs.txt` to the image tagged ``gnu-15-OpenMP-Release``
(see :repofile:`docker/dockerfile.docs`).
