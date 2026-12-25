.. _examples:

Examples
========

Running the examples
--------------------

The CI/CD pipelines build and run the examples in `Docker` containers for a variety of configurations.
The most convenient way to build and run the examples yourself without reconstructing the dependencies
is to reuse one of our images (see :ref:`cicd`).

For example, for an ``x86_64`` platform, targeting a compiler toolchain using ``gcc`` as the compiler,
the image ``gnu-15-OpenMP-Release`` may be used.

Start a container in interactive mode:

.. code-block:: bash

   docker run --rm -it ghcr.io/uliegecsm/kokkos-execution/kokkos-execution:gnu-15-OpenMP-Release

Then, inside the container:

.. code-block:: bash

   git clone https://github.com/uliegecsm/kokkos-execution.git /workspace/kokkos-execution
   cd /workspace/kokkos-execution

   git submodule init --recursive --update

   cmake -S . --preset=gnu-OpenMP \
       -DKokkosExecution_ENABLE_EXAMPLES=ON \
       -DKokkosExecution_ENABLE_TESTS=OFF \
       -DKokkosExecution_ENABLE_DOCS=OFF

   cmake --build --preset=gnu-OpenMP
   ctest --preset=gnu-OpenMP

For another configuration, choose the corresponding image,
and select the ``preset`` matching the targeted compiler toolchain.

Building and running the examples with your own compiler toolchain and Kokkos_ installation is also possible.
It requires:

- a compiler that supports C++20 (the :ref:`CI/CD pipelines <cicd>` also exercise C++23 and C++26);
- CMake_;
- a Kokkos_ installation;
- stdexec_, which is bundled as a ``git`` submodule in ``external/stdexec``;
- `CPM.cmake`_ |cpm_version|, which is expected in ``/opt/cpm-<version>/CPM.cmake``;
- a kokkos-utils_ installation;
- a GoogleTest_ installation.

The CI/CD pipelines currently build and run the examples with Kokkos_ |kokkos_sha| and kokkos-utils_ |kokkos_utils_sha|.

Overview of the examples
------------------------

.. toctree::
   :maxdepth: 2

   examples/graph
