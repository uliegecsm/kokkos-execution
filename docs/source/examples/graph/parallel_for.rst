A sequence of ``parallel_for`` nodes
====================================

This example creates the same sequence of three ``parallel_for`` nodes twice:
first with the Kokkos_ graph API, and then with :doxygen:`Kokkos::Execution::GraphContext`.

Each node writes a character to a range of a view:

.. literalinclude:: ../../../../examples/graph/example_parallel_for.cpp
   :language: c++
   :start-at: template <char Value, typename ViewType>
   :end-before: template <Kokkos::ExecutionSpace Exec>

The nodes run one after the other, each on a narrower range than its predecessor,
so that the view eventually holds ``ABCBA``.

.. mermaid::
   :caption: The graph that both variants of the example create.

   flowchart LR
       R((root)) --> A["parallel_for<br/>'A' in [0, 5)"] --> B["parallel_for<br/>'B' in [1, 4)"] --> C["parallel_for<br/>'C' in [2, 3)"]

With the Kokkos_ graph API, the graph is created, its nodes are added one after the other,
and the graph is submitted and waited for:

.. literalinclude:: ../../../../examples/graph/example_parallel_for.cpp
   :language: c++
   :start-at: void with_kokkos_graph() const {
   :end-before: //! Create the sequence with @ref Kokkos::Execution::GraphContext.
   :dedent: 4

With :doxygen:`Kokkos::Execution::GraphContext`, the same graph results from a sender:

.. literalinclude:: ../../../../examples/graph/example_parallel_for.cpp
   :language: c++
   :start-at: void with_graph_context() const {
   :end-before: protected:
   :dedent: 4

The complete source of this example is :repofile:`examples/graph/example_parallel_for.cpp`
(see also the :doxygenpage:`reference manual <examples_2graph_2example_parallel_for_8cpp-example.html>`).
