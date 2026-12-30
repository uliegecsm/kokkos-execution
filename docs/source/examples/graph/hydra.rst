A ``when_all`` with a configurable number of branches
=====================================================

This example creates a ``stdexec::when_all`` with one branch per character of a string.
Each branch (a "head" of the hydra) writes its own character to its own slot of a view:

.. literalinclude:: ../../../../examples/graph/example_hydra.cpp
   :language: c++
   :start-at: template <typename ViewType, char Value, std::size_t Index>
   :end-before: template <Kokkos::ExecutionSpace Exec>

.. literalinclude:: ../../../../examples/graph/example_hydra.cpp
   :language: c++
   :start-at: //! One branch (head) per character.
   :end-at: static constexpr std::string_view pattern
   :dedent: 4

Each branch starts on the scheduler of a :doxygen:`Kokkos::Execution::GraphContext`.
The branches are thus lowered to nodes of the same graph, which are joined by ``stdexec::when_all``:

.. literalinclude:: ../../../../examples/graph/example_hydra.cpp
   :language: c++
   :start-at: void run() const {
   :end-before: protected:
   :dedent: 4

.. mermaid::
   :caption: The graph has one node per character of the pattern.

   flowchart TB
       R((root)) --> H0["then<br/>'S'"] --> W((when_all))
       R --> H1["then<br/>'O'"] --> W
       R --> H2["then<br/>'R'"] --> W
       R --> H3["then<br/>'R'"] --> W
       R --> H4["then<br/>'Y'"] --> W
       R --> H5["..."] --> W
       R --> H13["then<br/>'S'"] --> W

The example prints:

.. code-block:: text

   The Lernaean hydra has 14 heads. They all spoke at once, inside the graph, and said: 'SORRY HERACLES'.
   Every head survived the labours. Want a bigger monster? Add characters to 'pattern'.

The complete source of this example is :repofile:`examples/graph/example_hydra.cpp`
(see also the :doxygenpage:`reference manual <examples_2graph_2example_hydra_8cpp-example.html>`).
