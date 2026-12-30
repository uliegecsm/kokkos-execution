.. _overview:

Overview
========

`kokkos-execution` is a header-only C++ library that customizes ``std::execution``,
the C++26 framework for asynchronous execution based on senders and receivers :cite:`P2300R10`,
for the Kokkos_ performance portability library :cite:`ctrott-2022`.
It uses stdexec_, the reference implementation of ``std::execution`` :cite:`nvidia-stdexec`.

With ``std::execution``, work is described as a sender:
senders are composed from algorithms such as ``then``, ``bulk`` or ``when_all``,
and schedulers determine where and the execution mechanism by which the work runs.
`kokkos-execution` provides schedulers that can lower work to the execution mechanisms of
either of these two Kokkos_ programming models:

   .. rubric:: Execution space

   The operations are enqueued into `execution space instances`_.
   Operations enqueued into the same instance run in the order in which they were enqueued,
   whereas operations enqueued into different instances may potentially run concurrently.

   .. rubric:: Graph

   The operations are the nodes of a `Kokkos graph`_, and its edges are the dependencies between them.
   The graph is defined, instantiated, and then submitted as a whole.
   Compile-time sender introspection determines whether the work is lowered to a single graph,
   or whether multiple sub-graphs of operations must be defined.

.. mermaid::

   flowchart LR
       P["<b>sender</b><br/>parallel_for | bulk | then | then | ..."]
       E["<b>execution space instance</b><br/>operations enqueued in order"]
       G["<b>graph</b><br/>operations as nodes, dependencies as edges"]
       P -- "ExecutionSpaceContext" --> E
       P -- "GraphContext" --> G

A thorough comparison of the execution space and graph programming models
can be found in :cite:`tomasetti-2026-kokkos-graph`.

Execution contexts
------------------

`kokkos-execution` provides the following execution contexts:

1. :doxygen:`Kokkos::Execution::ExecutionSpaceContext`, defined in :repofile:`kokkos-execution/execution_space.hpp`
2. :doxygen:`Kokkos::Execution::GraphContext`, defined in :repofile:`kokkos-execution/graph.hpp`

How operation dependencies are expressed?
-----------------------------------------

When using :doxygen:`Kokkos::Execution::ExecutionSpaceContext`, dependencies are expressed either
through execution space ordering or using events, defined in :repofile:`kokkos-execution/impl/event.hpp`.

When using :doxygen:`Kokkos::Execution::GraphContext`, dependencies are expressed
through underlying Kokkos_ graph edges.

Algorithms
----------

Standard algorithms are customized for each of these contexts.
`kokkos-execution` also provides the algorithms :doxygen:`Kokkos::Execution::parallel_for`
and :doxygen:`Kokkos::Execution::parallel_reduce`, and the facility :doxygen:`Kokkos::Execution::memory_allocation`
for structured memory allocation.

The following sender adaptors describe work, and are lowered to the matching Kokkos_ construct:

.. list-table::
   :header-rows: 1

   * - Sender adaptor
     - :doxygen:`ExecutionSpaceContext <Kokkos::Execution::ExecutionSpaceContext>`
     - :doxygen:`GraphContext <Kokkos::Execution::GraphContext>`
   * - ``stdexec::then``
     - ``Kokkos::single``
     - ``then`` node
   * - ``stdexec::bulk``
     - ``Kokkos::parallel_for``
     - ``then_parallel_for`` node
   * - :doxygen:`Kokkos::Execution::parallel_for`
     - ``Kokkos::parallel_for``
     - ``then_parallel_for`` node
   * - :doxygen:`Kokkos::Execution::parallel_reduce`
     - ``Kokkos::parallel_reduce``
     - ``then_parallel_reduce`` node

The following sender adaptors structure the sender:

* ``stdexec::when_all`` joins several branches.
  On a graph, the branches are joined into an aggregate node with ``Kokkos::Experimental::when_all``.
* ``stdexec::continues_on`` transitions to another scheduler,
  and makes the work that follows depend on the work that precedes.
* ``stdexec::sync_wait`` connects the sender, starts the resulting operation state, and waits for it to complete.
  One ore more graphs are defined when the sender is connected, and submitted when the operation state is started.

The sender adaptors are customized to avoid unnecessary synchronization points.
For instance, a sequence of operations lowered to an execution space instance is only fenced once, when it is waited for.

Supported backends
------------------

All of the following Kokkos_ backends are supported and exercised in :ref:`CI <cicd>`:

.. list-table::
   :header-rows: 1

   * - Kokkos_ backend
     - Supported
   * - ``Serial``
     - yes
   * - ``Threads``
     - with restrictions
   * - ``OpenMP``
     - yes
   * - ``HPX``
     - yes
   * - ``Cuda``
     - yes
   * - ``HIP``
     - yes
   * - ``SYCL``
     - yes

.. note::

   The ``Kokkos::Threads`` backend requires that parallel regions be launched from the thread that initialized Kokkos_.
   Many tests are thus disabled.
