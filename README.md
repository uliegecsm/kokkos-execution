[![Documentation](https://img.shields.io/badge/docs-Sphinx-blueviolet)](https://uliegecsm.github.io/kokkos-execution/)
[![Run tests](https://github.com/uliegecsm/kokkos-execution/actions/workflows/test.yml/badge.svg)](https://github.com/uliegecsm/kokkos-execution/actions/workflows/test.yml)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/uliegecsm/kokkos-execution/blob/HEAD/.pre-commit-config.yaml)
[![License: LGPL v3](https://img.shields.io/badge/License-LGPL_v3-blue.svg)](https://www.gnu.org/licenses/lgpl-3.0)

# kokkos-execution

`kokkos-execution` is a header-only C++ library
that customizes `std::execution`, the C++26 framework for asynchronous execution based on senders and receivers,
for the [`Kokkos`](https://github.com/kokkos/kokkos/) performance portability library.
It uses [`stdexec`](https://github.com/NVIDIA/stdexec/), the reference implementation of `std::execution`.

`kokkos-execution` lets you express your operations as sender pipelines,
and lower them transparently to either of these two `Kokkos` programming models:
1. [execution space](https://kokkos.org/kokkos-core-wiki/ProgrammingGuide/Machine-Model.html#execution-space-instances)
2. [graph](https://kokkos.org/kokkos-core-wiki/ProgrammingGuide/Graph.html)

A thorough comparison of these programming models can be found [here](https://orbi.uliege.be/handle/2268/348774).

The full documentation is available [here](https://uliegecsm.github.io/kokkos-execution/).

## Example

A sequence of operations can be written as a sender
and easily lowered to either an execution space instance or a graph:
```c++
auto ops = Kokkos::Execution::parallel_for("label for A", 17, Functor_A{...})
         | stdexec::bulk(stdexec::par, N_B, Functor_B{...})
         | Kokkos::Execution::parallel_for(Kokkos::range_slice<size_t, size_t>{3, 42}, Functor_C{...});

// Lower onto an execution space instance.
const Kokkos::Execution::ExecutionSpaceContext<Exec> ectx{exec};
stdexec::sync_wait(stdexec::schedule(ectx.get_scheduler()) | ops);

// Lower onto a graph.
const Kokkos::Execution::GraphContext<Exec> gctx{exec};
stdexec::sync_wait(stdexec::schedule(gctx.get_scheduler()) | ops);
```

More examples are available [here](examples/).

## Contributing

See our [contribution guidelines](CONTRIBUTING.md).
