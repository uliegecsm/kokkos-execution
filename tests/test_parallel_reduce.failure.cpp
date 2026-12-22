#include "kokkos-execution/parallel_reduce.hpp"

#include "tests/utils/functors/no_op.hpp"

int main() {
    using functor_t = Tests::Utils::Functors::NoOp<true, false, false>;

    auto sndr =
        Kokkos::Execution::parallel_reduce(stdexec::just(42), Kokkos::dims<1, int>{42}, functor_t{}, functor_t{});

    stdexec::sync_wait(std::move(sndr));
}
