#include "kokkos-execution/parallel_for.hpp"

#include "tests/utils/functors/no_op.hpp"

int main() {
    auto sndr = Kokkos::Execution::parallel_for(
        stdexec::just(42), Kokkos::dims<1, int>{42}, Tests::Utils::Functors::NoOp<true, false, false>{});

    stdexec::sync_wait(std::move(sndr));
}
