#include "Kokkos_Profiling_ProfileSection.hpp"

#include "kokkos-execution/execution_space.hpp"

#include "tests/utils/functors/increment.hpp"

int main(int argc, char* argv[]) {
    const Kokkos::ScopeGuard guard{argc, argv};
    {
        const auto [exec_A, exec_B] = Kokkos::Experimental::partition_space(Kokkos::Cuda{}, 1, 1);

        Kokkos::Profiling::ProfilingSection profiling_section{"continues_on"};
        profiling_section.start();

        const Kokkos::Execution::ExecutionSpaceContext esc_A{exec_A}, esc_B{exec_B};

        const Kokkos::View<int, Kokkos::CudaSpace> data(Kokkos::view_alloc(exec_A, "data"));

        stdexec::sync_wait(
            stdexec::schedule(esc_A.get_scheduler()) | THEN_INCREMENT(data)
            | stdexec::continues_on(esc_B.get_scheduler()) | THEN_INCREMENT(data));

        profiling_section.stop();
    }
}
