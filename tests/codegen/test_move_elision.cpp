#include <array>

#include "kokkos-execution/execution_space.hpp"
#include "kokkos-execution/parallel_for.hpp"

#include "tests/utils/functors/sum_indices.hpp"

#if !defined(COMPOSITION_LENGTH)
#    error "COMPOSITION_LENGTH must be defined."
#endif

namespace Tests::Codegen {

using execution_space = Kokkos::DefaultExecutionSpace;

using context_t = Kokkos::Execution::ExecutionSpaceContext<execution_space>;
using scheduler_t = decltype(std::declval<const context_t>().get_scheduler());

using value_t = int;
using view_s_t = Kokkos::View<value_t, Kokkos::SharedSpace>;
using functor_t = Tests::Utils::Functors::SumIndices<view_s_t>;

using array_of_functors_t = std::array<functor_t, COMPOSITION_LENGTH>;

stdexec::sender auto compose(const scheduler_t& schd, array_of_functors_t&& array_of_functors) {
    return std::apply(
        [&]<typename... Ts>(Ts&&... functors) { // NOLINT(cppcoreguidelines-missing-std-forward)
            static_assert((std::same_as<Ts, functor_t> && ...));
            return (stdexec::schedule(schd) | ... | Kokkos::Execution::parallel_for(10, std::forward<Ts>(functors)));
        },
        std::move(array_of_functors));
}

} // namespace Tests::Codegen
