#ifndef TESTS_UTILS_FUNCTORS_SET_VIEW_VALUES_HPP
#define TESTS_UTILS_FUNCTORS_SET_VIEW_VALUES_HPP

#include "Kokkos_Macros.hpp"
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#    include "Kokkos_Core.hpp"
#endif

namespace Tests::Utils::Functors {

template <typename ViewType, typename ViewType::value_type... Values>
struct SetViewValues {
    static_assert(ViewType::rank() == 1, "SetViewValues only supports rank-1 views.");
    static_assert(sizeof...(Values) > 0, "SetViewValues needs at least one value.");

    using value_type = typename ViewType::value_type;

#if !defined(KOKKOS_COMPILER_NVCC)
    static constexpr
#endif
        value_type values[sizeof...(Values)] = {Values...};

    ViewType data;

    template <std::integral T>
    KOKKOS_FUNCTION void operator()(const T index) const noexcept {
        if constexpr (Kokkos::is_view_v<ViewType>) {
            data(index) = values[index];
        } else {
            data[index] = values[index];
        }
    }
};

} // namespace Tests::Utils::Functors

#endif // TESTS_UTILS_FUNCTORS_SET_VIEW_VALUES_HPP
