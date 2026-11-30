#ifndef TESTS_UTILS_FUNCTORS_ALWAYS_ABORT_HPP
#define TESTS_UTILS_FUNCTORS_ALWAYS_ABORT_HPP

#include "Kokkos_Macros.hpp"
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#    include "Kokkos_Core.hpp"
#endif

#include "kokkos-execution/impl/fixed_string.hpp"

namespace Tests::Utils::Functors {

template <std::size_t N>
struct AlwaysAbort {
    Kokkos::Execution::Impl::FixedString<N> message;

    constexpr AlwaysAbort(Kokkos::Execution::Impl::FixedString<N> msg) noexcept // NOLINT(google-explicit-constructor)
        : message(std::move(msg)) {
    }

    template <typename... Args>
    KOKKOS_FUNCTION void operator()(Args&&...) const {
        Kokkos::abort(message.data);
    }
};

template <std::size_t N>
AlwaysAbort(const char (&)[N]) -> AlwaysAbort<N>;

} // namespace Tests::Utils::Functors

#endif // TESTS_UTILS_FUNCTORS_ALWAYS_ABORT_HPP
