#ifndef KOKKOS_EXECUTION_IMPL_PACK_INDEXING_HPP
#define KOKKOS_EXECUTION_IMPL_PACK_INDEXING_HPP

#include "kokkos-execution/stdexec.hpp"

/**
 * @file
 *
 * This file contains utilities to select one element of a pack.
 *
 * If @c C++26 pack indexing (see @cite P2662R3) is available, it is used.
 * Otherwise, the element is selected through @c stdexec utilities.
 */

// NOLINTBEGIN(cppcoreguidelines-macro-usage)
#if defined(__cpp_pack_indexing)
#    define KOKKOS_EXECUTION_IMPL_HAS_PACK_INDEXING 1
#else
#    define KOKKOS_EXECUTION_IMPL_HAS_PACK_INDEXING 0
#endif
// NOLINTEND(cppcoreguidelines-macro-usage)

namespace Kokkos::Execution::Impl {

#if KOKKOS_EXECUTION_IMPL_HAS_PACK_INDEXING
PRAGMA_DIAGNOSTIC_PUSH
PRAGMA_DIAGNOSTIC_IGNORED("-Wc++26-extensions")
template <std::size_t Index, typename... Ts>
using pack_element_t = Ts...[Index];

template <std::size_t Index, typename... Ts>
requires(Index < sizeof...(Ts))
[[nodiscard]]
constexpr auto get(Ts&&... values) noexcept // NOLINT(cppcoreguidelines-missing-std-forward)
    -> decltype(auto) {
    return std::forward<Ts...[Index]>(values...[Index]);
}

PRAGMA_DIAGNOSTIC_POP
#else
template <std::size_t Index, typename... Ts>
using pack_element_t = stdexec::__m_at_c<Index, Ts...>;

template <std::size_t Index, typename... Ts>
requires(Index < sizeof...(Ts))
[[nodiscard]]
constexpr auto get(Ts&&... values) noexcept -> decltype(auto) {
    return std::get<Index>(std::forward_as_tuple(std::forward<Ts>(values)...));
}
#endif

} // namespace Kokkos::Execution::Impl

#endif // KOKKOS_EXECUTION_IMPL_PACK_INDEXING_HPP
