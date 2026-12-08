#ifndef KOKKOS_EXECUTION_IMPL_TYPE_TRAITS_HPP
#define KOKKOS_EXECUTION_IMPL_TYPE_TRAITS_HPP

#if defined(__cpp_impl_reflection)
#    include <meta>
#endif
#include <type_traits>
#include <utility>

#include "Kokkos_Macros.hpp"

#include "stdexec/__detail/__meta.hpp"

namespace Kokkos::Execution::Impl {

/**
 * @brief Yields the type of member @p _member_ as accessed from expression @p _Self_,
 *        preserving the @c cv and @c ref qualifiers of @p _Self_.
 *
 * Useful for propagating value category from a deducing-this parameter to one of its members.
 */ // NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define KOKKOS_EXECUTION_IMPL_MEMBER_CVREF_T(_Self_, _member_) decltype((std::declval<_Self_>()._member_))

/**
 * @brief Equivalent to @c std::forward<_Self_>(_self_).
 *
 * Avoids @c clang-tidy @c bugprone-use-after-move heuristic issues.
 */ // NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define KOKKOS_EXECUTION_IMPL_FORWARD_THIS(_Self_, _self_)     static_cast<_Self_&&>(_self_)

//! Index of the first @c T in @p Ts for which @c Predicate<T>::value is @c true, or @c sizeof...(Ts) if none.
template <template <typename> typename Predicate, typename... Ts>
inline constexpr std::size_t find_first_index_v =
    sizeof...(Ts) - stdexec::__mcall<stdexec::__mfind_if<stdexec::__q1<Predicate>, stdexec::__msize>, Ts...>::value;

#if defined(__cpp_impl_reflection)
template <typename T, template <typename...> typename Templ>
concept is_instance_of = std::meta::has_template_arguments(^^T) && std::meta::template_of(^^T) == ^^Templ;
#else
template <typename T, template <typename...> typename Templ>
concept is_instance_of = stdexec::__is_instance_of<T, Templ>;
#endif

} // namespace Kokkos::Execution::Impl

#endif // KOKKOS_EXECUTION_IMPL_TYPE_TRAITS_HPP
