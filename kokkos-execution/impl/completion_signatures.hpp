#ifndef KOKKOS_EXECUTION_IMPL_COMPLETION_SIGNATURES_HPP
#define KOKKOS_EXECUTION_IMPL_COMPLETION_SIGNATURES_HPP

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/impl/diagnostics.hpp"

namespace Kokkos::Execution::Impl {

/**
 * @brief Concatenate @p Sndr completion signatures with @p ExtraSigs
 *        if @p Sndr sends on the value channel; otherwise return @p Sndr
 *        completion signatures unchanged.
 *
 * References:
 *  - https://github.com/NVIDIA/stdexec/commit/a0d95e90fc188f4f73328c4274551434edba3165
 *  - @cite P3557R3.
 */
template <stdexec::sender Sndr, stdexec::__valid_completion_signatures ExtraSigs, typename... Env>
consteval auto completion_signatures_add() {
    auto completions = stdexec::get_completion_signatures<Sndr, Env...>(); // NOLINT(misc-const-correctness)

    STDEXEC_IF_OK(completions) {
        if constexpr (completions.__count(stdexec::set_value) > 0) {
            return stdexec::__concat_completion_signatures(completions, ExtraSigs{});
        } else {
            return completions;
        }
    }
}

template <stdexec::sender Sndr, stdexec::__valid_completion_signatures ExtraSigs, typename... Env>
using completion_signatures_add_t = decltype(completion_signatures_add<Sndr, ExtraSigs, Env...>());

// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define KOKKOS_EXECUTION_COMPL_SIGS_ADD(_decayed_self_type_, _sndr_type_, ...)                                         \
    template <stdexec::__decays_to<_decayed_self_type_> Self, typename... Env>                                         \
    static consteval auto get_completion_signatures() {                                                                \
        return Kokkos::Execution::Impl::completion_signatures_add<                                                     \
            stdexec::__copy_cvref_t<Self, _sndr_type_>,                                                                \
            stdexec::completion_signatures<__VA_ARGS__>,                                                               \
            Env...                                                                                                     \
        >();                                                                                                           \
    }

// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define KOKKOS_EXECUTION_COMPL_SIGS_KEEP(_decayed_self_type_, _sndr_type_)                                             \
    template <stdexec::__decays_to<_decayed_self_type_> Self, typename... Env>                                         \
    static consteval auto get_completion_signatures() {                                                                \
        return stdexec::get_completion_signatures<stdexec::__copy_cvref_t<Self, _sndr_type_>, Env...>();               \
    }

/**
 * 1. Check that the @c stdexec::set_value_t completions of @c Child is either @c stdexec::set_value_t(), or is a not part of the completions.
 * 2. If @c Child completes with @c stdexec::set_value_t(), add signatures @c Sigs, otherwise add nothing.
 */
template <typename Self, typename Child, typename Sigs, typename... Env>
consteval auto get_completion_signatures_check_and_add_or_keep() {
    // NOLINTNEXTLINE(misc-const-correctness)
    auto completions = stdexec::get_completion_signatures<stdexec::__copy_cvref_t<Self, Child>, Env...>();
    STDEXEC_IF_OK(completions) {
        if constexpr (
            completions.__count(stdexec::set_value) > 1
            || (completions.__count(stdexec::set_value) == 1
                && !completions.template __contains<stdexec::set_value_t()>())) {
            return STDEXEC::__throw_compile_time_error<
                stdexec::_WHAT_(UNHANDLED_VALUE_COMPLETION),
                stdexec::_WHY_(BECAUSE_IT_TAKES_NO_VALUE_ARGUMENT),
                stdexec::_WHERE_(stdexec::_IN_ALGORITHM_, stdexec::tag_of_t<Self>),
                stdexec::_WITH_COMPLETION_SIGNATURES_(decltype(completions)),
                stdexec::_WITH_SENDER_(stdexec::__copy_cvref_t<Self, Child>),
                stdexec::_WITH_ENVIRONMENT_(Env...)
            >();
        } else if constexpr (completions.__count(stdexec::set_value) == 1) {
            return stdexec::__concat_completion_signatures(completions, Sigs{});
        } else {
            return completions;
        }
    }
}

// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define KOKKOS_EXECUTION_COMPL_SIGS_CHECK_AND_ADD_OR_KEEP(_decayed_self_type_, _sndr_type_)                            \
    template <stdexec::__decays_to<_decayed_self_type_> Self, typename... Env>                                         \
    static consteval auto get_completion_signatures() {                                                                \
        return get_completion_signatures_check_and_add_or_keep<Self, _sndr_type_, own_completions_t, Env...>();        \
    }

} // namespace Kokkos::Execution::Impl

#endif // KOKKOS_EXECUTION_IMPL_COMPLETION_SIGNATURES_HPP
