#ifndef KOKKOS_EXECUTION_TESTS_UTILS_CHECK_ATTRIBUTES_HPP
#define KOKKOS_EXECUTION_TESTS_UTILS_CHECK_ATTRIBUTES_HPP

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/impl/sync_wait.hpp"

/**
 * @file
 *
 * Check the completion attributes of a sender, both as written by the user (uncustomized) and once transformed by its
 * domain (customized).
 */

namespace Tests::Utils {

//! What a sender is expected to report.
enum class Completes {
    //! Values only: no error scheduler is reported.
    ValueOnly,
    //! Values and errors, on the same completion scheduler.
    OnOneScheduler,
    //! Values and errors, but no completion scheduler at all, like @c stdexec::when_all.
    OnNoScheduler
};

template <stdexec::sender Sndr, typename Domain, Completes completes>
consteval bool check_one_sender_attributes() {
    using env_t = stdexec::__sync_wait::__env;
    using attrs_t = stdexec::env_of_t<Sndr>;

    constexpr bool has_errors = stdexec::completion_signatures_of_t<Sndr, env_t>{}.__count(stdexec::set_error) > 0;
    static_assert(has_errors == (completes != Completes::ValueOnly));

    static_assert(
        std::same_as<stdexec::__completion_domain_of_t<stdexec::set_value_t, Sndr, env_t>, Domain>,
        "Unexpected value completion domain.");

    if constexpr (has_errors) {
        static_assert(
            std::same_as<stdexec::__completion_domain_of_t<stdexec::set_error_t, Sndr, env_t>, Domain>,
            "Unexpected error completion domain.");
    }

    constexpr bool has_value_scheduler =
        std::invocable<stdexec::get_completion_scheduler_t<stdexec::set_value_t>, attrs_t, env_t>;
    constexpr bool has_error_scheduler =
        std::invocable<stdexec::get_completion_scheduler_t<stdexec::set_error_t>, attrs_t, env_t>;

    static_assert(has_value_scheduler == (completes != Completes::OnNoScheduler));
    static_assert(has_error_scheduler == (completes == Completes::OnOneScheduler));

    return true;
}

//! Check both the uncustomized @p Sndr and the sender its domain transforms it into.
template <stdexec::sender Sndr, typename Domain, Completes completes>
consteval bool check_attributes() {
    using transformed_t = std::remove_cvref_t<stdexec::transform_sender_result_t<Sndr, stdexec::__sync_wait::__env>>;

    return check_one_sender_attributes<Sndr, Domain, completes>()
        && check_one_sender_attributes<transformed_t, Domain, completes>();
}

} // namespace Tests::Utils

#endif // KOKKOS_EXECUTION_TESTS_UTILS_CHECK_ATTRIBUTES_HPP
