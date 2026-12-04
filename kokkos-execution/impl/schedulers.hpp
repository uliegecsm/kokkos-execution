#ifndef KOKKOS_EXECUTION_IMPL_SCHEDULERS_HPP
#define KOKKOS_EXECUTION_IMPL_SCHEDULERS_HPP

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/impl/immovable.hpp"

namespace Kokkos::Execution::Impl {

template <typename Env>
using delegation_scheduler_of_t = stdexec::__query_result_t<const Env&, stdexec::get_delegation_scheduler_t>;

/**
 * Compute the completion signatures of a schedule sender, depending on the environment (especially the stop token).
 *
 * Inspired by https://github.com/NVIDIA/stdexec/blob/d82c1708ccd531a1053f263f78d1d56df4e30587/include/stdexec/__detail/__run_loop.hpp#L290-302.
 */
#define KOKKOS_EXECUTION_IMPL_SCHEDULE_SENDER_GET_COMPLETION_SIGNATURES                                                \
    template <typename, typename Env>                                                                                  \
    [[nodiscard]]                                                                                                      \
    static consteval auto get_completion_signatures() noexcept {                                                       \
        if constexpr (stdexec::unstoppable_token<stdexec::stop_token_of_t<Env>>) {                                     \
            return stdexec::completion_signatures<stdexec::set_value_t()>{};                                           \
        } else {                                                                                                       \
            return stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_stopped_t()>{};                 \
        }                                                                                                              \
    }

template <stdexec::receiver Rcvr>
struct ScheduleOpStateBase : public Impl::Immovable {
    using operation_state_concept = stdexec::operation_state_tag;

    Rcvr rcvr;

    //! Inspired by https://github.com/NVIDIA/stdexec/blob/d82c1708ccd531a1053f263f78d1d56df4e30587/include/stdexec/__detail/__run_loop.hpp#L146.
    void start() & noexcept {
        static_assert(noexcept(stdexec::get_stop_token(std::declval<stdexec::env_of_t<Rcvr>>()).stop_requested()));

        // NOLINTNEXTLINE(bugprone-branch-clone)
        if constexpr (stdexec::unstoppable_token<stdexec::stop_token_of_t<stdexec::env_of_t<Rcvr>>>) {
            stdexec::set_value(std::move(rcvr));
        } else if (stdexec::get_stop_token(stdexec::get_env(rcvr)).stop_requested()) {
            stdexec::set_stopped(std::move(rcvr));
        } else {
            stdexec::set_value(std::move(rcvr));
        }
    }
};

} // namespace Kokkos::Execution::Impl

#endif // KOKKOS_EXECUTION_IMPL_SCHEDULERS_HPP
