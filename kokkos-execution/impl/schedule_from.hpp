#ifndef KOKKOS_EXECUTION_IMPL_SCHEDULE_FROM_HPP
#define KOKKOS_EXECUTION_IMPL_SCHEDULE_FROM_HPP

#include "kokkos-execution/impl/join_env_with_exec.hpp"
#include "kokkos-execution/impl/submitted.hpp"

namespace Kokkos::Execution::Impl::ScheduleFrom {

/**
 * Concepts for determining the appropriate completion signal policy based on the
 * properties of the inner operation and the receiver.
 */
///@{
template <typename InnerOp, typename Rcvr>
concept signals_submitted_order_on = Impl::signals_submitted_order_on<InnerOp>
                                  && Impl::supports_submitted_order_on<Rcvr>;

template <typename Rcvr>
struct SupportsSubmittedDependOn {
    template <typename... Execs>
    // NOLINTNEXTLINE(bugprone-reserved-identifier)
    using __f = std::bool_constant<Impl::supports_submitted_depend_on<Rcvr, Execs...>>;
};

template <typename InnerOp, typename Rcvr>
concept signals_submitted_depend_on =
    Impl::signals_submitted_depend_on<InnerOp>
    && stdexec::__mapply<SupportsSubmittedDependOn<Rcvr>, typename InnerOp::child_execs_t>::value;

template <typename InnerOp, typename Rcvr>
using completion_signal_policy_t = std::conditional_t<
    ScheduleFrom::signals_submitted_order_on<InnerOp, Rcvr>,
    Impl::SubmittedPolicy::OrderOnExec,
    std::conditional_t<
        ScheduleFrom::signals_submitted_depend_on<InnerOp, Rcvr>,
        Impl::SubmittedPolicy::DependOnEvent,
        Impl::SyncPolicy::InlineFenceExec
    >
>;
///@}

template <typename ParentOp, typename Env>
struct Receiver : public Impl::Receiver<ParentOp, Env> {
    using exec_env_policy_t = typename ParentOp::exec_env_policy_t;

    [[nodiscard]]
    constexpr auto get_env() const noexcept -> Impl::extend_env_with_exec_t<exec_env_policy_t, Env> {
        return Impl::extend_env_with_exec<exec_env_policy_t>(stdexec::get_env(*this->parent_op));
    }
};

} // namespace Kokkos::Execution::Impl::ScheduleFrom

#endif // KOKKOS_EXECUTION_IMPL_SCHEDULE_FROM_HPP
