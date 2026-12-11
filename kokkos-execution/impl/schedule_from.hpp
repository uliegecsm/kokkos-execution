#ifndef KOKKOS_EXECUTION_IMPL_SCHEDULE_FROM_HPP
#define KOKKOS_EXECUTION_IMPL_SCHEDULE_FROM_HPP

#include "kokkos-execution/impl/submitted.hpp"

//! @todo The utilities from @ref kokkos-execution/execution_space/env.hpp used here should be promoted to @ref Kokkos::Execution::Impl.
#include "kokkos-execution/execution_space/env.hpp"

namespace Kokkos::Execution::Impl::ScheduleFrom {

template <typename InnerOp, typename Rcvr>
concept signals_submitted = Impl::signals_submitted<InnerOp> && Impl::supports_submitted_order_on<Rcvr>;

template <typename InnerOp, typename Rcvr>
using completion_signal_policy_t = std::conditional_t<
    ScheduleFrom::signals_submitted<InnerOp, Rcvr>,
    Impl::SubmittedPolicy::OrderOnExec,
    Impl::SyncPolicy::InlineFenceExec
>;

template <typename ParentOp, typename Env>
struct Receiver : public Impl::Receiver<ParentOp, Env> {
    using exec_env_policy_t = typename ParentOp::exec_env_policy_t;

    [[nodiscard]]
    constexpr auto get_env() const noexcept -> ExecutionSpaceImpl::extend_env_with_exec_t<exec_env_policy_t, Env> {
        return ExecutionSpaceImpl::extend_env_with_exec<exec_env_policy_t>(stdexec::get_env(*this->parent_op));
    }
};

} // namespace Kokkos::Execution::Impl::ScheduleFrom

#endif // KOKKOS_EXECUTION_IMPL_SCHEDULE_FROM_HPP
