#ifndef KOKKOS_EXECUTION_IMPL_SCHEDULE_FROM_HPP
#define KOKKOS_EXECUTION_IMPL_SCHEDULE_FROM_HPP

#include "kokkos-execution/impl/submitted.hpp"

namespace Kokkos::Execution::Impl::ScheduleFrom {

/**
 * Concepts for determining the appropriate completion signal policy based on the
 * properties of the inner operation and the receiver.
 *
 * @note These concepts currently assume that if the receiver is a submitted receiver,
 *       it is a receiver of our @c continues_on customization. Hence, in the case of
 *       the execution space customization, checking for @c supports_submitted<Rcvr>
 *       is sufficient to determine that it supports both execution space ordering and event
 *       dependency, that is, that it may be called as @c Rcvr::submitted() (order_on)
 *       or @c Rcvr::submitted(deps...) (depend_on).
 *
 * @todo Strengthen the concepts to avoid relying implicitly on this property.
 */
///@{
template <typename InnerOp, typename Rcvr>
concept signals_submitted_order_on = Impl::signals_submitted_order_on<InnerOp> && Impl::supports_submitted<Rcvr>;

template <typename InnerOp, typename Rcvr>
concept signals_submitted_depend_on = Impl::signals_submitted_depend_on<InnerOp> && Impl::supports_submitted<Rcvr>;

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

} // namespace Kokkos::Execution::Impl::ScheduleFrom

#endif // KOKKOS_EXECUTION_IMPL_SCHEDULE_FROM_HPP
