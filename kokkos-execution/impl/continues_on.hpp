#ifndef KOKKOS_EXECUTION_IMPL_CONTINUES_ON_HPP
#define KOKKOS_EXECUTION_IMPL_CONTINUES_ON_HPP

#include "kokkos-execution/impl/dependency.hpp"
#include "kokkos-execution/impl/empty.hpp"
#include "kokkos-execution/impl/get_exec.hpp"
#include "kokkos-execution/impl/submitted.hpp"

namespace Kokkos::Execution::Impl::ContinuesOn {

template <typename InnerOp, typename ExecTo, typename Rcvr>
concept signals_submitted_order_on =
    ((Impl::signals_submitted_order_on<InnerOp> && std::same_as<ExecTo, Impl::exec_of_t<InnerOp>>)
     || (Impl::signals_submitted_depend_on<InnerOp>
         && stdexec::__mapply<
             stdexec::__many_of<stdexec::__mbind_front<stdexec::__qi<stdexec::__msame_as>, ExecTo>>,
             typename InnerOp::inner_op_state_t::child_execs_t
         >::value))
    && Impl::supports_submitted_order_on<Rcvr>;

template <typename InnerOp, typename ExecTo, typename Rcvr>
using completion_signal_policy_t = std::conditional_t<
    ContinuesOn::signals_submitted_order_on<InnerOp, ExecTo, Rcvr>,
    Impl::SubmittedPolicy::OrderOnExec,
    Impl::SyncPolicy::InlineFenceExec
>;

template <typename InnerOp, typename ExecTo, typename Rcvr>
struct DependencyFor {
    using type = Impl::Empty;
};

template <typename InnerOp, typename ExecTo, typename Rcvr>
requires Impl::signals_submitted_order_on<InnerOp> && std::same_as<ExecTo, Impl::exec_of_t<InnerOp>>
      && Impl::supports_submitted_order_on<Rcvr>
struct DependencyFor<InnerOp, ExecTo, Rcvr> {
    using type = Impl::Dependency<ExecTo>;
};

template <typename InnerOp, typename ExecTo, typename Rcvr>
using dependency_for_t = typename DependencyFor<InnerOp, ExecTo, Rcvr>::type;

//! If no dependency is needed, return @ref Impl::Empty so that @c [[no_unique_address]] can be used.
template <typename InnerOp, typename ExecTo, typename Rcvr>
using optional_dependency_for_t = std::conditional_t<
    Impl::empty<dependency_for_t<InnerOp, ExecTo, Rcvr>>,
    Impl::Empty,
    std::optional<dependency_for_t<InnerOp, ExecTo, Rcvr>>
>;

} // namespace Kokkos::Execution::Impl::ContinuesOn

#endif // KOKKOS_EXECUTION_IMPL_CONTINUES_ON_HPP
