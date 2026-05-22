#ifndef KOKKOS_EXECUTION_GRAPH_HPP
#define KOKKOS_EXECUTION_GRAPH_HPP

#include "kokkos-execution/stdexec.hpp"

#include "Kokkos_Macros.hpp"
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#    include "Kokkos_Core.hpp"
#endif

#include "kokkos-execution/graph/bulk.hpp"
#include "kokkos-execution/graph/continues_on.hpp"
#include "kokkos-execution/graph/domain.hpp"
#include "kokkos-execution/graph/parallel_for.hpp"
#include "kokkos-execution/graph/parallel_reduce.hpp"
#include "kokkos-execution/graph/schedule_from.hpp"
#include "kokkos-execution/graph/sync_wait.hpp"
#include "kokkos-execution/graph/then.hpp"
#include "kokkos-execution/graph/when_all.hpp"
#include "kokkos-execution/impl/forward_progress_guarantee.hpp"
#include "kokkos-execution/impl/schedulers.hpp"
#include "kokkos-execution/impl/state.hpp"

namespace Kokkos::Execution {

namespace GraphImpl {

//!  Scheduler for a @c Kokkos::Experimental::Graph.
template <Kokkos::ExecutionSpace Exec>
struct Scheduler {
    //! As per https://eel.is/c++draft/exec.sched#1.
    using scheduler_concept = stdexec::scheduler_tag;

    using execution_space = Exec;

    template <stdexec::receiver Rcvr>
    struct OpState
        : public Impl::Immovable
        , public Impl::ScheduleOpStateBase<Rcvr> {
        using operation_state_concept = stdexec::operation_state_tag;

        Impl::State<execution_space>* state;

        [[nodiscard]]
        constexpr auto query(Impl::get_exec_t) const noexcept -> Impl::ExecutionSpaceRef<execution_space> {
            return Impl::ExecutionSpaceRef{state->exec};
        }
    };

    struct Sender {
        using sender_concept = stdexec::sender_tag;

        KOKKOS_EXECUTION_IMPL_SCHEDULE_SENDER_GET_COMPLETION_SIGNATURES

        //! See https://github.com/NVIDIA/stdexec/blob/5076be2b35de2e78330201b888d82c81b8cb428b/include/nvexec/stream_context.cuh#L110.
        struct Attributes {
            template <typename... Env>
            [[nodiscard]]
            constexpr auto
                query(stdexec::get_completion_scheduler_t<stdexec::set_value_t>, Env...) const noexcept -> Scheduler {
                return {state};
            }

            template <typename... Env>
            [[nodiscard]]
            constexpr auto
                query(stdexec::get_completion_domain_t<stdexec::set_value_t>, Env...) const noexcept -> Domain {
                return {};
            }

            Impl::State<Exec>* state;
        };

        template <typename Self, typename Rcvr>
        requires stdexec::receiver_of<Rcvr, stdexec::completion_signatures_of_t<Self, stdexec::env_of_t<Rcvr>>>
        [[nodiscard]]
        auto STDEXEC_EXPLICIT_THIS_BEGIN(connect)(this Self&& self, Rcvr rcvr)
            KOKKOS_EXECUTION_RETURNS_BRACED(OpState<Rcvr>, {}, {std::move(rcvr)}, std::forward<Self>(self).env.state)
        STDEXEC_EXPLICIT_THIS_END(connect)

        [[nodiscard]]
        constexpr auto get_env() const noexcept -> const Attributes& {
            return env;
        }

        Attributes env;
    };

    [[nodiscard]]
    constexpr auto
        query(stdexec::get_forward_progress_guarantee_t) const noexcept -> stdexec::forward_progress_guarantee {
        return Impl::forward_progress_guarantee_of_v<Exec>;
    }

    [[nodiscard]]
    constexpr auto schedule() const noexcept -> Sender {
        return {state};
    }

    [[nodiscard]]
    constexpr auto query(stdexec::get_completion_domain_t<stdexec::set_value_t>) const noexcept -> Domain {
        return {};
    }

    [[nodiscard]]
    constexpr auto query(stdexec::get_completion_scheduler_t<stdexec::set_value_t>) const noexcept -> Scheduler {
        return {state};
    }

    [[nodiscard]]
    friend bool operator==(const Scheduler&, const Scheduler&) noexcept = default;

    Impl::State<Exec>* state;
};

} // namespace GraphImpl

//! Execution context using @c Kokkos::Experimental::Graph under the hood.
template <Kokkos::ExecutionSpace Exec>
struct GraphContext {
    using execution_space = Exec;

    using state_t = Impl::State<execution_space>;

    state_t m_state;

    explicit GraphContext(execution_space exec) // NOLINT(performance-unnecessary-value-param)
        : m_state{std::move(exec)} {
    }

    auto get_scheduler() const noexcept -> GraphImpl::Scheduler<execution_space> {
        return {const_cast<state_t*>(&m_state)};
    }
};

} // namespace Kokkos::Execution

#endif // KOKKOS_EXECUTION_GRAPH_HPP
