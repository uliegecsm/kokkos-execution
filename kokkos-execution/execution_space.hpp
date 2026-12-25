#ifndef KOKKOS_EXECUTION_EXECUTION_SPACE_HPP
#define KOKKOS_EXECUTION_EXECUTION_SPACE_HPP

#include "kokkos-execution/stdexec.hpp"

#include "Kokkos_Macros.hpp"
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#    include "Kokkos_Core.hpp"
#endif

#include "kokkos-execution/execution_space/bulk.hpp"
#include "kokkos-execution/execution_space/continues_on.hpp"
#include "kokkos-execution/execution_space/domain.hpp"
#include "kokkos-execution/execution_space/parallel_for.hpp"
#include "kokkos-execution/execution_space/parallel_reduce.hpp"
#include "kokkos-execution/execution_space/schedule_from.hpp"
#include "kokkos-execution/execution_space/scoped_region.hpp"
#include "kokkos-execution/execution_space/sync_wait.hpp"
#include "kokkos-execution/execution_space/then.hpp"
#include "kokkos-execution/execution_space/when_all.hpp"
#include "kokkos-execution/impl/join_env_with_exec.hpp"
#include "kokkos-execution/impl/schedulers.hpp"
#include "kokkos-execution/impl/state.hpp"

namespace Kokkos::Execution {

namespace ExecutionSpaceImpl {

/**
 * @brief Scheduler for a @c Kokkos execution space.
 *
 * Note that storing a @c Kokkos execution space instance and moving it around
 * generally implies a shared pointer copy, see https://github.com/kokkos/kokkos/pull/8807.
 */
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

            // because for "empty" parallel regions there is nothing to do and we complete directly (on the thread that called start)
            // while for non-empty regions, we dispatch asynchronously on the device but there is a synchronization barrier
            // like a fence or event wait, also on the thread that called start.
            // so if asynchrnous_affine means "takes time, but comes back to you on the same thread" than ok
            // Question: can this query influence the start scheduler ? Probably not.
            //              but does it influence the completion scheduler ? Propbably not...
            [[nodiscard]]
            constexpr auto query(exec::get_completion_behavior_t<stdexec::set_value_t>) const noexcept {
                return exec::completion_behavior::inline_completion | exec::completion_behavior::asynchronous_affine;
            }

            Impl::State<Exec>* state;
        };

        template <typename Self, typename Rcvr>
        requires stdexec::receiver_of<Rcvr, stdexec::completion_signatures_of_t<Self, stdexec::env_of_t<Rcvr>>>
        [[nodiscard]]
        auto STDEXEC_EXPLICIT_THIS_BEGIN(
            connect)(this Self&&, Rcvr rcvr) KOKKOS_EXECUTION_RETURNS_BRACED(OpState<Rcvr>, {}, {std::move(rcvr)})
        STDEXEC_EXPLICIT_THIS_END(connect)

        [[nodiscard]]
        constexpr auto get_env() const noexcept -> const Attributes& {
            return env;
        }

        Attributes env;
    };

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

} // namespace ExecutionSpaceImpl

/**
 * @brief Execution context using a @c Kokkos execution space under the hood.
 *
 * For instance, if @p Exec is @c Kokkos::Cuda, the following holds true:
 *  1. The execution context will be the @c Cuda stream stored by the @c Kokkos::Cuda instance in @ref Kokkos::Execution::Impl::State.
 *  2. The execution resource is the GPU the stream is attached to.
 */
template <Kokkos::ExecutionSpace Exec>
struct ExecutionSpaceContext {
    using execution_space = Exec;

    using state_t = Impl::State<execution_space>;

    state_t m_state;

    explicit ExecutionSpaceContext(execution_space exec) // NOLINT(performance-unnecessary-value-param)
        : m_state{std::move(exec)} {
    }

    auto get_scheduler() const noexcept -> ExecutionSpaceImpl::Scheduler<execution_space> {
        return {const_cast<state_t*>(&m_state)};
    }
};

} // namespace Kokkos::Execution

#endif // KOKKOS_EXECUTION_EXECUTION_SPACE_HPP
