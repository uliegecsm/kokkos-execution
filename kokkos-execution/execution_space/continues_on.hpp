#ifndef KOKKOS_EXECUTION_EXECUTION_SPACE_CONTINUES_ON_HPP
#define KOKKOS_EXECUTION_EXECUTION_SPACE_CONTINUES_ON_HPP

#include "kokkos-execution/execution_space/env.hpp"
#include "kokkos-execution/impl/attributes.hpp"
#include "kokkos-execution/impl/completion_signatures.hpp"
#include "kokkos-execution/impl/continues_on.hpp"
#include "kokkos-execution/impl/dependency.hpp"
#include "kokkos-execution/impl/receiver.hpp"

namespace Kokkos::Execution::ExecutionSpaceImpl {

//! Receiver for @c stdexec::continues_on.
template <typename ParentOp, typename Env = stdexec::env_of_t<ParentOp>>
struct ContinuesOnReceiver : public Impl::Receiver<ParentOp, Env> {
    using exec_env_policy_t = typename ParentOp::exec_env_policy_t;

    using Impl::Receiver<ParentOp, Env>::submitted;

    template <Kokkos::ExecutionSpace... Execs>
    requires(sizeof...(Execs) > 0)
    void submitted(Impl::OptionalConstEventRef<Execs>... deps) && noexcept {
        this->parent_op->submit(deps...);
    }

    [[nodiscard]]
    constexpr auto
        get_env() const noexcept -> join_env_with_exec_t<exec_env_policy_t, Env, typename ParentOp::execution_space> {
        return join_env_with_exec<exec_env_policy_t>(
            stdexec::get_env(*this->parent_op), Impl::get_exec(*this->parent_op).get());
    }
};

template <stdexec::scheduler Schd, stdexec::receiver Rcvr>
struct ContinuesOnOpStateBase {
    using execution_space = typename std::remove_cvref_t<Schd>::execution_space;

    Impl::State<execution_space>* state;
    Rcvr rcvr;

    constexpr explicit ContinuesOnOpStateBase(const Schd& schd, Rcvr rcvr_)
        noexcept(std::is_nothrow_move_constructible_v<Rcvr>)
        : state(schd.state)
        , rcvr(std::move(rcvr_)) {
    }

    [[nodiscard]]
    constexpr auto query(Impl::get_exec_t) const noexcept -> Impl::ExecutionSpaceRef<execution_space> {
        return Impl::ExecutionSpaceRef<execution_space>{state->exec};
    }

    KOKKOS_EXECUTION_GET_ENV(Rcvr, this->rcvr)
};

/**
 * @brief Operation state for @c stdexec::continues_on.
 *
 * @todo Handle the stop signal. Don't hop when a stop signal is received. Take into account the stop signal in the
 *       completion signatures.
 */
template <stdexec::scheduler Schd, stdexec::sender Sndr, stdexec::receiver Rcvr>
struct ContinuesOnOpState
    : public Impl::Immovable
    , public ContinuesOnOpStateBase<Schd, Rcvr> {
    using operation_state_concept = Impl::SubmittedOperationStateTag;

    using base_t = ContinuesOnOpStateBase<Schd, Rcvr>;
    using execution_space = typename base_t::execution_space;

    using exec_env_policy_t = std::conditional_t<
        std::same_as<stdexec::__completion_domain_of_t<stdexec::set_value_t, Sndr, stdexec::env_of_t<Rcvr>>, Domain>,
        WithExecEnvPolicy,
        WithoutExecEnvPolicy
    >;

    using rcvr_t = ContinuesOnReceiver<ContinuesOnOpState, stdexec::env_of_t<Rcvr>>;
    using inner_op_state_t = stdexec::connect_result_t<Sndr, rcvr_t>;

    using completion_signal_policy_t =
        Impl::ContinuesOn::completion_signal_policy_t<inner_op_state_t, execution_space, Rcvr>;

    using optional_dependency_t = Impl::ContinuesOn::optional_dependency_for_t<inner_op_state_t, execution_space>;

    [[no_unique_address]]
    optional_dependency_t dependency{};
    inner_op_state_t inner_op_state;

    constexpr explicit ContinuesOnOpState(
        Sndr&& sndr, // NOLINT(cppcoreguidelines-rvalue-reference-param-not-moved)
        Schd&& schd, // NOLINT(cppcoreguidelines-rvalue-reference-param-not-moved)
        Rcvr rcvr)
        noexcept(
            std::is_nothrow_constructible_v<base_t, Rcvr&&, Schd&&> && stdexec::__nothrow_connectable<Sndr&&, rcvr_t>)
        : base_t(std::forward<Schd>(schd), std::move(rcvr))
        , inner_op_state(stdexec::connect(std::forward<Sndr>(sndr), rcvr_t{this})) {
    }

    void complete(stdexec::set_value_t) noexcept {
        stdexec::set_value(std::move(this->rcvr));
    }

    template <typename Error>
    void complete(stdexec::set_error_t, Error&& error) noexcept {
        stdexec::set_error(std::move(this->rcvr), std::forward<Error>(error));
    }

    void complete(stdexec::set_stopped_t) noexcept {
        stdexec::set_stopped(std::move(this->rcvr));
    }

    void submit() noexcept {
        const auto& exec_from = Impl::get_exec(this->inner_op_state).get();
        const auto& exec_to = Impl::get_exec(*this).get();
        try {
            this->dependency.emplace(exec_to, exec_from);
        } catch (...) {
            stdexec::set_error(std::move(this->rcvr), std::current_exception());
            return;
        }
        if constexpr (std::same_as<completion_signal_policy_t, Impl::SubmittedPolicy::OrderOnExec>) {
            std::move(this->rcvr).submitted();
        } else {
            static_assert(std::same_as<completion_signal_policy_t, Impl::SyncPolicy::InlineFenceExec>);
            stdexec::set_value(std::move(this->rcvr));
        }
    }

    template <Kokkos::ExecutionSpace... Execs>
    requires(sizeof...(Execs) > 0)
    void submit(Impl::OptionalConstEventRef<Execs>... deps) noexcept {
        const auto& exec_to = Impl::get_exec(*this).get();
        try {
            Impl::depend_on(exec_to, deps...);
        } catch (...) {
            stdexec::set_error(std::move(this->rcvr), std::current_exception());
            return;
        }
        if constexpr (std::same_as<completion_signal_policy_t, Impl::SubmittedPolicy::OrderOnExec>) {
            std::move(this->rcvr).submitted();
        } else {
            static_assert(std::same_as<completion_signal_policy_t, Impl::SyncPolicy::InlineFenceExec>);
            stdexec::set_value(std::move(this->rcvr));
        }
    }

    void start() & noexcept {
        stdexec::start(inner_op_state);
    }
};

//! Sender for @c stdexec::continues_on.
template <stdexec::scheduler Schd, stdexec::sender Sndr>
struct ContinuesOnSender {
    using sender_concept = stdexec::sender_tag;

    KOKKOS_EXECUTION_COMPL_SIGS_KEEP(ContinuesOnSender, Sndr)

    template <stdexec::receiver Rcvr>
    constexpr auto connect(Rcvr rcvr) && noexcept(
        std::is_nothrow_constructible_v<ContinuesOnOpState<Schd, Sndr, Rcvr>, Sndr&&, Schd&&, Rcvr&&>)
        -> ContinuesOnOpState<Schd, Sndr, Rcvr> {
        return ContinuesOnOpState<Schd, Sndr, Rcvr>{
            std::forward<Sndr>(sndr), std::forward<Schd>(schd), std::move(rcvr)};
    }

    KOKKOS_EXECUTION_IMPL_FORWARDING_ATTRIBUTES_GET_ENV(Sndr, sndr)

    Schd schd;
    Sndr sndr; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
};

template <>
struct TransformSenderFor<stdexec::continues_on_t> {
    template <typename Env, Impl::is_instance_of<Scheduler> Schd, stdexec::sender Sndr>
    auto
        operator()(const Env&, stdexec::continues_on_t, Schd&& schd, Sndr&& sndr) const KOKKOS_EXECUTION_RETURNS_BRACED(
            (ContinuesOnSender<Schd, Sndr>),
            std::forward<Schd>(schd),
            std::forward<Sndr>(sndr))
};

} // namespace Kokkos::Execution::ExecutionSpaceImpl

#endif // KOKKOS_EXECUTION_EXECUTION_SPACE_CONTINUES_ON_HPP
