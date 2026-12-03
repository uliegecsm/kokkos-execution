#ifndef KOKKOS_EXECUTION_EXECUTION_SPACE_OPERATION_STATE_HPP
#define KOKKOS_EXECUTION_EXECUTION_SPACE_OPERATION_STATE_HPP

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/execution_space/domain.hpp"
#include "kokkos-execution/impl/completion_signal.hpp"
#include "kokkos-execution/impl/env.hpp"
#include "kokkos-execution/impl/get_exec.hpp"
#include "kokkos-execution/impl/immovable.hpp"
#include "kokkos-execution/impl/make_op_state.hpp"
#include "kokkos-execution/impl/pack_indexing.hpp"
#include "kokkos-execution/impl/receiver.hpp"
#include "kokkos-execution/impl/sender_concepts.hpp"
#include "kokkos-execution/impl/submitted.hpp"
#include "kokkos-execution/impl/sync_wait.hpp"

namespace Kokkos::Execution::ExecutionSpaceImpl {

template <typename Clsr>
concept Closure = requires(const Clsr& clsr) {
    typename Clsr::execution_space;

    { clsr.submit() } -> std::same_as<void>;

    { clsr.get_policy() };
    requires Kokkos::ExecutionPolicy<std::remove_cvref_t<decltype(clsr.get_policy())>>;

    requires std::same_as<std::remove_cvref_t<decltype(clsr.get_policy().space())>, typename Clsr::execution_space>;
};

template <typename Exec, typename Rcvr>
consteval auto select_completion_signal_policy() {
    if constexpr (Impl::supports_submitted_order_on<Rcvr>) {
        return Impl::SubmittedPolicy::OrderOnExec{};
    } else if constexpr (Impl::supports_submitted_depend_on<Rcvr, Exec>) {
        return Impl::SubmittedPolicy::DependOnEvent{};
    } else if constexpr (
        Impl::has_non_blocking_dispatch<Exec>
        && stdexec::__queryable_with<stdexec::env_of_t<Rcvr>, stdexec::get_delegation_scheduler_t>) {
        return Impl::SyncPolicy::ScheduleWaitEvent{};
    } else {
        return Impl::SyncPolicy::InlineFenceExec{};
    }
}

template <stdexec::receiver Rcvr, Closure... Clsrs>
requires(sizeof...(Clsrs) > 0)
struct OpStateBase {
    using execution_space = typename Impl::pack_element_t<0, Clsrs...>::execution_space;

    //! Ensure that all closures are on the same execution space type.
    static_assert((std::same_as<typename Clsrs::execution_space, execution_space> && ...));

    using completion_signal_policy_t = decltype(select_completion_signal_policy<execution_space, Rcvr>());
    using completion_signal_t = Impl::CompletionSignal<completion_signal_policy_t, execution_space, Rcvr>;
    using closures_t = stdexec::__tuple<Clsrs...>;

    completion_signal_t completion_signal;
    closures_t clsrs;

    constexpr explicit OpStateBase(Rcvr rcvr, Clsrs&&... clsrs_) noexcept(
        std::is_nothrow_constructible_v<completion_signal_t, Rcvr&&>
        && (std::is_nothrow_move_constructible_v<Clsrs> && ...))
        : completion_signal(std::move(rcvr))
        , clsrs(stdexec::__mktuple(std::move(clsrs_)...)) {
    }

    constexpr explicit OpStateBase(Rcvr rcvr, closures_t&& clsrs_) noexcept(
        std::is_nothrow_constructible_v<completion_signal_t, Rcvr&&>
        && std::is_nothrow_move_constructible_v<closures_t>)
        : completion_signal(std::move(rcvr))
        , clsrs(std::move(clsrs_)) {
    }

    void complete(stdexec::set_value_t) noexcept {
        this->submit();
    }

    template <typename Error>
    void complete(stdexec::set_error_t, Error&& error) noexcept {
        stdexec::set_error(std::move(completion_signal.rcvr), std::forward<Error>(error));
    }

    void complete(stdexec::set_stopped_t) noexcept {
        stdexec::set_stopped(std::move(completion_signal.rcvr));
    }

    void submit() noexcept {
        try {
            stdexec::__apply([](auto&... clsr) { (clsr.submit(), ...); }, clsrs);
        } catch (...) {
            this->complete(stdexec::set_error, std::current_exception());
            return;
        }
        completion_signal.propagate(this->query(Impl::get_exec).get());
    }

    //! @note All @ref clsrs are assumed to reference the same execution space instance.
    [[nodiscard]]
    constexpr auto query(Impl::get_exec_t) const noexcept -> Impl::ExecutionSpaceRef<execution_space> {
        return Impl::ExecutionSpaceRef<execution_space>{stdexec::__get<0>(clsrs).state->exec};
    }

    KOKKOS_EXECUTION_GET_ENV(Rcvr, this->completion_signal.rcvr)
};

template <stdexec::sender Sndr, stdexec::receiver Rcvr, Closure... Clsrs>
requires(!Impl::dispatching_sender<Sndr>)
struct OpState
    : public Impl::Immovable
    , public OpStateBase<Rcvr, Clsrs...> {
    using operation_state_concept = Impl::SubmittedOperationStateTag;

    using base_t = OpStateBase<Rcvr, Clsrs...>;
    using rcvr_t = Impl::Receiver<base_t>;

    using inner_op_state_t = stdexec::connect_result_t<Sndr, rcvr_t>;

    // to be moved to the constructor
    static constexpr bool op_state_base_is_nothrow_constructible =
        std::is_nothrow_constructible_v<base_t, Rcvr&&, Clsrs&&...>;

    static constexpr bool inner_op_state_is_nothrow_constructible = stdexec::__nothrow_connectable<Sndr&&, rcvr_t>;

    inner_op_state_t inner_op_state;

    //! @bug Needed only for @ref test_any_sender.cpp.
#if defined(KOKKOS_EXECUTION_IMPL_OP_STATE_IMMOVABLE_FIX)
    STDEXEC_IMMOVABLE(OpState);
#endif

    constexpr explicit OpState(
        Sndr&& sndr, // NOLINT(cppcoreguidelines-rvalue-reference-param-not-moved)
        Rcvr&& rcvr_,
        Clsrs&&... clsrs_) noexcept(op_state_base_is_nothrow_constructible && inner_op_state_is_nothrow_constructible)
        : base_t(std::move(rcvr_), std::move(clsrs_)...)
        , inner_op_state(stdexec::connect(std::forward<Sndr>(sndr), rcvr_t{this})) {
    }

    constexpr explicit OpState(
        Sndr&& sndr, // NOLINT(cppcoreguidelines-rvalue-reference-param-not-moved)
        Rcvr&& rcvr_,
        typename base_t::closures_t&& clsrs_)
        noexcept(
            std::is_nothrow_constructible_v<base_t, Rcvr&&, typename base_t::closures_t&&>
            && inner_op_state_is_nothrow_constructible)
        : base_t(std::move(rcvr_), std::move(clsrs_))
        , inner_op_state(stdexec::connect(std::forward<Sndr>(sndr), rcvr_t{this})) {
    }

    void start() & noexcept {
        stdexec::start(inner_op_state);
    }
};

template <typename Sndr, typename Rcvr, typename... Clsrs>
using make_op_state_t = Impl::MakeOpState<Domain, OpState>::Huddle<Sndr, Rcvr, Clsrs...>;

template <typename Sndr, typename Rcvr, typename... Clsrs>
using op_state_t = typename make_op_state_t<Sndr, Rcvr, Clsrs...>::type;

} // namespace Kokkos::Execution::ExecutionSpaceImpl

#endif // KOKKOS_EXECUTION_EXECUTION_SPACE_OPERATION_STATE_HPP
