#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
KOKKOS_EXECUTION_STDEXEC_PRAGMA_DIAGNOSTIC_IGNORED
#include "exec/single_thread_context.hpp"
PRAGMA_DIAGNOSTIC_POP

#include "gtest/gtest.h"

#include "kokkos-utils/callbacks/ConjunctionMatcher.hpp"
#include "kokkos-utils/callbacks/RecorderListener.hpp"
#include "kokkos-utils/tests/scoped/callbacks/Manager.hpp"

#include "kokkos-execution/graph.hpp"

#include "tests/graph/event_discard_matcher.hpp"
#include "tests/graph/events.hpp"
#include "tests/utils/callback_matchers.hpp"
#include "tests/utils/category.hpp"
#include "tests/utils/functors/increment.hpp"
#include "tests/utils/functors/labeled.hpp"
#include "tests/utils/functors/no_op.hpp"
#include "tests/utils/functors/throws_when_copied.hpp"
#include "tests/utils/graph_context.hpp"
#include "tests/utils/sink_receiver.hpp"
#include "tests/utils/sync_wait.hpp"

/**
 * @addtogroup unittests
 *
 * Operation state @c Kokkos::Execution::GraphImpl::OpState and related
 * --------------------------------------------------------------------
 *
 * This group of tests check @ref Kokkos::Execution::GraphImpl::OpState
 * and its related types.
 *
 * The tests can be found in @ref tests/graph/test_operation_state.cpp.
 */

namespace Tests::GraphImpl {

using namespace Kokkos::utils::callbacks;

class TEST_CATEGORY(OpStateTest)
    : public Tests::Utils::GraphContextTest<TEST_EXECUTION_SPACE>
    , public Kokkos::utils::tests::scoped::callbacks::Manager {
   public:
    using recorder_listener_t = RecorderListener<
        ConjunctionMatcher<EventDiscardMatcher<TEST_EXECUTION_SPACE>, GraphEventDiscardMatcher<TEST_EXECUTION_SPACE>>,
        BeginFenceEvent,
        BeginParallelForEvent,
        AllocateDataEvent,
        DeallocateDataEvent,
        Kokkos::Execution::Impl::RecordEvent,
        Kokkos::Execution::Impl::WaitEvent,
        Kokkos::Execution::GraphImpl::GraphAddAggregateNodeEvent,
        Kokkos::Execution::GraphImpl::GraphAddNodeEvent,
        Kokkos::Execution::GraphImpl::GraphCreateEvent,
        Kokkos::Execution::GraphImpl::GraphInstantiateEvent,
        Kokkos::Execution::GraphImpl::GraphSubmitEvent
    >;

    using sync_wait_rcvr_t = Kokkos::Execution::Impl::SyncWait::Receiver<TEST_EXECUTION_SPACE, std::true_type>;

    using noop_t = Tests::Utils::Functors::NoOp<true, false, false>;
};

//! @test Check construction of flattened operation state from two parallel for senders.
consteval bool test_op_state_flattened_from_two() {
    using sndr_t = decltype(Kokkos::Execution::parallel_for(
        Kokkos::Execution::parallel_for(
            typename TEST_CATEGORY(OpStateTest)::schedule_sender_t(),
            "hello from pfor",
            Kokkos::RangePolicy<TEST_EXECUTION_SPACE>(0, 10),
            Tests::Utils::Functors::Labeled<'a'>{}),
        "hello again from pfor",
        Kokkos::RangePolicy<TEST_EXECUTION_SPACE>(0, 10),
        Tests::Utils::Functors::Labeled<'b'>{}));

    using op_state_t = stdexec::connect_result_t<sndr_t&&, Tests::Utils::SinkReceiver>;

    using clsr_0_t = Kokkos::Execution::GraphImpl::ParallelForClosure<
        Kokkos::Execution::parallel_for_t,
        TEST_EXECUTION_SPACE,
        Kokkos::Execution::Impl::ParallelForData<
            Tests::Utils::Functors::Labeled<'a'>,
            Kokkos::RangePolicy<TEST_EXECUTION_SPACE>,
            Kokkos::Execution::Impl::Label<std::string>
        >
    >;

    using clsr_1_t = Kokkos::Execution::GraphImpl::ParallelForClosure<
        Kokkos::Execution::parallel_for_t,
        TEST_EXECUTION_SPACE,
        Kokkos::Execution::Impl::ParallelForData<
            Tests::Utils::Functors::Labeled<'b'>,
            Kokkos::RangePolicy<TEST_EXECUTION_SPACE>,
            Kokkos::Execution::Impl::Label<std::string>
        >
    >;

    static_assert(std::same_as<
                  op_state_t,
                  Kokkos::Execution::GraphImpl::OpState<
                      typename TEST_CATEGORY(OpStateTest)::schedule_sender_t,
                      Tests::Utils::SinkReceiver,
                      clsr_0_t,
                      clsr_1_t
                  >
    >);

    static_assert(std::is_constructible_v<
                  op_state_t,
                  typename TEST_CATEGORY(OpStateTest)::schedule_sender_t,
                  Tests::Utils::SinkReceiver&&,
                  clsr_0_t&&,
                  clsr_1_t&&
    >);

    static_assert(!std::is_nothrow_constructible_v<
                  op_state_t,
                  typename TEST_CATEGORY(OpStateTest)::schedule_sender_t,
                  Tests::Utils::SinkReceiver&&,
                  clsr_0_t&&,
                  clsr_1_t&&
    >);

    //! The operation state takes its closures by rvalue reference: they cannot be passed as lvalues.
    static_assert(!std::is_constructible_v<
                  op_state_t,
                  typename TEST_CATEGORY(OpStateTest)::schedule_sender_t,
                  Tests::Utils::SinkReceiver&&,
                  clsr_0_t&,
                  clsr_1_t&
    >);

    return true;
}

static_assert(test_op_state_flattened_from_two());

//! @test Check @ref Kokkos::Execution::GraphImpl::connect_result_remains_on_graph_for for a non-dependent sender on @ref Kokkos::Execution::GraphImpl::Domain.
TEST_F(TEST_CATEGORY(OpStateTest), remains_on_graph_for_non_dependent_sender) {
    const context_t gctx{exec};

    stdexec::sender auto sndr = stdexec::schedule(gctx.get_scheduler()) | stdexec::then(noop_t{});

    using sndr_t = decltype(sndr);

    static_assert(stdexec::dependent_sender<sndr_t>);

    using outer_t = stdexec::connect_result_t<sndr_t, sync_wait_rcvr_t>;
    using inner_t = typename outer_t::inner_op_state_t;

    static_assert(Kokkos::Execution::Impl::is_instance_of<outer_t, Kokkos::Execution::GraphImpl::OpState>);
    static_assert(Kokkos::Execution::Impl::is_instance_of<
                  inner_t,
                  Kokkos::Execution::GraphImpl::Scheduler<TEST_EXECUTION_SPACE>::OpState
    >);

    static_assert(Kokkos::Execution::GraphImpl::RemainsOnGraphFor<outer_t, TEST_EXECUTION_SPACE>::value);
    static_assert(Kokkos::Execution::GraphImpl::RemainsOnGraphFor<inner_t, TEST_EXECUTION_SPACE>::value);

    static_assert(Kokkos::Execution::GraphImpl::connect_result_remains_on_graph_for<
                  TEST_EXECUTION_SPACE,
                  sndr_t,
                  sync_wait_rcvr_t
    >);

    const auto recorded_events = Tests::Utils::record_sync_wait<recorder_listener_t>(
        std::move(sndr)); // NOLINT(performance-move-const-arg)

    ASSERT_THAT(
        recorded_events,
        testing::ElementsAre(
            MATCHER_FOR_GRAPH_CREATE(device_handle),
            MATCHER_FOR_GRAPH_ADDNODE(
                recorded_events.at(0), device_handle, MATCHER_FOR_GRAPH_ROOT_NODE_OF(recorded_events.at(0))),
            MATCHER_FOR_GRAPH_SUBMIT(exec, recorded_events.at(0)),
            MATCHER_FOR_BEGIN_FENCE(exec, dispatch_label(exec, "sync_wait"))));
}

//! @test Check @ref Kokkos::Execution::GraphImpl::connect_result_remains_on_graph_for for a dependent sender partly on @ref Kokkos::Execution::GraphImpl::Domain.
TEST_F(TEST_CATEGORY(OpStateTest), remains_on_graph_for_dependent_sender_partly_on_graph_domain) {
    experimental::execution::single_thread_context stc{};
    const context_t gctx{exec};

    stdexec::sender auto sndr = stdexec::schedule(stc.get_scheduler()) | stdexec::then(noop_t{})
                              | stdexec::continues_on(gctx.get_scheduler()) | stdexec::then(noop_t{});

    using sndr_t = decltype(sndr);
    using op_state_t = stdexec::connect_result_t<sndr_t, sync_wait_rcvr_t>;

    static_assert(Kokkos::Execution::GraphImpl::graph_operation_state_for<op_state_t, TEST_EXECUTION_SPACE>);
    static_assert(stdexec::dependent_sender<sndr_t>);

    static_assert(!Kokkos::Execution::GraphImpl::connect_result_remains_on_graph_for<
                  TEST_EXECUTION_SPACE,
                  sndr_t,
                  sync_wait_rcvr_t
    >);

    KOKKOS_EXECUTION_THREADS_THROWS_ON_SYNC_WAIT_ASSERT_AND_SKIP(sndr)

    const auto recorded_events = Tests::Utils::record_sync_wait<recorder_listener_t>(
        std::move(sndr)); // NOLINT(performance-move-const-arg)

    ASSERT_THAT(
        recorded_events,
        testing::ElementsAre(
            MATCHER_FOR_GRAPH_CREATE(device_handle),
            MATCHER_FOR_GRAPH_ADDNODE(
                recorded_events.at(0), device_handle, MATCHER_FOR_GRAPH_ROOT_NODE_OF(recorded_events.at(0))),
            MATCHER_FOR_GRAPH_SUBMIT(exec, recorded_events.at(0)),
            MATCHER_FOR_BEGIN_FENCE(exec, dispatch_label(exec, "sync_wait"))));
}

/**
 * @test Check @ref Kokkos::Execution::GraphImpl::connect_result_remains_on_graph_for
 *       for a dependent sender on @ref Kokkos::Execution::GraphImpl::Domain with @c stdexec::continues_on.
 *
 * @bug It should not create two graphs.
 */
TEST_F(TEST_CATEGORY(OpStateTest), remains_on_graph_for_non_dependent_sender_with_continues_on) {
    const context_t gctx{exec};

    stdexec::sender auto sndr = stdexec::schedule(gctx.get_scheduler()) | stdexec::then(noop_t{})
                              | stdexec::continues_on(gctx.get_scheduler()) | stdexec::then(noop_t{});

    using sndr_t = decltype(sndr);
    static_assert(stdexec::dependent_sender<sndr_t>);

    using op_state_t = stdexec::connect_result_t<sndr_t, sync_wait_rcvr_t>;

    static_assert(Kokkos::Execution::GraphImpl::graph_operation_state_for<op_state_t, TEST_EXECUTION_SPACE>);
    static_assert(Kokkos::Execution::GraphImpl::connect_result_remains_on_graph_for<
                  TEST_EXECUTION_SPACE,
                  sndr_t,
                  sync_wait_rcvr_t
    >);

    const auto recorded_events = Tests::Utils::record_sync_wait<recorder_listener_t>(
        std::move(sndr)); // NOLINT(performance-move-const-arg)

    ASSERT_THAT(
        recorded_events,
        testing::ElementsAre(
            MATCHER_FOR_GRAPH_CREATE(device_handle),
            MATCHER_FOR_GRAPH_ADDNODE(
                recorded_events.at(0), device_handle, MATCHER_FOR_GRAPH_ROOT_NODE_OF(recorded_events.at(0))),
            MATCHER_FOR_GRAPH_CREATE(device_handle),
            MATCHER_FOR_GRAPH_ADDNODE(
                recorded_events.at(2), device_handle, MATCHER_FOR_GRAPH_ROOT_NODE_OF(recorded_events.at(2))),
            MATCHER_FOR_GRAPH_SUBMIT(exec, recorded_events.at(0)),
            MATCHER_FOR_GRAPH_SUBMIT(exec, recorded_events.at(2)),
            MATCHER_FOR_BEGIN_FENCE(exec, dispatch_label(exec, "sync_wait"))));
}

//! @test Check @ref Kokkos::Execution::GraphImpl::connect_result_remains_on_graph_for for non-dependent sender branches on @ref Kokkos::Execution::GraphImpl::Domain in a @c stdexec::when_all.
TEST_F(TEST_CATEGORY(OpStateTest), remains_on_graph_for_non_dependent_sender_in_when_all) {
    const context_t gctx{exec};

    stdexec::sender auto sndr = stdexec::when_all(
        stdexec::schedule(gctx.get_scheduler()) | stdexec::then(noop_t{}),
        stdexec::schedule(gctx.get_scheduler()) | stdexec::then(noop_t{}));

    using sndr_t = decltype(sndr);
    using op_state_t = stdexec::connect_result_t<sndr_t, sync_wait_rcvr_t>;

    static_assert(Kokkos::Execution::GraphImpl::graph_operation_state_for<op_state_t, TEST_EXECUTION_SPACE>);
    static_assert(Kokkos::Execution::GraphImpl::connect_result_remains_on_graph_for<
                  TEST_EXECUTION_SPACE,
                  sndr_t,
                  sync_wait_rcvr_t
    >);

    const auto recorded_events = Tests::Utils::record_sync_wait<recorder_listener_t>(
        std::move(sndr)); // NOLINT(performance-move-const-arg)

    ASSERT_THAT(
        recorded_events,
        testing::ElementsAre(
            MATCHER_FOR_GRAPH_CREATE(Kokkos::Experimental::get_device_handle(TEST_EXECUTION_SPACE{})),
            MATCHER_FOR_GRAPH_ADDNODE(
                recorded_events.at(0), device_handle, MATCHER_FOR_GRAPH_ROOT_NODE_OF(recorded_events.at(0))),
            MATCHER_FOR_GRAPH_ADDNODE(
                recorded_events.at(0), device_handle, MATCHER_FOR_GRAPH_ROOT_NODE_OF(recorded_events.at(0))),
            MATCHER_FOR_GRAPH_ADD_AGGREGATE_NODE(
                recorded_events.at(0),
                MATCHER_FOR_GRAPH_NODE_OF(recorded_events.at(1)),
                MATCHER_FOR_GRAPH_NODE_OF(recorded_events.at(2))),
            MATCHER_FOR_GRAPH_SUBMIT(TEST_EXECUTION_SPACE{}, recorded_events.at(0)),
            MATCHER_FOR_BEGIN_FENCE(TEST_EXECUTION_SPACE{}, dispatch_label(TEST_EXECUTION_SPACE{}, "after dispatch"))));
}

/**
 * @test Check @ref Kokkos::Execution::GraphImpl::connect_result_remains_on_graph_for for non-dependent sender branches terminating on @ref Kokkos::Execution::GraphImpl::Domain in a @c stdexec::when_all.
 *
 * Similar to the previous test but in this case,
 * the branches only terminate on the @ref Kokkos::Execution::GraphImpl::Domain.
 *
 * Therefore, the resulting operation state models @ref Kokkos::Execution::GraphImpl::graph_operation_state_for
 * but does not model @ref Kokkos::Execution::GraphImpl::connect_result_remains_on_graph_for.
 */
TEST_F(TEST_CATEGORY(OpStateTest), remains_on_graph_for_non_dependent_sender_in_when_all_mixed_branches) {
    const view_s_t data(Kokkos::view_alloc("data - shared space"));

    experimental::execution::single_thread_context stc{};
    const context_t gctx{exec};

    stdexec::sender auto sndr = stdexec::when_all(
        stdexec::schedule(gctx.get_scheduler()) | THEN_INCREMENT_ATOMIC(System, data),
        stdexec::schedule(stc.get_scheduler()) | THEN_INCREMENT_ATOMIC(System, data)
            | stdexec::continues_on(gctx.get_scheduler()) | THEN_INCREMENT_ATOMIC(System, data),
        stdexec::schedule(stc.get_scheduler()) | THEN_INCREMENT_ATOMIC(System, data)
            | stdexec::continues_on(gctx.get_scheduler()) | THEN_INCREMENT_ATOMIC(System, data));

    using sndr_t = decltype(sndr);
    using op_state_t = stdexec::connect_result_t<sndr_t, sync_wait_rcvr_t>;

    static_assert(Kokkos::Execution::GraphImpl::graph_operation_state_for<op_state_t, TEST_EXECUTION_SPACE>);
    static_assert(!Kokkos::Execution::GraphImpl::connect_result_remains_on_graph_for<
                  TEST_EXECUTION_SPACE,
                  sndr_t,
                  sync_wait_rcvr_t
    >);

    ASSERT_EQ(data(), 0) << "Eager execution is not allowed.";

    KOKKOS_EXECUTION_THREADS_THROWS_ON_SYNC_WAIT_ASSERT_AND_SKIP(sndr)

    const auto recorded_events = Tests::Utils::record_sync_wait<recorder_listener_t>(
        std::move(sndr)); // NOLINT(performance-move-const-arg)

    ASSERT_THAT(
        recorded_events,
        testing::ElementsAre(
            MATCHER_FOR_GRAPH_CREATE(Kokkos::Experimental::get_device_handle(TEST_EXECUTION_SPACE{})),
            MATCHER_FOR_GRAPH_ADDNODE(
                recorded_events.at(0), device_handle, MATCHER_FOR_GRAPH_ROOT_NODE_OF(recorded_events.at(0))),
            MATCHER_FOR_GRAPH_ADDNODE(
                recorded_events.at(0), device_handle, MATCHER_FOR_GRAPH_ROOT_NODE_OF(recorded_events.at(0))),
            MATCHER_FOR_GRAPH_ADDNODE(
                recorded_events.at(0), device_handle, MATCHER_FOR_GRAPH_ROOT_NODE_OF(recorded_events.at(0))),
            MATCHER_FOR_GRAPH_ADD_AGGREGATE_NODE(
                recorded_events.at(0),
                MATCHER_FOR_GRAPH_NODE_OF(recorded_events.at(1)),
                MATCHER_FOR_GRAPH_NODE_OF(recorded_events.at(2)),
                MATCHER_FOR_GRAPH_NODE_OF(recorded_events.at(3))),
            MATCHER_FOR_GRAPH_SUBMIT(TEST_EXECUTION_SPACE{}, recorded_events.at(0)),
            MATCHER_FOR_BEGIN_FENCE(TEST_EXECUTION_SPACE{}, dispatch_label(TEST_EXECUTION_SPACE{}, "after dispatch"))));

    ASSERT_EQ(data(), 5);
}

} // namespace Tests::GraphImpl
