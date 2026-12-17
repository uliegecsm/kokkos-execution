#include "gtest/gtest.h"

#include "kokkos-execution/graph.hpp"

#include "tests/utils/category.hpp"
#include "tests/utils/check_scheduler.hpp"
#include "tests/utils/env.hpp"
#include "tests/utils/graph_context.hpp"
#include "tests/utils/sink_receiver.hpp"

/**
 * @addtogroup unittests
 *
 * Traits of the scheduler of @c Kokkos::Execution::GraphContext
 * -------------------------------------------------------------
 *
 * This group of tests check that @ref Kokkos::Execution::GraphImpl::Scheduler is a proper scheduler.
 *
 * The tests can be found in @ref tests/graph/test_scheduler.cpp.
 *
 * References:
 *  * https://eel.is/c++draft/exec.sched
 */

namespace Tests::GraphImpl {

using graph_context_t = Kokkos::Execution::GraphContext<TEST_EXECUTION_SPACE>;
using graph_scheduler_t = Kokkos::Execution::GraphImpl::Scheduler<TEST_EXECUTION_SPACE>;
using graph_schedule_sender_t = typename graph_scheduler_t::Sender;
using graph_schedule_sender_attrs_t = typename graph_schedule_sender_t::Attributes;

//! @test @ref Kokkos::Execution::GraphImpl::Scheduler models the @c stdexec::scheduler concept.
static_assert(Tests::Utils::check_scheduler<graph_scheduler_t>());

/**
 * @test Check that querying the completion scheduler from a schedule sender of a scheduler returns the scheduler.
 *
 * See https://eel.is/c++draft/exec.sched#5.
 */
TEST(TEST_CATEGORY(Scheduler), round_trip_property) {
    const graph_context_t ctx{TEST_EXECUTION_SPACE{}};
    const graph_scheduler_t sch = ctx.get_scheduler();
    ASSERT_EQ(stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(stdexec::schedule(sch))), sch);
}

/**
 * @test Check that the @c schedule method of @ref Kokkos::Execution::GraphImpl::Scheduler returns
 *       @ref Kokkos::Execution::GraphImpl::Scheduler::Sender.
 */
consteval bool test_scheduler_schedule() {
    static_assert(
        std::same_as<decltype(stdexec::schedule(std::declval<const graph_scheduler_t&>())), graph_schedule_sender_t>);

    return true;
}

static_assert(test_scheduler_schedule());

/**
 * @test Check that the @c stdexec::get_env query on @ref Kokkos::Execution::GraphImpl::Scheduler::Sender returns
 *       @ref Kokkos::Execution::GraphImpl::Scheduler::Sender::Attributes.
 */
consteval bool test_schedule_sender_attrs() {
    static_assert(std::same_as<stdexec::env_of_t<graph_schedule_sender_t>, const graph_schedule_sender_attrs_t&>);

    return true;
}

static_assert(test_schedule_sender_attrs());

//! @test Check @ref Kokkos::Execution::GraphImpl::Scheduler queries.
consteval bool test_scheduler_queries() {
    static_assert(std::same_as<
                  stdexec::__query_result_t<graph_scheduler_t, stdexec::get_completion_domain_t<stdexec::set_value_t>>,
                  Kokkos::Execution::GraphImpl::Domain
    >);

    static_assert(
        std::same_as<
            stdexec::__query_result_t<graph_scheduler_t, stdexec::get_completion_scheduler_t<stdexec::set_value_t>>,
            graph_scheduler_t
        >);

    return true;
}

static_assert(test_scheduler_queries());

//! @test Check queries of @ref Kokkos::Execution::GraphImpl::Scheduler::Sender::Attributes.
consteval bool test_schedule_sender_attrs_queries() {
    static_assert(std::same_as<
                  stdexec::__query_result_t<
                      graph_schedule_sender_attrs_t,
                      stdexec::get_completion_scheduler_t<stdexec::set_value_t>
                  >,
                  graph_scheduler_t
    >);

    static_assert(std::same_as<
                  stdexec::__query_result_t<
                      graph_schedule_sender_attrs_t,
                      stdexec::get_completion_domain_t<stdexec::set_value_t>
                  >,
                  Kokkos::Execution::GraphImpl::Domain
    >);

    return true;
}

static_assert(test_schedule_sender_attrs_queries());

//! @test Check completion signatures of @ref Kokkos::Execution::GraphImpl::Scheduler::Sender.
consteval bool test_schedule_sender_completion_signatures() {
    static_assert(stdexec::dependent_sender<graph_schedule_sender_t>);

    static_assert(
        stdexec::get_completion_signatures<graph_schedule_sender_t, stdexec::env<>>()
        == stdexec::completion_signatures<stdexec::set_value_t()>{});
    static_assert(
        stdexec::get_completion_signatures<graph_schedule_sender_t, Tests::Utils::env_with_stop_token_t>()
        == stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_stopped_t()>{});

    return true;
}

static_assert(test_schedule_sender_completion_signatures());

/**
 * @test Check that @ref Kokkos::Execution::GraphImpl::Scheduler::OpState is not queryable
 *       for @ref Kokkos::Execution::GraphImpl::get_node_t, even when the receiver provides
 *       provide the query.
 */
consteval bool test_schedule_sender_opstate() {
    using node_t = Kokkos::Execution::GraphImpl::GraphComposition::node_t<TEST_EXECUTION_SPACE>;

    using prop_t = stdexec::prop<Kokkos::Execution::GraphImpl::get_node_t, const node_t&>;
    static_assert(stdexec::__queryable_with<prop_t, Kokkos::Execution::GraphImpl::get_node_t>);
    static_assert(
        std::same_as<stdexec::__query_result_t<prop_t, Kokkos::Execution::GraphImpl::get_node_t>, const node_t&>);

    //! For a receiver that does not provide the query, the operation state is instantiable, but not queryable for a graph node.
    using rcvr_without_prop_t = Tests::Utils::SinkReceiver;
    static_assert(!stdexec::__queryable_with<rcvr_without_prop_t, Kokkos::Execution::GraphImpl::get_node_t>);
    static_assert(!stdexec::__queryable_with<
                  stdexec::connect_result_t<graph_schedule_sender_t&&, rcvr_without_prop_t>,
                  Kokkos::Execution::GraphImpl::get_node_t
    >);

    //! For a receiver that provides the query, the operation state is instantiable, but not queryable for a graph node.
    struct ReceiverWithProp
        : Tests::Utils::SinkReceiver
        , prop_t { };

    using rcvr_with_prop_t = ReceiverWithProp;
    static_assert(stdexec::__queryable_with<rcvr_with_prop_t, Kokkos::Execution::GraphImpl::get_node_t>);
    static_assert(!stdexec::__queryable_with<
                  stdexec::connect_result_t<graph_schedule_sender_t&&, rcvr_with_prop_t>,
                  Kokkos::Execution::GraphImpl::get_node_t
    >);

    return true;
}

static_assert(test_schedule_sender_opstate());

//! @test Check the @c stdexec::get_forward_progress_guarantee query for @ref Kokkos::Execution::GraphImpl::Scheduler.
TEST(TEST_CATEGORY(Scheduler), get_forward_progress_guarantee) {
    const graph_context_t ctx{TEST_EXECUTION_SPACE{}};
    const graph_scheduler_t sch = ctx.get_scheduler();

    ASSERT_EQ(
        stdexec::get_forward_progress_guarantee(sch),
        Kokkos::Execution::Impl::forward_progress_guarantee_of_v<TEST_EXECUTION_SPACE>);

#if defined(KOKKOS_ENABLE_SERIAL)
    if constexpr (std::same_as<TEST_EXECUTION_SPACE, Kokkos::Serial>) {
        ASSERT_EQ(stdexec::get_forward_progress_guarantee(sch), stdexec::forward_progress_guarantee::parallel);
    }
#endif
}

} // namespace Tests::GraphImpl

namespace Tests::Utils {
STDEXEC_PP_EVAL(
    INSTANTIATE_TYPED_TEST_SUITE_P,
    TEST_CATEGORY(StopRequestedTestGraphInstantiation),
    TEST_CATEGORY(StopRequestedTest),
    ::testing::Types<Kokkos::Execution::GraphContext<TEST_EXECUTION_SPACE>>);
} // namespace Tests::Utils
