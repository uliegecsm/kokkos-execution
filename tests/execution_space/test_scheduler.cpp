#include "gtest/gtest.h"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
KOKKOS_EXECUTION_STDEXEC_PRAGMA_DIAGNOSTIC_IGNORED
#include "exec/completion_behavior.hpp"
PRAGMA_DIAGNOSTIC_POP

#include "kokkos-execution/execution_space.hpp"

#include "tests/utils/category.hpp"
#include "tests/utils/check_scheduler.hpp"
#include "tests/utils/env.hpp"
#include "tests/utils/execution_space_context.hpp"

/**
 * @addtogroup unittests
 *
 * Traits of the scheduler of @c Kokkos::Execution::ExecutionSpaceContext
 * ----------------------------------------------------------------------
 *
 * This group of tests check that @ref Kokkos::Execution::ExecutionSpaceImpl::Scheduler is a proper scheduler.
 *
 * The tests can be found in @ref tests/execution_space/test_scheduler.cpp.
 *
 * References:
 *  * https://eel.is/c++draft/exec.sched
 */

namespace Tests::ExecutionSpaceImpl {

using execution_space_context_t = Kokkos::Execution::ExecutionSpaceContext<TEST_EXECUTION_SPACE>;
using execution_space_scheduler_t = Kokkos::Execution::ExecutionSpaceImpl::Scheduler<TEST_EXECUTION_SPACE>;
using execution_space_schedule_sender_t = typename execution_space_scheduler_t::Sender;
using execution_space_schedule_sender_attrs_t = typename execution_space_schedule_sender_t::Attributes;

//! @test @ref Kokkos::Execution::ExecutionSpaceImpl::Scheduler models the @c stdexec::scheduler concept.
static_assert(Tests::Utils::check_scheduler<execution_space_scheduler_t>());

/**
 * @test Check that querying the completion scheduler from a schedule sender of a scheduler returns the scheduler.
 *
 * See https://eel.is/c++draft/exec.sched#5.
 */
TEST(TEST_CATEGORY(Scheduler), round_trip_property) {
    const execution_space_context_t ctx{TEST_EXECUTION_SPACE{}};
    const execution_space_scheduler_t sch = ctx.get_scheduler();
    ASSERT_EQ(stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(stdexec::schedule(sch))), sch);
}

/**
 * @test Check that the @c schedule method of @ref Kokkos::Execution::ExecutionSpaceImpl::Scheduler returns
 *       @ref Kokkos::Execution::ExecutionSpaceImpl::Scheduler::Sender.
 */
consteval bool test_scheduler_schedule() {
    static_assert(std::same_as<
                  decltype(stdexec::schedule(std::declval<const execution_space_scheduler_t&>())),
                  execution_space_schedule_sender_t
    >);

    return true;
}

static_assert(test_scheduler_schedule());

/**
 * @test Check that the @c stdexec::get_env query on @ref Kokkos::Execution::ExecutionSpaceImpl::Scheduler::Sender returns
 *       @ref Kokkos::Execution::ExecutionSpaceImpl::Scheduler::Sender::Attributes.
 */
consteval bool test_schedule_sender_attrs() {
    static_assert(std::same_as<
                  stdexec::env_of_t<execution_space_schedule_sender_t>,
                  const execution_space_schedule_sender_attrs_t&
    >);

    return true;
}

static_assert(test_schedule_sender_attrs());

//! @test Check @ref Kokkos::Execution::ExecutionSpaceImpl::Scheduler queries.
consteval bool test_scheduler_queries() {
    static_assert(std::same_as<
                  stdexec::__query_result_t<
                      execution_space_scheduler_t,
                      stdexec::get_completion_domain_t<stdexec::set_value_t>
                  >,
                  Kokkos::Execution::ExecutionSpaceImpl::Domain
    >);

    static_assert(std::same_as<
                  stdexec::__query_result_t<
                      execution_space_scheduler_t,
                      stdexec::get_completion_scheduler_t<stdexec::set_value_t>
                  >,
                  execution_space_scheduler_t
    >);

    return true;
}

static_assert(test_scheduler_queries());

//! @test Check queries of @ref Kokkos::Execution::ExecutionSpaceImpl::Scheduler::Sender::Attributes.
consteval bool test_schedule_sender_attrs_queries() {
    static_assert(std::same_as<
                  stdexec::__query_result_t<
                      execution_space_schedule_sender_attrs_t,
                      stdexec::get_completion_scheduler_t<stdexec::set_value_t>
                  >,
                  execution_space_scheduler_t
    >);

    static_assert(std::same_as<
                  stdexec::__query_result_t<
                      execution_space_schedule_sender_attrs_t,
                      stdexec::get_completion_domain_t<stdexec::set_value_t>
                  >,
                  Kokkos::Execution::ExecutionSpaceImpl::Domain
    >);

    return true;
}

static_assert(test_schedule_sender_attrs_queries());

//! @test Check completion signatures of @ref Kokkos::Execution::ExecutionSpaceImpl::Scheduler::Sender.
consteval bool test_schedule_sender_completion_signatures() {
    static_assert(stdexec::dependent_sender<execution_space_schedule_sender_t>);

    static_assert(
        stdexec::get_completion_signatures<execution_space_schedule_sender_t, stdexec::env<>>()
        == stdexec::completion_signatures<stdexec::set_value_t()>{});
    static_assert(
        stdexec::get_completion_signatures<execution_space_schedule_sender_t, Tests::Utils::env_with_stop_token_t>()
        == stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_stopped_t()>{});

    return true;
}

static_assert(test_schedule_sender_completion_signatures());

//! @test Check completion behavior advertised by @ref Kokkos::Execution::ExecutionSpaceImpl::Scheduler::Sender.
consteval bool test_schedule_sender_completion_behavior() {
    static_assert(
        exec::get_completion_behavior<
            stdexec::set_value_t,
            decltype(stdexec::schedule(std::declval<const execution_space_scheduler_t&>()))
        >()
        == (exec::completion_behavior::inline_completion | exec::completion_behavior::asynchronous_affine));

    return true;
}

static_assert(test_schedule_sender_completion_behavior());

} // namespace Tests::ExecutionSpaceImpl

namespace Tests::Utils {
STDEXEC_PP_EVAL(
    INSTANTIATE_TYPED_TEST_SUITE_P,
    TEST_CATEGORY(StopRequestedTestExecutionSpaceInstantiation),
    TEST_CATEGORY(StopRequestedTest),
    ::testing::Types<Kokkos::Execution::ExecutionSpaceContext<TEST_EXECUTION_SPACE>>);
} // namespace Tests::Utils
