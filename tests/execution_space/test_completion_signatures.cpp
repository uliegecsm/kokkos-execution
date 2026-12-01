#include "gtest/gtest.h"

#include "kokkos-execution/execution_space.hpp"

#include "tests/utils/functors/no_op.hpp"

/**
 * @addtogroup unittests
 *
 * Completion signatures with @c Kokkos::Execution::ExecutionSpaceImpl::Domain
 * ---------------------------------------------------------------------------
 *
 * This group of tests check the completion signatures of senders that will be scheduled
 * on @ref Kokkos::Execution::ExecutionSpaceImpl::Domain.
 *
 * The tests can be found in @ref tests/execution_space/test_completion_signatures.cpp.
 */

namespace Tests::ExecutionSpaceImpl {

//! @test Querying completion signatures without an environment disagrees with the completion signatures returned with an environment provided.
consteval bool test_completion_signatures() {
    using context_t = Kokkos::Execution::ExecutionSpaceContext<TEST_EXECUTION_SPACE>;

    using functor_t = Tests::Utils::Functors::NoOp<false, false, false>;

    using sndr_t = decltype(stdexec::schedule(std::declval<context_t>().get_scheduler()) | stdexec::then(functor_t{}));

    static_assert(
        stdexec::get_completion_signatures<sndr_t>() == stdexec::completion_signatures<stdexec::set_value_t()>{});

    static_assert(
        stdexec::get_completion_signatures<sndr_t, stdexec::env<>>()
        == stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(std::exception_ptr)>{});

    return true;
}

static_assert(test_completion_signatures());

//! Because we need at least one discoverable runtime test per unit.
TEST(is, useless) {
}

} // namespace Tests::ExecutionSpaceImpl
