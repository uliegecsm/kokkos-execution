#include "gtest/gtest.h"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
KOKKOS_EXECUTION_STDEXEC_PRAGMA_DIAGNOSTIC_IGNORED
#include "exec/fork_join.hpp"
#include "exec/single_thread_context.hpp"
PRAGMA_DIAGNOSTIC_POP

#include "kokkos-execution/graph.hpp"
#include "kokkos-execution/parallel_for.hpp"
#include "kokkos-execution/parallel_reduce.hpp"

#include "tests/utils/category.hpp"
#include "tests/utils/check_attributes.hpp"

/**
 * @addtogroup unittests
 *
 * Completion attributes of the algorithms with @c Kokkos::Execution::GraphImpl::Domain
 * -------------------------------------------------------------------------------
 *
 * Every algorithm reports, both uncustomized and customized, the domain and the scheduler of its value and error
 * completions. An algorithm added to this backend must be added here.
 *
 * Known gap, not checked: once customized, @c stdexec::continues_on reports the domain and scheduler of its child
 * instead of the ones of its target.
 *
 * The tests can be found in @ref tests/graph/test_attributes.cpp.
 */

namespace Tests::GraphImpl {

using Tests::Utils::check_attributes;
using Tests::Utils::Completes;

using context_t = Kokkos::Execution::GraphContext<TEST_EXECUTION_SPACE>;
using domain_t = Kokkos::Execution::GraphImpl::Domain;

struct Increment {
    Kokkos::View<int, Kokkos::SharedSpace> count;

    KOKKOS_FUNCTION void operator()() const {
        Kokkos::atomic_inc(&count());
    }
};

struct IncrementFor {
    Kokkos::View<int, Kokkos::SharedSpace> count;

    KOKKOS_FUNCTION void operator()(const int) const {
        Kokkos::atomic_inc(&count());
    }
};

struct Sum {
    KOKKOS_FUNCTION void operator()(const int, int& sum) const {
        ++sum;
    }
};

//! Matrix of the algorithms. It is never called: the checks are done at compile time.
[[maybe_unused]]
void test_attributes(const context_t& ctx, exec::single_thread_context& stc) {
    const auto schd = [&ctx] {
        return stdexec::schedule(ctx.get_scheduler());
    };
    const Increment inc{};
    const IncrementFor pfor{};
    int result = 0;

#define CHECK_ATTRIBUTES(_completes_, ...)                                                                             \
    static_assert(check_attributes<std::remove_cvref_t<decltype(__VA_ARGS__)>, domain_t, Completes::_completes_>())

    CHECK_ATTRIBUTES(ValueOnly, schd());
    CHECK_ATTRIBUTES(ValueOnly, schd() | stdexec::continues_on(ctx.get_scheduler()));
    CHECK_ATTRIBUTES(OnOneScheduler, schd() | stdexec::then(inc));
    CHECK_ATTRIBUTES(OnOneScheduler, schd() | stdexec::bulk(stdexec::par, 1, pfor));
    CHECK_ATTRIBUTES(OnOneScheduler, schd() | Kokkos::Execution::parallel_for(1, pfor));
    CHECK_ATTRIBUTES(
        OnOneScheduler,
        schd() | Kokkos::Execution::parallel_reduce(1, Sum{}, Kokkos::Sum<int, Kokkos::HostSpace>(result)));
    CHECK_ATTRIBUTES(OnOneScheduler, schd() | stdexec::continues_on(ctx.get_scheduler()) | stdexec::then(inc));
    CHECK_ATTRIBUTES(
        OnOneScheduler,
        stdexec::schedule(stc.get_scheduler()) | stdexec::continues_on(ctx.get_scheduler()) | stdexec::then(inc));
    CHECK_ATTRIBUTES(OnNoScheduler, stdexec::when_all(schd() | stdexec::then(inc), schd() | stdexec::then(inc)));
    CHECK_ATTRIBUTES(OnOneScheduler, schd() | exec::fork_join(stdexec::then(inc), stdexec::then(inc)));
    CHECK_ATTRIBUTES(
        OnOneScheduler,
        schd() | Kokkos::Execution::parallel_for(1, pfor) | exec::fork_join(stdexec::then(inc), stdexec::then(inc)));
    CHECK_ATTRIBUTES(
        OnOneScheduler,
        schd() | stdexec::then(inc) | Kokkos::Execution::parallel_for(1, pfor)
            | exec::fork_join(stdexec::then(inc), stdexec::then(inc)));

#undef CHECK_ATTRIBUTES
}

class TEST_CATEGORY(AttributesTest)
    : public ::testing::Test {
   protected:
    TEST_EXECUTION_SPACE exec{};
};

/**
 * @test Regression: chains mixing uncustomized @c stdexec and @c Kokkos::Execution algorithms before an
 *       @c exec::fork_join connect and run.
 */
TEST_F(TEST_CATEGORY(AttributesTest), chains_before_fork_join_run) {
    const context_t ctx{exec};
    const Kokkos::View<int, Kokkos::SharedSpace> count("count");
    const Increment inc{count};
    const IncrementFor pfor{count};
    const auto schd = [&ctx] {
        return stdexec::schedule(ctx.get_scheduler());
    };
    const auto fork = [&inc] {
        return exec::fork_join(stdexec::then(inc), stdexec::then(inc));
    };

    stdexec::sync_wait(schd() | Kokkos::Execution::parallel_for(1, pfor) | fork() | stdexec::then(inc));
    stdexec::sync_wait(schd() | stdexec::then(inc) | fork() | stdexec::then(inc));
    stdexec::sync_wait(
        schd() | stdexec::then(inc) | Kokkos::Execution::parallel_for(1, pfor) | fork() | stdexec::then(inc));
    stdexec::sync_wait(
        stdexec::when_all(schd(), schd()) | stdexec::continues_on(ctx.get_scheduler())
        | Kokkos::Execution::parallel_for(1, pfor) | fork());

    ASSERT_EQ(count(), 4 + 4 + 5 + 3);
}

} // namespace Tests::GraphImpl
