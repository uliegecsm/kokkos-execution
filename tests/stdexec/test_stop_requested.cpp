#include "gtest/gtest.h"

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
KOKKOS_EXECUTION_STDEXEC_PRAGMA_DIAGNOSTIC_IGNORED
#include "exec/single_thread_context.hpp"
#include "exec/static_thread_pool.hpp"
PRAGMA_DIAGNOSTIC_POP

namespace Tests {

template <typename>
struct StopRequestedTest : public testing::Test { };

TYPED_TEST_SUITE_P(StopRequestedTest);

/**
 * @test If a stop source is provided in the environment, and if it requests to stop before calling @c stdexec::sync_wait,
 *       the scheduler will not compute anything.
 */
TYPED_TEST_P(StopRequestedTest, request_stop_before_sync_wait) {
    TypeParam scheduler_provider;

    stdexec::inplace_stop_source stop_source;
    stop_source.request_stop();

    bool witness = false;

    auto sndr = stdexec::schedule(scheduler_provider.get_scheduler())
              | stdexec::then([&witness]() noexcept { witness = true; })
              | stdexec::write_env(stdexec::prop{stdexec::get_stop_token, stop_source.get_token()});

    const auto result = stdexec::sync_wait(std::move(sndr));

    EXPECT_FALSE(result.has_value());
    EXPECT_FALSE(witness);
}

template <typename SchedulerProvider>
void test_request_stop_on_the_way() {
    SchedulerProvider scheduler_provider;

    stdexec::inplace_stop_source stop_source;

    bool witness_a = false, witness_b = false;

    auto sndr = stdexec::schedule(scheduler_provider.get_scheduler())
              | stdexec::then([&witness_a]() noexcept { witness_a = true; })
              | stdexec::then([&stop_source]() noexcept { stop_source.request_stop(); })
              | stdexec::then([&witness_b]() noexcept { witness_b = true; })
              | stdexec::write_env(stdexec::prop{stdexec::get_stop_token, stop_source.get_token()});

    const auto result = stdexec::sync_wait(std::move(sndr));

    EXPECT_TRUE(result.has_value());
    EXPECT_TRUE(witness_a);
    EXPECT_TRUE(witness_b);
}

/**
 * @test If a stop source is provided in the environment, and if it requests to stop after calling @c stdexec::sync_wait,
 *       the scheduler will still compute anything past the call to the stop request.
 */
TYPED_TEST_P(StopRequestedTest, request_stop_on_the_way) {
#if defined(KOKKOS_ENABLE_CUDA)
    constexpr bool skip = std::same_as<TEST_EXECUTION_SPACE, Kokkos::Cuda>;
#elif defined(KOKKOS_ENABLE_HIP)
    constexpr bool skip = std::same_as<TEST_EXECUTION_SPACE, Kokkos::HIP>;
#elif defined(KOKKOS_ENABLE_SYCL)
    constexpr bool skip = std::same_as<TEST_EXECUTION_SPACE, Kokkos::SYCL>;
#else
    constexpr bool skip = false;
#endif

    if constexpr (skip) {
        GTEST_SKIP() << "request_stop() cannot be called from the device.";
    } else {
        test_request_stop_on_the_way<TypeParam>();
    }
}

/**
 * @test If a stop source is provided in the environment, and if it requests to stop before calling @c stdexec::sync_wait,
 *       the scheduler will not compute anything when used with @c stdexec::continues_on.
 */
TYPED_TEST_P(StopRequestedTest, request_stop_continues_on) {
    TypeParam scheduler_provider;

    stdexec::inplace_stop_source stop_source;
    stop_source.request_stop();

    bool witness = false;

    auto sndr = stdexec::just() | stdexec::continues_on(scheduler_provider.get_scheduler())
              | stdexec::then([&witness]() noexcept { witness = true; })
              | stdexec::write_env(stdexec::prop{stdexec::get_stop_token, stop_source.get_token()});

    const auto result = stdexec::sync_wait(std::move(sndr));

    EXPECT_FALSE(result.has_value());
    EXPECT_FALSE(witness);
}

REGISTER_TYPED_TEST_SUITE_P(
    StopRequestedTest,
    request_stop_before_sync_wait,
    request_stop_on_the_way,
    request_stop_continues_on);

using stop_requested_types_t =
    testing::Types<experimental::execution::single_thread_context, experimental::execution::static_thread_pool>;

INSTANTIATE_TYPED_TEST_SUITE_P(StopRequestedTestInstantiation, StopRequestedTest, stop_requested_types_t);

} // namespace Tests
