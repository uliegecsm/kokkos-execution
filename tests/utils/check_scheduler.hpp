#ifndef KOKKOS_EXECUTION_TESTS_UTILS_CHECK_SCHEDULER_HPP
#define KOKKOS_EXECUTION_TESTS_UTILS_CHECK_SCHEDULER_HPP

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-utils/tests/scoped/ExecutionSpace.hpp"

#include "tests/utils/category.hpp"

namespace Tests::Utils {

//! Check that the given type models the @c stdexec::scheduler concept.
template <stdexec::scheduler SchedulerType>
consteval bool check_scheduler() {
    /**
     * According to https://eel.is/c++draft/exec.sched#1, a valid scheduler must have a @c scheduler_concept
     * alias.
     * However, as of https://github.com/NVIDIA/stdexec/blob/0e9983599d0c95fca3fd11baa02564eb53fb14f6/include/stdexec/__detail/__schedulers.hpp#L74,
     * it is not checked by @c stdexec::scheduler.
     *
     * Related to https://github.com/NVIDIA/stdexec/issues/1406.
     */
    static_assert(std::derived_from<typename SchedulerType::scheduler_concept, stdexec::scheduler_tag>);

    //! According to https://eel.is/c++draft/exec.sched#1, a @c schedule invocation must return a sender.
    static_assert(stdexec::sender<decltype(stdexec::schedule(std::declval<const SchedulerType&>()))>);

    return true;
}

template <typename ContextType>
struct TEST_CATEGORY(StopRequestedTest)
    : public virtual testing::Test
    , public Kokkos::utils::tests::scoped::ExecutionSpace<typename ContextType::execution_space> {
    const ContextType ctx{this->exec};
};

TYPED_TEST_SUITE_P(TEST_CATEGORY(StopRequestedTest));

template <typename ViewType>
requires(ViewType::rank() == 0)
struct SetToTrue {
    ViewType data;

    KOKKOS_FUNCTION
    void operator()() const noexcept {
        data() = true;
    }
};

/**
 * @test If a stop source is provided in the environment, and if it requests to stop before calling @c stdexec::sync_wait,
 *       the scheduler will not compute anything.
 */
TYPED_TEST_P(TEST_CATEGORY(StopRequestedTest), request_stop_before_sync_wait) {
    stdexec::inplace_stop_source stop_source;
    stop_source.request_stop();

    const Kokkos::View<bool, Kokkos::SharedSpace> witness("witness");

    witness() = false;

    auto sndr = stdexec::schedule(this->ctx.get_scheduler()) | stdexec::then(SetToTrue{.data = witness})
              | stdexec::write_env(stdexec::prop{stdexec::get_stop_token, stop_source.get_token()});

    const auto result = stdexec::sync_wait(std::move(sndr));

    EXPECT_FALSE(result.has_value());
    EXPECT_FALSE(witness());
}

template <typename Context>
void test_request_stop_on_the_way(const Context& ctx) {
    stdexec::inplace_stop_source stop_source;

    const Kokkos::View<bool[2], Kokkos::SharedSpace> witnesses("witnesses");
    witnesses(0) = witnesses(1) = false;

    auto sndr = stdexec::schedule(ctx.get_scheduler()) | stdexec::then(SetToTrue{.data = Kokkos::subview(witnesses, 0)})
              | stdexec::then([&stop_source]() noexcept { stop_source.request_stop(); })
              | stdexec::then(SetToTrue{.data = Kokkos::subview(witnesses, 1)})
              | stdexec::write_env(stdexec::prop{stdexec::get_stop_token, stop_source.get_token()});

    const auto result = stdexec::sync_wait(std::move(sndr));

    EXPECT_TRUE(result.has_value());
    EXPECT_TRUE(witnesses(0));
    EXPECT_TRUE(witnesses(1));
}

/**
 * @test If a stop source is provided in the environment, and if it requests to stop after calling @c stdexec::sync_wait,
 *       the scheduler will still compute anything past the call to the stop request.
 */
TYPED_TEST_P(TEST_CATEGORY(StopRequestedTest), request_stop_on_the_way) {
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
        test_request_stop_on_the_way<TypeParam>(this->ctx);
    }
}

REGISTER_TYPED_TEST_SUITE_P(TEST_CATEGORY(StopRequestedTest), request_stop_before_sync_wait, request_stop_on_the_way);

} // namespace Tests::Utils

#endif // KOKKOS_EXECUTION_TESTS_UTILS_CHECK_SCHEDULER_HPP
