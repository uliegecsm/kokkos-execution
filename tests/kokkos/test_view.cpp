#include "gtest/gtest.h"

#include "Kokkos_Macros.hpp"
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#    include "Kokkos_Core.hpp"
#endif

#include "kokkos-utils/callbacks/RecorderListener.hpp"
#include "kokkos-utils/tests/scoped/ExecutionSpace.hpp"
#include "kokkos-utils/tests/scoped/callbacks/Manager.hpp"

#if defined(KOKKOS_ENABLE_IMPL_ASYNC)
#    include "kokkos-execution/impl/event.hpp"
#endif

#include "tests/utils/callback_matchers.hpp"
#include "tests/utils/category.hpp"

/**
 * @addtogroup unittests
 *
 * Check the behavior of @c Kokkos::View
 * -------------------------------------
 *
 * This group of tests check the behavior of @c Kokkos::View.
 *
 * The tests can be found in @ref tests/kokkos/test_view.cpp.
 */

namespace Tests {

using namespace Kokkos::utils::callbacks;

class TEST_CATEGORY(ViewTest)
    : public virtual testing::Test
    , public Kokkos::utils::tests::scoped::ExecutionSpace<TEST_EXECUTION_SPACE>
    , public Kokkos::utils::tests::scoped::callbacks::Manager {
   public:
    using recorder_listener_t =
        RecorderListener<AllocateDataEvent, DeallocateDataEvent, BeginFenceEvent, BeginParallelForEvent>;
    using variant_t = typename recorder_listener_t::event_variant_t;

    static constexpr unsigned short int num_instances = 0
#if defined(KOKKOS_ENABLE_SERIAL)
                                                      + 1
#endif
#if defined(KOKKOS_ENABLE_OPENMP)
                                                      + 1
#endif
#if defined(KOKKOS_ENABLE_HPX)
                                                      + 1
#endif
#if defined(KOKKOS_ENABLE_THREADS)
                                                      + 1
#endif
#if defined(KOKKOS_ENABLE_CUDA)
                                                      + 1
#endif
#if defined(KOKKOS_ENABLE_SYCL)
                                                      + 1
#endif
#if defined(KOKKOS_ENABLE_HIP)
                                                      + 1
#endif
        ;
    static_assert(num_instances > 0);
};

//! @test Check whether or not @c KOKKOS_ENABLE_IMPL_ASYNC is defined.
TEST_F(TEST_CATEGORY(ViewTest), configuration) {
#if defined(KOKKOS_ENABLE_IMPL_ASYNC)
    Kokkos::printf("KOKKOS_ENABLE_IMPL_ASYNC is defined.\n");

    static_assert(
        TEST_EXECUTION_SPACE::supports_async_dispatch()
        == Kokkos::Execution::Impl::has_non_blocking_dispatch<TEST_EXECUTION_SPACE>);
#else
    Kokkos::printf("KOKKOS_ENABLE_IMPL_ASYNC is NOT defined.\n");
#endif
}

//! @test Allocate and deallocate a @c Kokkos::View of a trivially constructible and destructible type.
TEST_F(TEST_CATEGORY(ViewTest), allocate_and_deallocate_trivial) {
    using view_t = Kokkos::View<int, TEST_EXECUTION_SPACE>;

    const auto recorded_events = recorder_listener_t::record([&]() {
        [[maybe_unused]]
        const view_t data(Kokkos::view_alloc(Kokkos::WithoutInitializing, exec, "my trivial data"));
    });

#if defined(KOKKOS_ENABLE_IMPL_ASYNC)
    ASSERT_THAT(
        recorded_events,
        testing::ElementsAre(
            MATCHER_FOR_ALLOCATE_DATA("my trivial data"), MATCHER_FOR_DEALLOCATE_DATA("my trivial data")));
#else
    ASSERT_THAT(recorded_events, testing::SizeIs(2 + num_instances));
    ASSERT_THAT(
        recorded_events,
        ContainsInOrder<variant_t>(
            MATCHER_FOR_ALLOCATE_DATA("my trivial data"), MATCHER_FOR_DEALLOCATE_DATA("my trivial data")));
#endif
}

//! @test Allocate and deallocate a @c Kokkos::View of a non-trivially constructible nor destructible type.
TEST_F(TEST_CATEGORY(ViewTest), allocate_and_deallocate_non_trivial) {
    struct NonTrivial {
        KOKKOS_FUNCTION
        NonTrivial() noexcept
            : m_value(42) {
        }

        KOKKOS_FUNCTION
        ~NonTrivial() noexcept {
        }

        int m_value;
    };

    static_assert(!std::is_trivially_default_constructible_v<NonTrivial>);
    static_assert(!std::is_trivially_destructible_v<NonTrivial>);

    using view_t = Kokkos::View<NonTrivial[4], TEST_EXECUTION_SPACE>;

    const auto recorded_events = recorder_listener_t::record([&]() {
        [[maybe_unused]]
        const view_t data(Kokkos::view_alloc(exec, "my non-trivial data"));
    });

#if defined(KOKKOS_ENABLE_IMPL_ASYNC)
    if constexpr (
        TEST_EXECSPACE::supports_async_dispatch() && TEST_EXECSPACE::memory_space::supports_async_deallocate()) {
        ASSERT_THAT(
            recorded_events,
            testing::ElementsAre(
                MATCHER_FOR_ALLOCATE_DATA("my non-trivial data"),
                MATCHER_FOR_BEGIN_PFOR(exec, "Kokkos::View::initialization [my non-trivial data]"),
                MATCHER_FOR_BEGIN_PFOR(exec, "Kokkos::View::destruction [my non-trivial data]"),
                MATCHER_FOR_DEALLOCATE_DATA("my non-trivial data")));
    } else {
        ASSERT_THAT(
            recorded_events,
            testing::ElementsAre(
                MATCHER_FOR_ALLOCATE_DATA("my non-trivial data"),
                MATCHER_FOR_BEGIN_PFOR(exec, "Kokkos::View::initialization [my non-trivial data]"),
                MATCHER_FOR_BEGIN_PFOR(exec, "Kokkos::View::destruction [my non-trivial data]"),
                MATCHER_FOR_BEGIN_FENCE(
                    exec, "Kokkos::View::destruction before deallocation (does not support async deallocation)"),
                MATCHER_FOR_DEALLOCATE_DATA("my non-trivial data")));
    }
#else
    ASSERT_THAT(recorded_events, testing::SizeIs(testing::Gt(4 + num_instances)));
    ASSERT_THAT(
        recorded_events,
        ContainsInOrder<variant_t>(
            MATCHER_FOR_ALLOCATE_DATA("my non-trivial data"),
            MATCHER_FOR_BEGIN_PFOR(exec, "Kokkos::View::initialization [my non-trivial data]"),
            MATCHER_FOR_BEGIN_PFOR(exec, "Kokkos::View::destruction [my non-trivial data]"),
            MATCHER_FOR_DEALLOCATE_DATA("my non-trivial data")));
#endif
}

} // namespace Tests
