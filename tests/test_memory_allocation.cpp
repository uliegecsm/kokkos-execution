#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
KOKKOS_EXECUTION_STDEXEC_PRAGMA_DIAGNOSTIC_IGNORED
#include "exec/lifetime.hpp"
PRAGMA_DIAGNOSTIC_POP

#include "kokkos-utils/callbacks/RecorderListener.hpp"
#include "kokkos-utils/tests/scoped/ExecutionSpace.hpp"
#include "kokkos-utils/tests/scoped/callbacks/Manager.hpp"

#include "kokkos-execution/execution_space.hpp"
#include "kokkos-execution/memory_allocation.hpp"

#include "tests/utils/callback_matchers.hpp"
#include "tests/utils/category.hpp"
#include "tests/utils/first_element.hpp"
#include "tests/utils/functors/sum_indices.hpp"
#include "tests/utils/sink_receiver.hpp"
#include "tests/utils/stdexec.hpp"

/**
 * Allocating memory in a scope
 * ----------------------------
 *
 * This group of tests check @ref Kokkos::Execution::memory_allocation and related.
 *
 * The tests can be found in @ref tests/test_memory_allocation.cpp.
 */

namespace Tests {

using namespace Kokkos::utils::callbacks;

class TEST_CATEGORY(MemoryAllocationTest)
    : public virtual testing::Test
    , public Kokkos::utils::tests::scoped::ExecutionSpace<TEST_EXECUTION_SPACE>
    , public Kokkos::utils::tests::scoped::callbacks::Manager {
   public:
    using recorder_listener_t = RecorderListener<
        EventDiscardMatcher<TEST_EXECUTION_SPACE>,
        AllocateDataEvent,
        DeallocateDataEvent,
        BeginFenceEvent,
        BeginParallelForEvent,
        BeginSingleEvent,
        Kokkos::Execution::Impl::RecordEvent,
        Kokkos::Execution::Impl::WaitEvent
    >;
    using variant_t = typename recorder_listener_t::event_variant_t;

    using witness_t = Kokkos::View<int, Kokkos::SharedSpace>;
};

//! @test Check that @c Kokkos::View and its @c mdspan_type alias are @c nothrow destructible.
consteval bool test_nothrow_destructible_view_and_mdspan() {
    using view_t = Kokkos::View<double[42], TEST_EXECUTION_SPACE>;

    static_assert(std::is_nothrow_destructible_v<view_t>);
    static_assert(std::is_nothrow_destructible_v<typename view_t::mdspan_type>);

    return true;
}

static_assert(test_nothrow_destructible_view_and_mdspan());

//! @test Check that @ref Kokkos::Execution::Impl::allowable_memory_allocation_argument works as expected.
consteval bool test_allowable_memory_allocation_argument() {
    static_assert(Kokkos::Execution::Impl::allowable_memory_allocation_argument<std::string>);
    static_assert(Kokkos::Execution::Impl::allowable_memory_allocation_argument<decltype(Kokkos::WithoutInitializing)>);

    static_assert(!Kokkos::Execution::Impl::allowable_memory_allocation_argument<TEST_EXECUTION_SPACE>);

    static_assert(Kokkos::Execution::Impl::allowable_memory_allocation_argument<decltype(Kokkos::view_alloc("label"))>);
    static_assert(Kokkos::Execution::Impl::allowable_memory_allocation_argument<decltype(Kokkos::view_alloc(
                      Kokkos::WithoutInitializing))>);

    static_assert(!Kokkos::Execution::Impl::allowable_memory_allocation_argument<decltype(Kokkos::view_alloc(
                      std::declval<TEST_EXECUTION_SPACE>()))>);

    return true;
}

static_assert(test_allowable_memory_allocation_argument());

/**
 * @test Check the @c noexcept contract of @ref Kokkos::Execution::make_memory_allocation.
 *
 * @todo Update the expectations once https://github.com/kokkos/kokkos/pull/9808 is merged.
 */
consteval bool test_make_memory_allocation_noexcept() {
    static_assert(std::is_nothrow_move_constructible_v<decltype(Kokkos::view_alloc())>);

    static_assert(
        !noexcept(Kokkos::Execution::make_memory_allocation<int, TEST_EXECUTION_SPACE>(Kokkos::view_alloc())));

    static_assert(!noexcept(Kokkos::Execution::make_memory_allocation<int, TEST_EXECUTION_SPACE>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing))));

    static_assert(
        !noexcept(Kokkos::Execution::make_memory_allocation<int, TEST_EXECUTION_SPACE>(Kokkos::view_alloc("label"))));

    return true;
}

static_assert(test_make_memory_allocation_noexcept());

template <typename FromViewType, typename ToViewType>
struct CopyFirstElement {
    FromViewType from;
    ToViewType to;

    KOKKOS_FUNCTION
    void operator()() const noexcept {
        Tests::Utils::first_element(to) = Tests::Utils::first_element(from);
    }
};

/**
 * @test Check that @ref Kokkos::Execution::make_memory_allocation works properly.
 *
 * The compute operation must complete properly, and the data is (de)allocated only when the sender is sync-waited.
 */
TEST_F(TEST_CATEGORY(MemoryAllocationTest), compute_operation) {
    Kokkos::Execution::ExecutionSpaceContext<TEST_EXECUTION_SPACE> esc{exec};

    const witness_t witness(Kokkos::view_alloc(exec, "witness"));

    const auto recorder_listener = std::make_shared<recorder_listener_t>();

    Kokkos::utils::callbacks::Manager::register_listener(recorder_listener);
    {
        bool evaluated = false;

        using buffer_view_t = Kokkos::View<int[1], Kokkos::LayoutLeft, TEST_EXECUTION_SPACE>;
        using buffer_mdspan_um_t =
            Kokkos::Execution::Impl::without_reference_counting_t<typename buffer_view_t::mdspan_type>;

        auto sndr = exec::lifetime(
            //! @bug The @c noexcept shouldn't be strictly necessary.
            [&esc, &witness, &evaluated]<typename T>(T& buffer) noexcept {
                static_assert(std::same_as<T, buffer_mdspan_um_t>);

                evaluated = true;

                return stdexec::schedule(esc.get_scheduler())
                     | Kokkos::Execution::parallel_for(42, Tests::Utils::Functors::SumIndices<T>{buffer})
                     | stdexec::then(CopyFirstElement<T, witness_t>{.from = buffer, .to = witness});
            },
            Kokkos::Execution::make_memory_allocation<int[1], Kokkos::LayoutLeft, TEST_EXECUTION_SPACE>(
                Kokkos::view_alloc("data")));

        using sndr_t = decltype(sndr);

        static_assert(stdexec::dependent_sender<sndr_t>);
        static_assert(stdexec::__sends<stdexec::set_value_t, sndr_t, stdexec::env<>>);
        static_assert(stdexec::__sends<stdexec::set_error_t, sndr_t, stdexec::env<>>);

        using start_scheduler_env_t = stdexec::prop<stdexec::get_start_scheduler_t, stdexec::run_loop::scheduler>;

        static_assert(!Tests::Utils::has_completion_scheduler_for<sndr_t, stdexec::set_value_t, start_scheduler_env_t>);

        /**
         * The only way to complete on @c stdexec::set_value_t is through the value completion of
         * the body's sender, which completes on
         * @ref Kokkos::Execution::ExecutionSpaceContext for @c stdexec::set_value_t.
         */
        static_assert(std::same_as<
                      stdexec::__detail::__completing_domain_t<stdexec::set_value_t, sndr_t, start_scheduler_env_t>,
                      Kokkos::Execution::ExecutionSpaceImpl::Domain
        >);
        /**
         * There are several ways to complete on @c stdexec::set_error_t. For instance:
         *  1. The body's sender may complete on @c stdexec::set_error_t, on @ref Kokkos::Execution::ExecutionSpaceContext.
         *  2. The @ref Kokkos::Execution::memory_allocation::EnterScope call operator may throw while
         *     allocating, and it runs on the start scheduler of @c exec::lifetime.
         *  3. If the body's invocable is not marked @c noexcept, it could also be a source of @c stdexec::set_error_t.
         */
        static_assert(
            std::same_as<
                stdexec::__detail::__completing_domain_t<stdexec::set_error_t, sndr_t, start_scheduler_env_t>,
                stdexec::indeterminate_domain<Kokkos::Execution::ExecutionSpaceImpl::Domain, stdexec::default_domain>
            >);

        EXPECT_THAT(recorder_listener->recorded_events, ::testing::SizeIs(0));
        EXPECT_THAT(evaluated, testing::IsFalse());

        stdexec::sync_wait(std::move(sndr));

        EXPECT_THAT(evaluated, testing::IsTrue());

        constexpr auto pfor_str =
            Kokkos::Impl::TypeInfo<Tests::Utils::Functors::SumIndices<buffer_mdspan_um_t>>::name();

        EXPECT_THAT(
            recorder_listener->recorded_events, ([&]() FIX_NVCC_LAMBDA_RETURN_TYPE(recorder_listener->recorded_events) {
                if constexpr (Kokkos::Execution::Impl::has_non_blocking_dispatch<TEST_EXECUTION_SPACE>) {
                    const auto [record, wait] = matchers_for_paired_record_and_wait(exec);
                    return ContainsInOrder<variant_t>(
                        MATCHER_FOR_ALLOCATE_DATA("data"),
                        MATCHER_FOR_BEGIN_PFOR(exec, pfor_str),
                        MATCHER_FOR_BEGIN_SINGLE(exec, dispatch_label(exec, "then")),
                        record,
                        wait,
                        MATCHER_FOR_DEALLOCATE_DATA("data"));
                } else {
                    return ContainsInOrder<variant_t>(
                        MATCHER_FOR_ALLOCATE_DATA("data"),
                        MATCHER_FOR_BEGIN_PFOR(exec, pfor_str),
                        MATCHER_FOR_BEGIN_SINGLE(exec, dispatch_label(exec, "then")),
                        MATCHER_FOR_BEGIN_FENCE(exec, dispatch_label(exec, "after dispatch")),
                        MATCHER_FOR_DEALLOCATE_DATA("data"));
                }
            }()));

        EXPECT_EQ(witness(), 861);
    }
    Kokkos::utils::callbacks::Manager::unregister_listener(recorder_listener.get());
}

/**
 * @test Check that the allocation and the deallocation are not dispatched to the device, even when the
 *       @c exec::lifetime starts on @ref Kokkos::Execution::ExecutionSpaceContext.
 *
 * The enter scope sender starts on the @ref Kokkos::Execution::ExecutionSpaceContext scheduler and completes inline,
 * so the body starts there too.
 *
 * The exit scope sender starts where the body completes, that is, on the @ref Kokkos::Execution::ExecutionSpaceContext scheduler
 * again.
 */
TEST_F(TEST_CATEGORY(MemoryAllocationTest), starts_on_execution_space_scheduler) {
    const Kokkos::Execution::ExecutionSpaceContext<TEST_EXECUTION_SPACE> esc{exec};

    const witness_t witness(Kokkos::view_alloc(exec, "witness"));

    const auto recorder_listener = std::make_shared<recorder_listener_t>();

    Kokkos::utils::callbacks::Manager::register_listener(recorder_listener);
    {
        using buffer_view_t = Kokkos::View<int[1], Kokkos::LayoutRight, TEST_EXECUTION_SPACE>;
        using buffer_mdspan_um_t =
            Kokkos::Execution::Impl::without_reference_counting_t<typename buffer_view_t::mdspan_type>;

        auto sndr = stdexec::starts_on(
            esc.get_scheduler(),
            exec::lifetime(
                [&witness]<typename T>(T& buffer) {
                    static_assert(std::same_as<T, buffer_mdspan_um_t>);

                    return stdexec::just()
                         | Kokkos::Execution::parallel_for(42, Tests::Utils::Functors::SumIndices<T>{buffer})
                         | stdexec::then(CopyFirstElement<T, witness_t>{.from = buffer, .to = witness});
                },
                Kokkos::Execution::make_memory_allocation<int[1], Kokkos::LayoutRight, TEST_EXECUTION_SPACE>(
                    Kokkos::view_alloc("data"))));

        using sndr_t = decltype(sndr);

        static_assert(stdexec::dependent_sender<sndr_t>);
        static_assert(stdexec::__sends<stdexec::set_value_t, sndr_t, stdexec::env<>>);
        static_assert(stdexec::__sends<stdexec::set_error_t, sndr_t, stdexec::env<>>);

        using start_scheduler_env_t = stdexec::prop<stdexec::get_start_scheduler_t, stdexec::run_loop::scheduler>;

        static_assert(!Tests::Utils::has_completion_scheduler_for<sndr_t, stdexec::set_value_t, start_scheduler_env_t>);

        /**
         * The only way to complete on @c stdexec::set_value_t is through the value completion of
         * the body's sender, which completes on
         * @ref Kokkos::Execution::ExecutionSpaceContext for @c stdexec::set_value_t.
         */
        static_assert(std::same_as<
                      stdexec::__detail::__completing_domain_t<stdexec::set_value_t, sndr_t, start_scheduler_env_t>,
                      Kokkos::Execution::ExecutionSpaceImpl::Domain
        >);
        /**
         * There are several ways to complete on @c stdexec::set_error_t. For instance:
         *  1. The body's sender may complete on @c stdexec::set_error_t, on @ref Kokkos::Execution::ExecutionSpaceContext.
         *  2. The @ref Kokkos::Execution::memory_allocation::EnterScope call operator may throw while
         *     allocating, and it runs on the start scheduler of @c exec::lifetime.
         *  3. If the body's invocable is not marked @c noexcept, it could also be a source of @c stdexec::set_error_t.
         */
        static_assert(std::same_as<
                      stdexec::__detail::__completing_domain_t<stdexec::set_error_t, sndr_t, start_scheduler_env_t>,
                      Kokkos::Execution::ExecutionSpaceImpl::Domain
        >);

        EXPECT_THAT(recorder_listener->recorded_events, ::testing::SizeIs(0));

        stdexec::sync_wait(std::move(sndr));

        constexpr auto pfor_str =
            Kokkos::Impl::TypeInfo<Tests::Utils::Functors::SumIndices<buffer_mdspan_um_t>>::name();

        EXPECT_THAT(
            recorder_listener->recorded_events, ([&]() FIX_NVCC_LAMBDA_RETURN_TYPE(recorder_listener->recorded_events) {
                if constexpr (Kokkos::Execution::Impl::has_non_blocking_dispatch<TEST_EXECUTION_SPACE>) {
                    const auto [record, wait] = matchers_for_paired_record_and_wait(exec);
                    return ContainsInOrder<variant_t>(
                        MATCHER_FOR_ALLOCATE_DATA("data"),
                        MATCHER_FOR_BEGIN_PFOR(exec, pfor_str),
                        MATCHER_FOR_BEGIN_SINGLE(exec, dispatch_label(exec, "then")),
                        record,
                        wait,
                        MATCHER_FOR_DEALLOCATE_DATA("data"));
                } else {
                    return ContainsInOrder<variant_t>(
                        MATCHER_FOR_ALLOCATE_DATA("data"),
                        MATCHER_FOR_BEGIN_PFOR(exec, pfor_str),
                        MATCHER_FOR_BEGIN_SINGLE(exec, dispatch_label(exec, "then")),
                        MATCHER_FOR_BEGIN_FENCE(exec, dispatch_label(exec, "after dispatch")),
                        MATCHER_FOR_DEALLOCATE_DATA("data"));
                }
            }()));

        EXPECT_EQ(witness(), 861);
    }
    Kokkos::utils::callbacks::Manager::unregister_listener(recorder_listener.get());
}

//! @test Compute operation after a @c exec::lifetime with @ref Kokkos::Execution::make_memory_allocation.
TEST_F(TEST_CATEGORY(MemoryAllocationTest), continues_on_after_lifetime) {
    Kokkos::Execution::ExecutionSpaceContext<TEST_EXECUTION_SPACE> esc{exec};

    const witness_t witness_A(Kokkos::view_alloc(exec, "witness A"));
    const witness_t witness_B(Kokkos::view_alloc(exec, "witness B"));

    const auto recorder_listener = std::make_shared<recorder_listener_t>();

    Kokkos::utils::callbacks::Manager::register_listener(recorder_listener);
    {
        using buffer_view_t = Kokkos::View<int, Kokkos::LayoutRight, TEST_EXECUTION_SPACE>;
        using buffer_mdspan_um_t =
            Kokkos::Execution::Impl::without_reference_counting_t<typename buffer_view_t::mdspan_type>;

        auto sndr =
            exec::lifetime(
                //! @bug The @c noexcept shouldn't be strictly necessary.
                [&esc, &witness_A]<typename T>(T& buffer) noexcept {
                    static_assert(std::same_as<T, buffer_mdspan_um_t>);

                    return stdexec::schedule(esc.get_scheduler())
                         | Kokkos::Execution::parallel_for(42, Tests::Utils::Functors::SumIndices<T>{buffer})
                         | stdexec::then(CopyFirstElement<T, witness_t>{.from = buffer, .to = witness_A});
                },
                Kokkos::Execution::make_memory_allocation<int, Kokkos::LayoutRight, TEST_EXECUTION_SPACE>(
                    Kokkos::view_alloc("data")))
            //! @c stdexec::continues_on is necessary because @c exec::lifetime cannot name a completion scheduler.
            | stdexec::continues_on(esc.get_scheduler())
            | stdexec::then(CopyFirstElement<witness_t, witness_t>{.from = witness_A, .to = witness_B});

        EXPECT_THAT(recorder_listener->recorded_events, ::testing::SizeIs(0));

        stdexec::sync_wait(std::move(sndr));

        constexpr auto pfor_str =
            Kokkos::Impl::TypeInfo<Tests::Utils::Functors::SumIndices<buffer_mdspan_um_t>>::name();

        EXPECT_THAT(
            recorder_listener->recorded_events, ([&]() FIX_NVCC_LAMBDA_RETURN_TYPE(recorder_listener->recorded_events) {
                if constexpr (Kokkos::Execution::Impl::has_non_blocking_dispatch<TEST_EXECUTION_SPACE>) {
                    const auto [record, wait] = matchers_for_paired_record_and_wait(exec);
                    return ContainsInOrder<variant_t>(
                        MATCHER_FOR_ALLOCATE_DATA("data"),
                        MATCHER_FOR_BEGIN_PFOR(exec, pfor_str),
                        MATCHER_FOR_BEGIN_SINGLE(exec, dispatch_label(exec, "then")),
                        record,
                        wait,
                        MATCHER_FOR_DEALLOCATE_DATA("data"),
                        MATCHER_FOR_BEGIN_SINGLE(exec, dispatch_label(exec, "then")),
                        MATCHER_FOR_BEGIN_FENCE(exec, dispatch_label(exec, "sync_wait")));
                } else {
                    return ContainsInOrder<variant_t>(
                        MATCHER_FOR_ALLOCATE_DATA("data"),
                        MATCHER_FOR_BEGIN_PFOR(exec, pfor_str),
                        MATCHER_FOR_BEGIN_SINGLE(exec, dispatch_label(exec, "then")),
                        MATCHER_FOR_BEGIN_FENCE(exec, dispatch_label(exec, "after dispatch")),
                        MATCHER_FOR_DEALLOCATE_DATA("data"),
                        MATCHER_FOR_BEGIN_SINGLE(exec, dispatch_label(exec, "then")),
                        MATCHER_FOR_BEGIN_FENCE(exec, dispatch_label(exec, "sync_wait")));
                }
            }()));

        EXPECT_EQ(witness_A(), 861);
        EXPECT_EQ(witness_B(), 861);
    }
    Kokkos::utils::callbacks::Manager::unregister_listener(recorder_listener.get());
}

//! @test Check that @ref Kokkos::Execution::make_memory_allocation works with a runtime size.
TEST_F(TEST_CATEGORY(MemoryAllocationTest), runtime) {
    Kokkos::Execution::ExecutionSpaceContext<TEST_EXECUTION_SPACE> esc{exec};

    const witness_t witness(Kokkos::view_alloc(exec, "witness"));

    using view_t = Kokkos::View<int*, Kokkos::LayoutRight, TEST_EXECUTION_SPACE>;

    auto sndr = exec::lifetime(
        [&](const view_t& data, const view_t& other_data) {
            return stdexec::schedule(esc.get_scheduler())
                 | Kokkos::Execution::parallel_for(42, Tests::Utils::Functors::SumIndices<view_t>{data})
                 | Kokkos::Execution::parallel_for(10, Tests::Utils::Functors::SumIndices<view_t>{other_data})
                 | stdexec::then(CopyFirstElement<view_t, witness_t>{.from = data, .to = witness});
        },
        Kokkos::Execution::make_memory_allocation<int*, Kokkos::LayoutRight, TEST_EXECUTION_SPACE>(
            Kokkos::view_alloc("data"), 1),
        Kokkos::Execution::make_memory_allocation<int*, Kokkos::LayoutRight, TEST_EXECUTION_SPACE>(
            Kokkos::view_alloc("other data"), 1));

    stdexec::sync_wait(std::move(sndr));

    EXPECT_EQ(witness(), 861);
}

} // namespace Tests
