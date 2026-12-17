#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
PRAGMA_DIAGNOSTIC_IGNORED("-Wdeprecated-declarations")
PRAGMA_DIAGNOSTIC_IGNORED("-Wshadow")
#include "kokkos-execution/stdexec/P3955/lifetime.hpp"
PRAGMA_DIAGNOSTIC_POP

#include "kokkos-utils/callbacks/RecorderListener.hpp"
#include "kokkos-utils/tests/scoped/ExecutionSpace.hpp"
#include "kokkos-utils/tests/scoped/callbacks/Manager.hpp"

#include "kokkos-execution/execution_space.hpp"
#include "kokkos-execution/memory_allocation.hpp"

#include "tests/utils/callback_matchers.hpp"
#include "tests/utils/category.hpp"
#include "tests/utils/first_element.hpp"
#include "tests/utils/functors/increment.hpp"
#include "tests/utils/functors/set_view_values.hpp"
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

    using witness_t = Kokkos::View<int, Kokkos::SharedSpace>;

    const witness_t witness(Kokkos::view_alloc(exec, "witness"));

    const auto recorder_listener = std::make_shared<recorder_listener_t>();

    Kokkos::utils::callbacks::Manager::register_listener(recorder_listener);
    {
        bool evaluated = false;

        using expt_mdspan_t = Kokkos::mdspan<
            int,
            Kokkos::extents<unsigned long, 1>,
            Kokkos::layout_right_padded<>,
            Kokkos::Impl::SpaceAwareAccessor<typename TEST_EXECUTION_SPACE::memory_space, Kokkos::default_accessor<int>>
        >;

        auto sndr = exec::lifetime(
            [&esc, &witness, &evaluated]<typename T>(T& buffer) {
                static_assert(std::same_as<T, expt_mdspan_t>);

                evaluated = true;

                return stdexec::schedule(esc.get_scheduler())
                     | Kokkos::Execution::parallel_for(42, Tests::Utils::Functors::SumIndices<T>{buffer})
                     | stdexec::then(CopyFirstElement<T, witness_t>{.from = buffer, .to = witness});
            },
            Kokkos::Execution::make_memory_allocation<int[1], Kokkos::LayoutRight, TEST_EXECUTION_SPACE>(
                Kokkos::view_alloc("data")));

        using sndr_t = decltype(sndr);

        static_assert(stdexec::dependent_sender<sndr_t>);
        static_assert(stdexec::__sends<stdexec::set_value_t, sndr_t, stdexec::env<>>);
        static_assert(stdexec::__sends<stdexec::set_error_t, sndr_t, stdexec::env<>>);

        using start_scheduler_env_t = stdexec::prop<stdexec::get_start_scheduler_t, stdexec::run_loop::scheduler>;

        static_assert(!Tests::Utils::has_completion_scheduler_for<sndr_t, stdexec::set_value_t, start_scheduler_env_t>);

        static_assert(
            std::same_as<
                stdexec::__detail::__completing_domain_t<stdexec::set_value_t, sndr_t, start_scheduler_env_t>,
                stdexec::indeterminate_domain<Kokkos::Execution::ExecutionSpaceImpl::Domain, stdexec::default_domain>
            >);
        static_assert(
            std::same_as<
                stdexec::__detail::__completing_domain_t<stdexec::set_error_t, sndr_t, start_scheduler_env_t>,
                stdexec::indeterminate_domain<Kokkos::Execution::ExecutionSpaceImpl::Domain, stdexec::default_domain>
            >);

        EXPECT_THAT(recorder_listener->recorded_events, ::testing::SizeIs(0));
        EXPECT_THAT(evaluated, testing::IsFalse());

        stdexec::sync_wait(std::move(sndr));

        EXPECT_THAT(evaluated, testing::IsTrue());

        constexpr auto pfor_str = Kokkos::Impl::TypeInfo<Tests::Utils::Functors::SumIndices<expt_mdspan_t>>::name();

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

TEST_F(TEST_CATEGORY(MemoryAllocationTest), buffer) {
    // Kokkos::Execution::ExecutionSpaceContext<TEST_EXECUTION_SPACE> esc{exec};

    auto buffer = Kokkos::Execution::buffer<int[42], Kokkos::HostSpace>(Kokkos::view_alloc("my label"));

    static_assert(std::same_as<
                  decltype(buffer),
                  Kokkos::Execution::Impl::Buffer<
                      Kokkos::View<int[42], Kokkos::HostSpace>,
                      Kokkos::Impl::ViewCtorProp<std::string>
                  >
    >);

    buffer.reserve();

    buffer.commit();

    // do something with buffer
    ASSERT_NE(buffer.get().data_handle(), nullptr);

    Kokkos::parallel_for(42, KOKKOS_LAMBDA(const int index) { buffer.get().operator[](index) = index; });
    Kokkos::fence();

    buffer.decommit();
    buffer.release();
}

template <typename BufferAType, typename BufferBType, typename WitnessType>
struct PlayWithBuffers {
    BufferAType buffer_a;
    BufferBType buffer_b;
    WitnessType witness;

    KOKKOS_FUNCTION
    void operator()() const noexcept {
        buffer_b[0] = 2 * buffer_a[0];
        buffer_b[1] = buffer_b[0];
        witness() += buffer_a[0] + buffer_b[0] + buffer_b[1];
    }
};

TEST_F(TEST_CATEGORY(MemoryAllocationTest), with_buffers) {
    Kokkos::Execution::ExecutionSpaceContext<TEST_EXECUTION_SPACE> esc{exec};

    using witness_t = Kokkos::View<int, Kokkos::SharedSpace>;

    const witness_t witness(Kokkos::view_alloc(exec, "witness"));

    const auto recorder_listener = std::make_shared<recorder_listener_t>();

    Kokkos::utils::callbacks::Manager::register_listener(recorder_listener);
    {
        bool evaluated = false;

        using expt_buffer_a_t = Kokkos::mdspan<
            int,
            Kokkos::extents<long unsigned int, 1>,
            Kokkos::layout_right_padded<>,
            Kokkos::Impl::SpaceAwareAccessor<Kokkos::HostSpace, Kokkos::default_accessor<int>>
        >;

        auto sndr =
            stdexec::schedule(esc.get_scheduler()) | THEN_INCREMENT(witness)
            | Kokkos::Execution::with_buffers(
                [&evaluated, &witness]<typename BufferAType, typename BufferBType>(
                    BufferAType& buffer_a, BufferBType& buffer_b) -> stdexec::__sender_adaptor_closure auto {
                    evaluated = true;

                    static_assert(std::same_as<BufferAType, expt_buffer_a_t>);
                    static_assert(std::same_as<
                                  BufferBType,
                                  Kokkos::mdspan<
                                      int,
                                      Kokkos::dims<1, unsigned long>,
                                      Kokkos::layout_right_padded<>,
                                      Kokkos::Impl::SpaceAwareAccessor<Kokkos::HostSpace, Kokkos::default_accessor<int>>
                                  >
                    >);

                    return Kokkos::Execution::parallel_for(
                               1, Tests::Utils::Functors::SetViewValues<BufferAType, 21>{.data = buffer_a})
                         | stdexec::then(
                               PlayWithBuffers<BufferAType, BufferBType, witness_t>{
                                   .buffer_a = buffer_a, .buffer_b = buffer_b, .witness = witness});
                },
                Kokkos::Execution::buffer<int[1], Kokkos::LayoutRight, TEST_EXECUTION_SPACE>(
                    Kokkos::view_alloc("label")),
                Kokkos::Execution::buffer<int*, Kokkos::LayoutRight, TEST_EXECUTION_SPACE>(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing), 2))
            | THEN_INCREMENT(witness);

        using sndr_t = decltype(sndr);

        static_assert(stdexec::dependent_sender<sndr_t>);

        EXPECT_THAT(recorder_listener->recorded_events, ::testing::SizeIs(0));
        EXPECT_THAT(evaluated, testing::IsFalse());

        stdexec::sync_wait(std::move(sndr));

        EXPECT_THAT(evaluated, testing::IsTrue());

        //! @todo The middle fence is avoidable, probably by customizing @c exec::within.
        EXPECT_THAT(
            recorder_listener->recorded_events,
            testing::ElementsAre(
                MATCHER_FOR_BEGIN_SINGLE(exec, dispatch_label(exec, "then")),
                MATCHER_FOR_BEGIN_PFOR(
                    exec, (Kokkos::Impl::TypeInfo<Tests::Utils::Functors::SetViewValues<expt_buffer_a_t, 21>>::name())),
                MATCHER_FOR_BEGIN_SINGLE(exec, dispatch_label(exec, "then")),
                MATCHER_FOR_BEGIN_FENCE(exec, dispatch_label(exec, "after dispatch")),
                MATCHER_FOR_BEGIN_SINGLE(exec, dispatch_label(exec, "then")),
                MATCHER_FOR_BEGIN_FENCE(exec, dispatch_label(exec, "sync_wait"))));

        EXPECT_EQ(witness(), 42 + 42 + 21 + 1 + 1);
    }
    Kokkos::utils::callbacks::Manager::unregister_listener(recorder_listener.get());
}

} // namespace Tests
