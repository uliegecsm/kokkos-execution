#include <format>

#include "kokkos-utils/callbacks/RecorderListener.hpp"
#include "kokkos-utils/tests/scoped/callbacks/Manager.hpp"

#include "kokkos-execution/execution_space.hpp"
#include "kokkos-execution/impl/type_info.hpp"

#include "tests/utils/callback_matchers.hpp"
#include "tests/utils/execution_space_context.hpp"
#include "tests/utils/functors/labeled.hpp"
#include "tests/utils/functors/sum_indices.hpp"
#include "tests/utils/schedulers/basic_inline_scheduler.hpp"
#include "tests/utils/sink_receiver.hpp"
#include "tests/utils/stdexec.hpp"
#include "tests/utils/sync_wait.hpp"

/**
 * @addtogroup unittests
 *
 * Operation state @c Kokkos::Execution::ExecutionSpaceImpl::OpState
 * -----------------------------------------------------------------
 *
 * This group of tests check @ref Kokkos::Execution::ExecutionSpaceImpl::OpState
 * and its related types.
 *
 * The tests can be found in @ref tests/execution_space/test_operation_state.cpp.
 */

namespace Tests::ExecutionSpaceImpl {

using namespace Kokkos::utils::callbacks;

class OpStateTest : public Tests::Utils::ExecutionSpaceContextTest<TEST_EXECUTION_SPACE> { };

//! @test Check traits of @c Kokkos::Execution::ExecutionSpaceImpl::OpState.
consteval bool test_op_state_traits() {
    //! Schedule sender.
    using schd_sndr_t = typename OpStateTest::schedule_sender_t;

    //! Parallel for closure.
    using functor_t = Tests::Utils::Functors::SumIndices<typename OpStateTest::view_s_t>;
    using policy_t = Kokkos::RangePolicy<TEST_EXECUTION_SPACE>;
    using clsr_t = Kokkos::Execution::ExecutionSpaceImpl::ParallelForClosure<
        Kokkos::Execution::parallel_for_t,
        TEST_EXECUTION_SPACE,
        Kokkos::Execution::Impl::ParallelForData<functor_t, policy_t, Kokkos::Execution::Impl::Label<std::string_view>>
    >;

    //! Receiver.
    using rcvr_t = Tests::Utils::SinkReceiver;

    //! Operation state.
    using op_state_t = Kokkos::Execution::ExecutionSpaceImpl::OpState<schd_sndr_t, rcvr_t, clsr_t>;

    //! Models the @ref Tests::Utils::operation_state concept.
    static_assert(Tests::Utils::operation_state<op_state_t>);

    //! By inheriting from @ref Kokkos::Execution::Impl::Immovable, it is neither moveable nor copyable.
    static_assert(std::derived_from<op_state_t, Kokkos::Execution::Impl::Immovable>);
    static_assert(!std::move_constructible<op_state_t>);
    static_assert(!std::is_move_assignable_v<op_state_t>);

    static_assert(!std::copy_constructible<op_state_t>);
    static_assert(!std::is_copy_assignable_v<op_state_t>);

    return true;
}

static_assert(test_op_state_traits());

/**
 * @test Check construction of operation state from a parallel for sender
 *       when passing the sender as a @c const reference.
 */
constexpr bool test_op_state_passed_by_const_ref() {
    using sndr_t = decltype(Kokkos::Execution::parallel_for(
        typename OpStateTest::schedule_sender_t(),
        Kokkos::Execution::label("hello from pfor"),
        Kokkos::RangePolicy<TEST_EXECUTION_SPACE>(0, 10),
        Tests::Utils::Functors::Labeled<'a'>{}));

    static_assert(!std::is_const_v<sndr_t>);

    //! Connect the sender as a @c const reference.
    using op_state_from_sndr_const_ref_t = stdexec::connect_result_t<const sndr_t&, Tests::Utils::SinkReceiver>;

    static_assert(std::same_as<
                  op_state_from_sndr_const_ref_t,
                  Kokkos::Execution::ExecutionSpaceImpl::OpState<
                      const typename OpStateTest::schedule_sender_t&,
                      Tests::Utils::SinkReceiver,
                      Kokkos::Execution::ExecutionSpaceImpl::ParallelForClosure<
                          Kokkos::Execution::parallel_for_t,
                          TEST_EXECUTION_SPACE,
                          Kokkos::Execution::Impl::ParallelForData<
                              Tests::Utils::Functors::Labeled<'a'>,
                              Kokkos::RangePolicy<TEST_EXECUTION_SPACE>,
                              Kokkos::Execution::Impl::Label<std::string_view>
                          >
                      >
                  >
    >);

    return true;
}

static_assert(test_op_state_passed_by_const_ref());

//! @test Check construction, query for execution space instance, and start.
TEST_F(OpStateTest, construct_query_and_start) {
    constexpr size_t size = 10;

    const view_s_t witness(Kokkos::view_alloc(exec, "witness - shared space"));

    const context_t esc{exec};

    using functor_t = Tests::Utils::Functors::SumIndices<view_s_t>;

    using pfor_data_t = Kokkos::Execution::Impl::ParallelForData<
        functor_t,
        Kokkos::RangePolicy<TEST_EXECUTION_SPACE>,
        Kokkos::Execution::Impl::Label<std::string>
    >;

    using pfor_clsr_t = Kokkos::Execution::ExecutionSpaceImpl::ParallelForClosure<
        Kokkos::Execution::parallel_for_t,
        TEST_EXECUTION_SPACE,
        pfor_data_t
    >;

    pfor_data_t pfor_data{{"hello from pfor"}, functor_t{.data = witness}, Kokkos::RangePolicy(exec, 2, size)};
    pfor_clsr_t clsr{.state = &esc.m_state, .data = std::move(pfor_data)};

    //! @todo Fix this for @c nvcc.
#if defined(KOKKOS_COMPILER_NVCC)
    Kokkos::Execution::ExecutionSpaceImpl::OpState<
        typename OpStateTest::schedule_sender_t,
        Tests::Utils::SinkReceiver,
        pfor_clsr_t
    >
        op_state
#else
    Kokkos::Execution::ExecutionSpaceImpl::OpState op_state
#endif
        {stdexec::schedule(esc.get_scheduler()), Tests::Utils::SinkReceiver{}, std::move(clsr)};

    ASSERT_EQ(Kokkos::Execution::Impl::get_exec(op_state).get(), exec);

    op_state.start();
    exec.fence();

    ASSERT_EQ(witness(), size / 2 * (size - 1) - 1);
}

//! @test Check construction of flattened operation state from two parallel for senders.
consteval bool test_op_state_flattened_from_two() {
    using sndr_t = decltype(Kokkos::Execution::parallel_for(
        Kokkos::Execution::parallel_for(
            typename OpStateTest::schedule_sender_t(),
            "hello from pfor",
            Kokkos::RangePolicy<TEST_EXECUTION_SPACE>(0, 10),
            Tests::Utils::Functors::Labeled<'a'>{}),
        "hello again from pfor",
        Kokkos::RangePolicy<TEST_EXECUTION_SPACE>(0, 10),
        Tests::Utils::Functors::Labeled<'b'>{}));

    using op_state_t = stdexec::connect_result_t<sndr_t&&, Tests::Utils::SinkReceiver>;

    using clsr_0_t = Kokkos::Execution::ExecutionSpaceImpl::ParallelForClosure<
        Kokkos::Execution::parallel_for_t,
        TEST_EXECUTION_SPACE,
        Kokkos::Execution::Impl::ParallelForData<
            Tests::Utils::Functors::Labeled<'a'>,
            Kokkos::RangePolicy<TEST_EXECUTION_SPACE>,
            Kokkos::Execution::Impl::Label<std::string>
        >
    >;
    using clsr_1_t = Kokkos::Execution::ExecutionSpaceImpl::ParallelForClosure<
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
                  Kokkos::Execution::ExecutionSpaceImpl::OpState<
                      typename OpStateTest::schedule_sender_t,
                      Tests::Utils::SinkReceiver,
                      clsr_0_t,
                      clsr_1_t
                  >
    >);

    static_assert(std::is_nothrow_constructible_v<
                  op_state_t,
                  typename OpStateTest::schedule_sender_t,
                  Tests::Utils::SinkReceiver&&,
                  clsr_0_t&&,
                  clsr_1_t&&
    >);

    //! The operation state takes its closures by rvalue reference: they cannot be passed as lvalues.
    static_assert(!std::is_constructible_v<
                  op_state_t,
                  typename OpStateTest::schedule_sender_t,
                  Tests::Utils::SinkReceiver&&,
                  clsr_0_t&,
                  clsr_1_t&
    >);

    static_assert(stdexec::__tuple_size_v<typename op_state_t::closures_t> == 2);

    return true;
}

static_assert(test_op_state_flattened_from_two());

//! @test Check construction of flattened operation state from three parallel for senders.
consteval bool test_op_state_flattened_from_three() {
    using sndr_t = decltype(Kokkos::Execution::parallel_for(
        Kokkos::Execution::parallel_for(
            Kokkos::Execution::parallel_for(
                typename OpStateTest::schedule_sender_t(),
                "hello from pfor",
                Kokkos::RangePolicy<TEST_EXECUTION_SPACE>(0, 10),
                Tests::Utils::Functors::Labeled<'a'>{}),
            "hello again from pfor",
            Kokkos::RangePolicy<TEST_EXECUTION_SPACE>(0, 10),
            Tests::Utils::Functors::Labeled<'b'>{}),
        "hello one more time from pfor",
        Kokkos::RangePolicy<TEST_EXECUTION_SPACE>(0, 10),
        Tests::Utils::Functors::Labeled<'c'>{}));

    using op_state_t = stdexec::connect_result_t<sndr_t&&, Tests::Utils::SinkReceiver>;

    using clsr_0_t = Kokkos::Execution::ExecutionSpaceImpl::ParallelForClosure<
        Kokkos::Execution::parallel_for_t,
        TEST_EXECUTION_SPACE,
        Kokkos::Execution::Impl::ParallelForData<
            Tests::Utils::Functors::Labeled<'a'>,
            Kokkos::RangePolicy<TEST_EXECUTION_SPACE>,
            Kokkos::Execution::Impl::Label<std::string>
        >
    >;
    using clsr_1_t = Kokkos::Execution::ExecutionSpaceImpl::ParallelForClosure<
        Kokkos::Execution::parallel_for_t,
        TEST_EXECUTION_SPACE,
        Kokkos::Execution::Impl::ParallelForData<
            Tests::Utils::Functors::Labeled<'b'>,
            Kokkos::RangePolicy<TEST_EXECUTION_SPACE>,
            Kokkos::Execution::Impl::Label<std::string>
        >
    >;
    using clsr_2_t = Kokkos::Execution::ExecutionSpaceImpl::ParallelForClosure<
        Kokkos::Execution::parallel_for_t,
        TEST_EXECUTION_SPACE,
        Kokkos::Execution::Impl::ParallelForData<
            Tests::Utils::Functors::Labeled<'c'>,
            Kokkos::RangePolicy<TEST_EXECUTION_SPACE>,
            Kokkos::Execution::Impl::Label<std::string>
        >
    >;

    static_assert(std::same_as<
                  op_state_t,
                  Kokkos::Execution::ExecutionSpaceImpl::OpState<
                      typename OpStateTest::schedule_sender_t,
                      Tests::Utils::SinkReceiver,
                      clsr_0_t,
                      clsr_1_t,
                      clsr_2_t
                  >
    >);

    static_assert(std::is_nothrow_constructible_v<
                  op_state_t,
                  typename OpStateTest::schedule_sender_t,
                  Tests::Utils::SinkReceiver&&,
                  clsr_0_t&&,
                  clsr_1_t&&,
                  clsr_2_t&&
    >);

    static_assert(stdexec::__tuple_size_v<typename op_state_t::closures_t> == 3);

    return true;
}

static_assert(test_op_state_flattened_from_three());

//! @test Check construction of flattened operation state from three parallel for senders with mixed tags.
consteval bool test_op_state_flattened_from_three_mixed_tags() {
    using sndr_t = decltype(stdexec::then(
        stdexec::bulk(
            Kokkos::Execution::parallel_for(
                typename OpStateTest::schedule_sender_t(),
                Kokkos::RangePolicy<TEST_EXECUTION_SPACE, Kokkos::IndexType<size_t>>(0, 10),
                Tests::Utils::Functors::Labeled<'a'>{}),
            stdexec::par,
            char(10),
            Tests::Utils::Functors::Labeled<'b'>{}),
        Tests::Utils::Functors::Labeled<'c'>{}));

    using op_state_t = stdexec::connect_result_t<sndr_t&&, Tests::Utils::SinkReceiver>;

    using clsr_0_t = Kokkos::Execution::ExecutionSpaceImpl::ParallelForClosure<
        Kokkos::Execution::parallel_for_t,
        TEST_EXECUTION_SPACE,
        Kokkos::Execution::Impl::ParallelForData<
            Tests::Utils::Functors::Labeled<'a'>,
            Kokkos::RangePolicy<TEST_EXECUTION_SPACE, Kokkos::IndexType<size_t>>
        >
    >;
    using clsr_1_t = Kokkos::Execution::ExecutionSpaceImpl::ParallelForClosure<
        stdexec::bulk_t,
        TEST_EXECUTION_SPACE,
        Kokkos::Execution::Impl::ParallelForData<
            Tests::Utils::Functors::Labeled<'b'>,
            Kokkos::dims<1, char>,
            Kokkos::Execution::Impl::Label<std::string_view>
        >
    >;
    using clsr_2_t = Kokkos::Execution::ExecutionSpaceImpl::ThenClosure<
        TEST_EXECUTION_SPACE,
        std::string_view,
        Tests::Utils::Functors::Labeled<'c'>
    >;

    static_assert(std::same_as<
                  op_state_t,
                  Kokkos::Execution::ExecutionSpaceImpl::OpState<
                      typename OpStateTest::schedule_sender_t,
                      Tests::Utils::SinkReceiver,
                      clsr_0_t,
                      clsr_1_t,
                      clsr_2_t
                  >
    >);

    static_assert(std::is_nothrow_constructible_v<
                  op_state_t,
                  typename OpStateTest::schedule_sender_t,
                  Tests::Utils::SinkReceiver&&,
                  clsr_0_t&&,
                  clsr_1_t&&,
                  clsr_2_t&&
    >);

    static_assert(stdexec::__tuple_size_v<typename op_state_t::closures_t> == 3);

    return true;
}

static_assert(test_op_state_flattened_from_three_mixed_tags());

/**
 * @test Check construction of flattened operation state from two parallel for senders,
 *       with a non-dispatching child, not @c const, held by reference.
 */
TEST_F(OpStateTest, op_state_flattened_from_two_with_child_held_by_reference) {
    constexpr size_t size = 10;

    const view_s_t witness(Kokkos::view_alloc(exec, "witness - shared space"));

    const context_t esc{exec};

    using functor_t = Tests::Utils::Functors::SumIndices<view_s_t>;

    auto schd_sndr = stdexec::schedule(esc.get_scheduler());

    auto sndr = Kokkos::Execution::parallel_for(
        Kokkos::Execution::parallel_for(schd_sndr, "hello from pfor", size, functor_t{.data = witness}),
        "hello again from pfor",
        size,
        functor_t{.data = witness});

    auto op_state = stdexec::connect(std::move(sndr), Tests::Utils::SinkReceiver{});

    op_state.start();
    exec.fence();

    ASSERT_EQ(witness(), 2 * (size / 2 * (size - 1)));
}

/**
 * @test Check construction of flattened operation state from three parallel for senders, the first of which is
 *       not @c const and held by reference by the second.
 */
TEST_F(OpStateTest, op_state_flattened_from_three_with_first_held_by_reference) {
    constexpr size_t size = 10;

    const view_s_t witness(Kokkos::view_alloc(exec, "witness - shared space"));

    const context_t esc{exec};

    using functor_t = Tests::Utils::Functors::SumIndices<view_s_t>;

    auto first = Kokkos::Execution::parallel_for(
        stdexec::schedule(esc.get_scheduler()), "hello from pfor", size, functor_t{.data = witness});

    ASSERT_EQ(witness.use_count(), 2);

    auto sndr = Kokkos::Execution::parallel_for(
        Kokkos::Execution::parallel_for(first, "hello again from pfor", size, functor_t{.data = witness}),
        "hello once more from pfor",
        size,
        functor_t{.data = witness});

    ASSERT_EQ(witness.use_count(), 4);

    auto op_state = stdexec::connect(std::move(sndr), Tests::Utils::SinkReceiver{});

    //! The sender held by reference still holds the view: its data was copied, not moved.
    ASSERT_EQ(witness.use_count(), 5);
    ASSERT_GT(stdexec::__get<1>(first).functor.data.use_count(), 0);

    op_state.start();
    exec.fence();

    ASSERT_EQ(witness(), 3 * (size / 2 * (size - 1)));
}

struct StartingDomain : public stdexec::default_domain {
    template <stdexec::sender Sndr, typename Env>
    decltype(auto) transform_sender(stdexec::start_t, Sndr&& sndr, const Env&) const {
        Kokkos::Profiling::markEvent(
            std::format(
                "StartingDomain::transform_sender: stdexec::start_t, {}, {}",
                Kokkos::Execution::Impl::display_string_of<Sndr>(),
                Kokkos::Execution::Impl::display_string_of<Env>()));
        return std::forward<Sndr>(sndr);
    }
};

/**
 * @test Check construction of flattened operation state from two parallel for senders,
 *       with a starting domain transform.
 */
TEST_F(OpStateTest, op_state_flattened_from_two_with_starting_domain_transform) {
    const Kokkos::utils::tests::scoped::callbacks::Manager manager{};

    using recorder_listener_t = RecorderListener<
        BeginFenceEvent,
        BeginParallelForEvent,
        ProfileEvent,
        Kokkos::Execution::Impl::RecordEvent,
        Kokkos::Execution::Impl::WaitEvent
    >;
    using variant_t = typename recorder_listener_t::event_variant_t;

    constexpr size_t size = 10;

    const view_s_t witness(Kokkos::view_alloc(exec, "witness - shared space"));

    const context_t esc{exec};

    using functor_t = Tests::Utils::Functors::SumIndices<view_s_t>;

    /// Since https://github.com/NVIDIA/stdexec/pull/2664, an environment that names a domain must also name a start
    /// scheduler in that same domain.
    const auto in_starting_domain = stdexec::env{
        stdexec::prop{stdexec::get_start_scheduler, Tests::Utils::Schedulers::BasicInlineScheduler<StartingDomain>{}},
        stdexec::prop{         stdexec::get_domain,                                                 StartingDomain{}}
    };

    auto sndr = stdexec::write_env(
        Kokkos::Execution::parallel_for(
            Kokkos::Execution::parallel_for(
                stdexec::schedule(esc.get_scheduler()), "hello from pfor", size, functor_t{.data = witness}),
            "hello again from pfor",
            size,
            functor_t{.data = witness}),
        in_starting_domain);

    // clang-format off
    const auto mark_event_matcher = AProfileEventWithName(
        testing::StartsWith(
            "StartingDomain::transform_sender: stdexec::start_t, "
            "Kokkos::Execution::ExecutionSpaceImpl::ParallelForSender"));
    // clang-format on

    const auto recorded_events = Tests::Utils::record_sync_wait<recorder_listener_t>(std::move(sndr));

    ASSERT_THAT(recorded_events, ([&]() FIX_NVCC_LAMBDA_RETURN_TYPE(recorded_events) {
                    if constexpr (Kokkos::Execution::Impl::has_non_blocking_dispatch<TEST_EXECUTION_SPACE>) {
                        const auto [record, wait] = matchers_for_paired_record_and_wait(exec);
                        return ContainsInOrder<variant_t>(
                            mark_event_matcher,
                            mark_event_matcher,
                            MATCHER_FOR_BEGIN_PFOR(exec, "hello from pfor"),
                            MATCHER_FOR_BEGIN_PFOR(exec, "hello again from pfor"),
                            record,
                            wait);
                    } else {
                        return ContainsInOrder<variant_t>(
                            mark_event_matcher,
                            mark_event_matcher,
                            MATCHER_FOR_BEGIN_PFOR(exec, "hello from pfor"),
                            MATCHER_FOR_BEGIN_PFOR(exec, "hello again from pfor"),
                            MATCHER_FOR_BEGIN_FENCE(exec, dispatch_label(exec, "after dispatch")));
                    }
                }()));

    ASSERT_EQ(witness(), 2 * (size / 2 * (size - 1)));
}

} // namespace Tests::ExecutionSpaceImpl
