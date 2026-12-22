#include "gtest/gtest.h"

#include "Kokkos_Macros.hpp"

#include "kokkos-execution/stdexec.hpp"

#include "tests/utils/check_rcvr.hpp"
#include "tests/utils/check_rcvr_env.hpp"
#include "tests/utils/check_rcvr_env_queryable_with.hpp"
#include "tests/utils/functors/no_op.hpp"
#include "tests/utils/identifiable_domain.hpp"
#include "tests/utils/schedulers/basic_inline_scheduler.hpp"
#include "tests/utils/senders/per_channel_scheduler.hpp"
#include "tests/utils/sink_receiver.hpp"

/**
 * @addtogroup unittests
 *
 * Behavior of @c stdexec::__facade and related
 * --------------------------------------------
 *
 * This group of tests check the behavior of @c stdexec::__facade utilities.
 *
 * The tests can be found in @ref tests/stdexec/test_facade.cpp.
 */

namespace Tests {

//! @test Use @c stdexec::__facade::__events_of, which uses @c stdexec::__facade::__walk, on a sender of @c stdexec::then.
consteval bool test_then_walk() {
    using sndr_t =
        decltype(stdexec::just(int(42)) | stdexec::then([](const int) noexcept { return 42.; }) | stdexec::then([](const double) {
                     return char(42);
                 }));
    using base_t = stdexec::__facade::__facade_sender_t<sndr_t>;

    static_assert(std::same_as<typename base_t::__tag_t, stdexec::then_t>);

    using algorithm_t = stdexec::__facade::__algorithm<typename base_t::__tag_t>;

    using events_t = decltype(stdexec::__facade::__events_of<stdexec::__facade::__ctx<algorithm_t, base_t>>());

    static_assert(std::same_as<
                  events_t,
                  stdexec::__facade::__events<
                      stdexec::__facade::__walk_event<
                          stdexec::set_value_t(char),
                          stdexec::__facade::__via<
                              stdexec::__facade::__child<0>,
                              stdexec::set_value_t,
                              stdexec::__facade::__from_start
                          >
                      >,
                      stdexec::__facade::__walk_event<
                          stdexec::set_error_t(std::exception_ptr),
                          stdexec::__facade::__via<
                              stdexec::__facade::__child<0>,
                              stdexec::set_value_t,
                              stdexec::__facade::__from_start
                          >
                      >
                  >
    >);

    return true;
}

static_assert(test_then_walk());

//! @test Walk on a sender of @c stdexec::let_value.
consteval bool test_let_value_walk() {
    using sndr_t = decltype(stdexec::just(42) | stdexec::let_value([](int&) noexcept { return stdexec::just('x'); }));
    using base_t = stdexec::__facade::__facade_sender_t<sndr_t>;
    using algorithm_t = stdexec::__facade::__algorithm<stdexec::let_value_t>;
    using events_t =
        decltype(stdexec::__facade::__events_of<stdexec::__facade::__ctx<algorithm_t, base_t, stdexec::env<>>>());

    using expt_events_t = stdexec::__facade::__walk_event<
        stdexec::set_value_t(char),
        stdexec::__facade::__via<
            stdexec::__let::__result_op<int>,
            stdexec::set_value_t,
            stdexec::__facade::__via<stdexec::__facade::__child<0>, stdexec::set_value_t, stdexec::__facade::__from_start>
        >
    >;

    static_assert(std::same_as<events_t, stdexec::__facade::__events<expt_events_t>>);

    return true;
}

static_assert(test_let_value_walk());

//! Helpers for @ref Tests::test_when_all_idx.
struct TestWhenAll {
    using state_t = stdexec::__when_all::__state<
        Tests::Utils::SinkReceiver,
        stdexec::__tup::__tuple<
            stdexec::__opt::__optional<stdexec::__tup::__tuple<>>,
            stdexec::__opt::__optional<stdexec::__tup::__tuple<>>,
            stdexec::__opt::__optional<stdexec::__tup::__tuple<>>,
            stdexec::__opt::__optional<stdexec::__tup::__tuple<>>,
            stdexec::__opt::__optional<stdexec::__tup::__tuple<>>
        >,
        stdexec::__variant<>,
        5,
        false,
        false,
        false
    >;

    template <std::size_t Idx>
    using rcvr_t = stdexec::__facade::__receiver<
        stdexec::__facade::__algorithm<stdexec::when_all_t>,
        stdexec::__facade::__child<Idx>,
        state_t,
        stdexec::env<>
    >;

    using env_t = stdexec::env_of_t<rcvr_t<0>>;
};

//! @test Check that @c stdexec::when_all encodes the child index in the receiver type, but not in the environment type.
consteval bool test_when_all_idx() {
    const auto check_expt_env = stdexec::just() | Tests::Utils::check_rcvr_env<typename TestWhenAll::env_t>();

    auto sndr = stdexec::when_all(
        check_expt_env,
        stdexec::just() | Tests::Utils::check_rcvr<typename TestWhenAll::rcvr_t<1>>(),
        check_expt_env,
        stdexec::just() | Tests::Utils::check_rcvr<typename TestWhenAll::rcvr_t<3>>(),
        check_expt_env);

    const auto opstate =
        stdexec::connect(std::move(sndr), Tests::Utils::SinkReceiver{}); // NOLINT(performance-move-const-arg)

    return true;
}

static_assert(test_when_all_idx());

template <stdexec::sender Sndr, typename Tag, typename Env, typename ExptSchedPlaceOfType>
consteval void check_sched_place_of() {
    constexpr auto sched_place_of = stdexec::__facade::__sched_place_of(
        stdexec::__mtype<stdexec::env_of_t<Sndr>>(), Tag{}, stdexec::__mtype<Env>());
    static_assert(std::same_as<decltype(sched_place_of), const stdexec::__mtype<ExptSchedPlaceOfType>>);
}

//! @test Check the behavior of @c stdexec::__facade::__sched_place_of.
TEST(Facade, sched_place_of) {
    using schd_value_t = Tests::Utils::Schedulers::BasicInlineScheduler<Tests::Utils::identifiable_domain<'v'>>;
    using schd_error_t = Tests::Utils::Schedulers::BasicInlineScheduler<Tests::Utils::identifiable_domain<'e'>>;
    using schd_stopped_t = Tests::Utils::Schedulers::BasicInlineScheduler<Tests::Utils::identifiable_domain<'s'>>;

    stdexec::sender auto schd_sndr =
        Tests::Utils::Senders::PerChannelSchedulerSender<schd_value_t, schd_error_t, schd_stopped_t>{};

    using schd_sndr_t = decltype(schd_sndr);

    check_sched_place_of<schd_sndr_t, stdexec::set_value_t, stdexec::env<>, void>();
    check_sched_place_of<schd_sndr_t, stdexec::set_error_t, stdexec::env<>, void>();
    check_sched_place_of<schd_sndr_t, stdexec::set_stopped_t, stdexec::env<>, void>();

    auto head_throw = schd_sndr | stdexec::then([](int value) { return value + 1; });
    auto head_nothrow = std::move(schd_sndr) // NOLINT(performance-move-const-arg)
                      | stdexec::then([](int value) noexcept { return value + 1; });

    using head_throw_t = decltype(head_throw);
    using head_nothrow_t = decltype(head_nothrow);

    //! Both @c nothrow and throwing versions are able to uniquely determine their @c stdexec::set_value_t completion scheduler.
    check_sched_place_of<
        head_throw_t,
        stdexec::set_value_t,
        stdexec::env<>,
        stdexec::__facade::__completion_scheduler_of<stdexec::__facade::__child<0>, stdexec::set_value_t>
    >();
    check_sched_place_of<
        head_nothrow_t,
        stdexec::set_value_t,
        stdexec::env<>,
        stdexec::__facade::__completion_scheduler_of<stdexec::__facade::__child<0>, stdexec::set_value_t>
    >();

    /**
     * The throwing one cannot determine the @c stdexec::set_error_t completion scheduler, because it may stem from
     * two different sources that it cannot statically attribute to "the same place":
     *  1. The child completes on the @c stdexec::set_value_t channel, and the @c stdexec::then operation throws. In this case, the
     *     @c stdexec::set_error_t completion scheduler is the @c stdexec::set_value_t completion scheduler of the child.
     *  2. The child completes on the @c stdexec::set_error_t channel, in which case the @c stdexec::set_error_t completion
     *     scheduler is the one of the child.
     */
    check_sched_place_of<head_throw_t, stdexec::set_error_t, stdexec::env<>, void>();
    check_sched_place_of<
        head_nothrow_t,
        stdexec::set_error_t,
        stdexec::env<>,
        stdexec::__facade::__completion_scheduler_of<stdexec::__facade::__child<0>, stdexec::set_error_t>
    >();

    //! Both @c nothrow and throwing versions are able to uniquely determine their @c stdexec::set_stopped_t completion scheduler.
    check_sched_place_of<
        head_throw_t,
        stdexec::set_stopped_t,
        stdexec::env<>,
        stdexec::__facade::__completion_scheduler_of<stdexec::__facade::__child<0>, stdexec::set_stopped_t>
    >();
    check_sched_place_of<
        head_nothrow_t,
        stdexec::set_stopped_t,
        stdexec::env<>,
        stdexec::__facade::__completion_scheduler_of<stdexec::__facade::__child<0>, stdexec::set_stopped_t>
    >();

    /// @note In the future, there might be a start scheduler, see also
    ///       https://github.com/NVIDIA/stdexec/issues/2673.
    struct ErrorHandler {
        using sndr_t = decltype(Tests::Utils::check_rcvr_env_not_queryable_with<stdexec::get_start_scheduler_t>(
            stdexec::just()));

        //! One of the error completion signatures is @c stdexec::set_error_t(int).
        [[maybe_unused]]
        sndr_t operator()(const int) const;

        //! One of the error completion signatures is @c stdexec::set_error_t(std::exception_ptr).
#if defined(KOKKOS_COMPILER_CLANG)
        [[maybe_unused]]
#endif
        sndr_t operator()(const std::exception_ptr) const { // NOLINT(performance-unnecessary-value-param)
            return {};
        }
    };

    auto sndr_throw = std::move(head_throw) // NOLINT(performance-move-const-arg)
                    | stdexec::let_value([](int) { return stdexec::read_env(stdexec::get_start_scheduler); })
                    | stdexec::then([]<typename T>(T) {
                          static_assert(std::same_as<T, schd_value_t>);
                          throw std::runtime_error("Should be caught.");
                      })
                    | stdexec::let_error(ErrorHandler{});

    auto sndr_nothrow = std::move(head_nothrow) // NOLINT(performance-move-const-arg)
                      | stdexec::let_value([](int) noexcept { return stdexec::read_env(stdexec::get_start_scheduler); })
                      | stdexec::then([]<typename T>(const T&) {
                            static_assert(std::same_as<T, schd_value_t>);
                            throw std::runtime_error("Should be caught.");
                        })
                      | stdexec::let_error(ErrorHandler{});

    ASSERT_TRUE(stdexec::sync_wait(std::move(sndr_throw)).has_value());   // NOLINT(performance-move-const-arg)
    ASSERT_TRUE(stdexec::sync_wait(std::move(sndr_nothrow)).has_value()); // NOLINT(performance-move-const-arg)
}

} // namespace Tests
