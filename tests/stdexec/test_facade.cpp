#include "gtest/gtest.h"

#include "kokkos-execution/stdexec.hpp"

#include "tests/utils/check_rcvr.hpp"
#include "tests/utils/check_rcvr_env.hpp"
#include "tests/utils/functors/no_op.hpp"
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

//! Because we need at least one discoverable runtime test per unit.
TEST(is, useless) {
}

} // namespace Tests
