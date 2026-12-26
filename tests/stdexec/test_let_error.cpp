#include "gtest/gtest.h"

#include "kokkos-execution/stdexec.hpp"

#include "tests/utils/identifiable_domain.hpp"
#include "tests/utils/schedulers/basic_inline_scheduler.hpp"
#include "tests/utils/senders/per_channel_scheduler.hpp"

/**
 * @addtogroup unittests
 *
 * Check the behavior of @c stdexec::let_error
 * -------------------------------------------
 *
 * This group of tests check the behavior of @c stdexec::let_error.
 *
 * The tests can be found in @ref tests/stdexec/test_let_error.cpp.
 */

namespace Tests {

/**
 * @test @c stdexec::let_error passes a start scheduler when it is able to determine the error scheduler.
 *
 * When there is a single error source, @c stdexec::let_error does provide a start scheduler.
 */
TEST(let_error, passes_a_start_scheduler) {
    using schd_value_t = Tests::Utils::Schedulers::BasicInlineScheduler<Tests::Utils::identifiable_domain<'v'>>;
    using schd_error_t = Tests::Utils::Schedulers::BasicInlineScheduler<Tests::Utils::identifiable_domain<'e'>>;
    using schd_stopped_t = Tests::Utils::Schedulers::BasicInlineScheduler<Tests::Utils::identifiable_domain<'s'>>;

    auto sndr = Tests::Utils::Senders::PerChannelSchedulerSender<
                    schd_value_t,
                    schd_error_t,
                    schd_stopped_t,
                    stdexec::set_error_t
                >{}
              | stdexec::then([](int value) noexcept { return value; }) | stdexec::let_error([](int) noexcept {
                    return stdexec::read_env(stdexec::get_start_scheduler)
                         | stdexec::then([]<typename T>(const T&) noexcept {
                               static_assert(std::same_as<T, schd_error_t>);
                               return 666;
                           });
                });

    const auto [value] = stdexec::sync_wait(std::move(sndr)).value(); // NOLINT(performance-move-const-arg)

    ASSERT_EQ(value, 666);
}

} // namespace Tests
