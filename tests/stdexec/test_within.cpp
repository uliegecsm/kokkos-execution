#include "gtest/gtest.h"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
PRAGMA_DIAGNOSTIC_IGNORED("-Wdeprecated-declarations")
PRAGMA_DIAGNOSTIC_IGNORED("-Wshadow")
#include "exec/single_thread_context.hpp"
#include "exec/static_thread_pool.hpp"
#include "kokkos-execution/stdexec/P3955/within.hpp"
PRAGMA_DIAGNOSTIC_POP

#include "tests/utils/functors/store_thread_id.hpp"
#include "tests/utils/return_thread_id.hpp"
#include "tests/utils/stdexec.hpp"

/**
 * @addtogroup unittests
 *
 * Behavior of @c exec::within
 * ---------------------------
 *
 * This group of tests check the behavior of @c exec::within.
 *
 * The tests can be found in @ref tests/stdexec/test_within.cpp.
 */

namespace Tests {

/**
 * @test The exit scope operation state of @c exec::within runs where the body completes.
 *
 * See also https://github.com/NVIDIA/stdexec/pull/1790#discussion_r4913035149
 * and https://github.com/NVIDIA/stdexec/pull/1790/changes#r4980356502.
 */
TEST(within, who_runs_where) {
    exec::single_thread_context stc_A;
    exec::static_thread_pool stp_B{1};

    auto stc_A_schd = stc_A.get_scheduler();
    auto stp_B_schd = stp_B.get_scheduler();

    using scheduler_A_t = decltype(stc_A.get_scheduler());

    const auto [tid_A] = stdexec::sync_wait(stdexec::schedule(stc_A_schd) | THEN_RETURN_THREAD_ID).value();
    const auto [tid_B] = stdexec::sync_wait(stdexec::schedule(stp_B_schd) | THEN_RETURN_THREAD_ID).value();

    ASSERT_NE(tid_A, tid_B);

    std::thread::id tid_enter_scope{}, tid_body{}, tid_exit_scope{}, tid_done{};

    auto enter_exit_scope_sndr = stdexec::just() | stdexec::then([&]() noexcept {
                                     tid_enter_scope = std::this_thread::get_id();
                                     return stdexec::read_env(stdexec::get_start_scheduler)
                                          | stdexec::let_value([&]<typename T>(T& start_scheduler) noexcept {
                                                /// @bug The exit scope sender is started where the body completes, so it should
                                                ///      see the @c exec::static_thread_pool scheduler as its start scheduler.
                                                static_assert(std::same_as<T, scheduler_A_t>);
                                                EXPECT_EQ(start_scheduler, stc_A_schd);
                                                return stdexec::just();
                                            })
                                          | THEN_STORE_THREAD_ID(&tid_exit_scope);
                                 });

    auto body = stdexec::schedule(stp_B_schd) | THEN_STORE_THREAD_ID(&tid_body);

    // NOLINTNEXTLINE(performance-move-const-arg)
    auto sndr = exec::within(std::move(enter_exit_scope_sndr), std::move(body)) | THEN_STORE_THREAD_ID(&tid_done);

    using sndr_t = decltype(sndr);

    static_assert(stdexec::dependent_sender<sndr_t>);

    /// The provided exit scope sender reads @c stdexec::get_start_scheduler, so the sender is well-formed
    /// only in an environment that provides a start scheduler.
    using start_scheduler_env_t = stdexec::prop<stdexec::get_start_scheduler_t, scheduler_A_t>;

    static_assert(stdexec::sender_in<sndr_t, start_scheduler_env_t>);
    static_assert(!Tests::Utils::has_completion_scheduler_for<sndr_t, stdexec::set_value_t, start_scheduler_env_t>);

    /**
     * The whole sender completes on the domain of the @c exec::within body.
     *
     * @bug It should probably advertise the completion domain of @c exec::static_thread_pool,
     *      as confirmed in https://github.com/NVIDIA/stdexec/pull/1790#discussion_r4933460647.
     */
    static_assert(std::same_as<
                  stdexec::__completion_domain_of_t<stdexec::set_value_t, sndr_t, start_scheduler_env_t>,
                  stdexec::default_domain
    >);

    // NOLINTNEXTLINE(performance-move-const-arg)
    stdexec::sync_wait(stdexec::starts_on(stc_A_schd, std::move(sndr)));

    ASSERT_EQ(tid_enter_scope, tid_A);
    ASSERT_EQ(tid_body, tid_B);
    ASSERT_EQ(tid_exit_scope, tid_B);
    ASSERT_EQ(tid_done, tid_B);
}

} // namespace Tests
