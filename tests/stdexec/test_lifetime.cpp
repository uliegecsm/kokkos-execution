#include "gtest/gtest.h"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
PRAGMA_DIAGNOSTIC_IGNORED("-Wdeprecated-declarations")
PRAGMA_DIAGNOSTIC_IGNORED("-Wshadow")
#include "exec/lifetime.hpp"
#include "exec/single_thread_context.hpp"
#include "exec/static_thread_pool.hpp"
PRAGMA_DIAGNOSTIC_POP

#include "tests/utils/check_rcvr_env_queryable_with.hpp"
#include "tests/utils/functors/store_thread_id.hpp"
#include "tests/utils/return_thread_id.hpp"
#include "tests/utils/sink_receiver.hpp"
#include "tests/utils/stdexec.hpp"

namespace Tests {

struct record_enter_exit_thread_id {
    using type = int;

    std::thread::id *enter = nullptr, *exit = nullptr;

    exec::enter_scope_sender auto operator()(type*) const noexcept {
        return stdexec::just() | stdexec::then([enter = enter, exit = exit]() {
                   *enter = std::this_thread::get_id();
                   /// @bug The exit scope sender environment is not queryable with @c stdexec::get_start_scheduler_t.
                   ///      See https://github.com/NVIDIA/stdexec/pull/1790#issuecomment-7970627883.
                   ///      Looking at:
                   ///        * https://github.com/NVIDIA/stdexec/blob/400571b532cfe91af16fb6f9349e9a12606cf124/test/exec/test_within.cpp#L162-L164
                   ///        * https://github.com/NVIDIA/stdexec/blob/400571b532cfe91af16fb6f9349e9a12606cf124/include/exec/within.hpp#L296-L304
                   ///        * https://github.com/NVIDIA/stdexec/blob/400571b532cfe91af16fb6f9349e9a12606cf124/include/exec/within.hpp#L289
                   ///      it seems that when the connect throws, we could still tell the exit scope what's its start scheduler, and otherwise
                   ///      when it's called after the body completes, we also know where it starts. So it seems too restrictive for now.
                   ///      See also https://github.com/NVIDIA/stdexec/issues/2686.
                   return stdexec::just()
                        | Tests::Utils::check_rcvr_env_not_queryable_with<stdexec::get_start_scheduler_t>()
                        | THEN_STORE_THREAD_ID(exit);
               });
    }
};

/**
 * @test The exit scope operation state of @c exec::lifetime runs where the body completes.
 *
 * See also https://github.com/NVIDIA/stdexec/pull/1790#discussion_r4913035149
 * and https://github.com/NVIDIA/stdexec/pull/1790/changes#r4980356502.
 */
TEST(lifetime, who_runs_where) {
    exec::single_thread_context stc_A;
    exec::static_thread_pool stp_B{1};

    auto stc_A_schd = stc_A.get_scheduler();
    auto stp_B_schd = stp_B.get_scheduler();

    using scheduler_A_t = decltype(stc_A.get_scheduler());

    const auto [tid_A] = stdexec::sync_wait(stdexec::schedule(stc_A_schd) | THEN_RETURN_THREAD_ID).value();
    const auto [tid_B] = stdexec::sync_wait(stdexec::schedule(stp_B_schd) | THEN_RETURN_THREAD_ID).value();

    ASSERT_NE(tid_A, tid_B);

    std::thread::id tid_enter_scope{}, tid_body{}, tid_exit_scope{}, tid_done{};

    auto sndr = exec::lifetime(
                    [&stp_B_schd, &tid_body](int&) {
                        return stdexec::schedule(stp_B_schd) | THEN_STORE_THREAD_ID(&tid_body);
                    },
                    record_enter_exit_thread_id{
                        .enter = std::addressof(tid_enter_scope), .exit = std::addressof(tid_exit_scope)})
              | THEN_STORE_THREAD_ID(&tid_done);

    using sndr_t = decltype(sndr);

    static_assert(stdexec::dependent_sender<sndr_t>);

    /// The whole sender will be started on @c stc_A_schd.
    using start_scheduler_env_t = stdexec::prop<stdexec::get_start_scheduler_t, scheduler_A_t>;

    static_assert(stdexec::sender_in<sndr_t, start_scheduler_env_t>);
    static_assert(!Tests::Utils::has_completion_scheduler_for<sndr_t, stdexec::set_value_t, start_scheduler_env_t>);

    /**
     * The whole sender completes on the domain of the @c exec::lifetime body.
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

//! Inspired by the examples from @cite P3955R2. It calls @c T::exit when the scope ends.
template <typename T> requires ( std::constructible_from<T, size_t*> && requires (T& obj) {
    {obj.exit() } -> std::same_as<void>;
})
struct scope_object_with_exit {
    using type = T;

    size_t* counter;

    exec::enter_scope_sender auto operator()(type* storage) const noexcept {
        return stdexec::just() | stdexec::then([counter = counter, storage = storage]() {
                   auto* ptr = std::construct_at(storage, counter);
                   return stdexec::just() | stdexec::then([ptr]() noexcept { ptr->exit(); });
               });
    }
};

struct DoSomethingOnExit {
    size_t* counter;

    void exit() noexcept {
        std::printf("I just reached the finish line of my lifetime.\n"); // NOLINT(modernize-use-std-print)
        ++*counter;
    }
};

//! @test Check that @c exec::lifetime works as expected.
TEST(lifetime, scope_object_with_exit) {
    size_t counter = 0;

    stdexec::sync_wait(
        exec::lifetime(
            [&counter](DoSomethingOnExit&) {
                EXPECT_EQ(counter, 0);
                return stdexec::just();
            },
            scope_object_with_exit<DoSomethingOnExit>{.counter = std::addressof(counter)}));

    ASSERT_EQ(counter, 1);
}

} // namespace Tests
