#include "gtest/gtest.h"

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
KOKKOS_EXECUTION_STDEXEC_PRAGMA_DIAGNOSTIC_IGNORED
#include "exec/fork_join.hpp"
#include "exec/single_thread_context.hpp"
PRAGMA_DIAGNOSTIC_POP

#include "tests/utils/check_completion_scheduler_type.hpp"
#include "tests/utils/functors/no_op.hpp"
#include "tests/utils/stdexec.hpp"

/**
 * @addtogroup unittests
 *
 * Behavior of @c exec::fork_join
 * ------------------------------
 *
 * This group of tests check the behavior of @c exec::fork_join.
 *
 * The tests can be found in @ref tests/stdexec/test_fork_join.cpp.
 */

namespace Tests {

//! @test There is no completion scheduler after @c exec::fork_join only if there is at least one closure that uses @c stdexec::continues_on.
consteval bool test_fork_join_no_completion_scheduler_after_if_transition_in_closure() {
    using functor_t = Tests::Utils::Functors::NoOp<false, false, false>;

    using schedule_sndr_t = decltype(stdexec::schedule(std::declval<exec::single_thread_context>().get_scheduler()));
    using continues_on_clsr_t = decltype(stdexec::continues_on(
        std::declval<exec::single_thread_context>().get_scheduler()));

    // clang-format off
    using sndr_a_t = decltype(std::declval<schedule_sndr_t>()
        | exec::fork_join(stdexec::then(functor_t{}), stdexec::then(functor_t{})));
    using sndr_b_t = decltype(std::declval<schedule_sndr_t>() | stdexec::then(functor_t{})
        | exec::fork_join(stdexec::then(functor_t{}), stdexec::then(functor_t{})));
    using sndr_c_t = decltype(std::declval<schedule_sndr_t>() | stdexec::then(functor_t{})
        | exec::fork_join(stdexec::then(functor_t{}), stdexec::then(functor_t{})) | stdexec::then(functor_t{}));
    using sndr_d_t = decltype(std::declval<schedule_sndr_t>()
        | exec::fork_join(
            stdexec::then(functor_t{}),
            std::declval<continues_on_clsr_t>() | stdexec::then(functor_t{})));
    using sndr_e_t = decltype(std::declval<schedule_sndr_t>()
        | exec::fork_join(
            std::declval<continues_on_clsr_t>() | stdexec::then(functor_t{}),
            stdexec::then(functor_t{})));
    using sndr_f_t = decltype(std::declval<schedule_sndr_t>()
        | exec::fork_join(
            std::declval<continues_on_clsr_t>() | stdexec::then(functor_t{}),
            std::declval<continues_on_clsr_t>() | stdexec::then(functor_t{})));
    // clang-format on

    static_assert(stdexec::dependent_sender<sndr_a_t>);
    static_assert(stdexec::dependent_sender<sndr_b_t>);
    static_assert(stdexec::dependent_sender<sndr_c_t>);
    static_assert(stdexec::dependent_sender<sndr_d_t>);
    static_assert(stdexec::dependent_sender<sndr_e_t>);
    static_assert(stdexec::dependent_sender<sndr_f_t>);

    static_assert(Tests::Utils::has_completion_scheduler_for<sndr_a_t, stdexec::set_value_t, stdexec::env<>>);
    static_assert(Tests::Utils::has_completion_scheduler_for<sndr_b_t, stdexec::set_value_t, stdexec::env<>>);
    static_assert(Tests::Utils::has_completion_scheduler_for<sndr_c_t, stdexec::set_value_t, stdexec::env<>>);
    static_assert(!Tests::Utils::has_completion_scheduler_for<sndr_d_t, stdexec::set_value_t, stdexec::env<>>);
    static_assert(!Tests::Utils::has_completion_scheduler_for<sndr_e_t, stdexec::set_value_t, stdexec::env<>>);
    static_assert(!Tests::Utils::has_completion_scheduler_for<sndr_f_t, stdexec::set_value_t, stdexec::env<>>);

    return true;
}

static_assert(test_fork_join_no_completion_scheduler_after_if_transition_in_closure());

//! Because we need at least one discoverable runtime test per unit.
TEST(is, useless) {
}

} // namespace Tests
