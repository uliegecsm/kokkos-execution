#include "gtest/gtest.h"

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
KOKKOS_EXECUTION_STDEXEC_PRAGMA_DIAGNOSTIC_IGNORED
#include "exec/single_thread_context.hpp"
PRAGMA_DIAGNOSTIC_POP

/**
 * @addtogroup unittests
 *
 * Forward progress guarantee query
 * --------------------------------
 *
 * This group of tests check the behavior of @c stdexec *w.r.t* the @c stdexec::get_forward_progress_guarantee query.
 *
 * The tests can be found in @ref tests/stdexec/test_forward_progress_guarantee.cpp.
 */

namespace Tests {

//! @test The @c exec::single_thread_context scheduler provides @c stdexec::forward_progress_guarantee::parallel forward progress guarantee.
TEST(SingleThreadContext, cou) {
    exec::single_thread_context stc{};

    ASSERT_EQ(
        stdexec::get_forward_progress_guarantee(stc.get_scheduler()), stdexec::forward_progress_guarantee::parallel);
}

} // namespace Tests
