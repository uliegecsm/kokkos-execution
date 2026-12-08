#if defined(__cpp_impl_reflection)
#    include <meta>
#endif

#include "gtest/gtest.h"

#include "Kokkos_Macros.hpp"
#if defined(KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES)
import kokkos.graph;
#else
#    include "Kokkos_Graph.hpp"
#endif

#include "kokkos-utils/tests/scoped/ExecutionSpace.hpp"

#include "tests/utils/category.hpp"
#include "tests/utils/functors/counter.hpp"

/**
 * @addtogroup unittests
 *
 * Check the behavior of @c Kokkos::Experimental::Graph
 * ----------------------------------------------------
 *
 * This group of tests check the behavior of @c Kokkos::Experimental::Graph.
 *
 * The tests can be found in @ref tests/kokkos/test_graph.cpp.
 */

namespace Tests {

class TEST_CATEGORY(GraphTest)
    : public virtual testing::Test
    , public Kokkos::utils::tests::scoped::ExecutionSpace<TEST_EXECUTION_SPACE> { };

#if defined(__cpp_impl_reflection)
/**
 * @test The constructor of @c Kokkos::Experimental::Graph takes its device handle by @c const @c lvalue.
 *
 * @note If the test fails, revise how our implementation passes the device handle to the @c Kokkos::Experimental::Graph
 *       constructor to avoid copies.
 */
consteval bool test_graph_constructor_takes_device_handle_by_const_lvalue() {
    using graph_t = Kokkos::Experimental::Graph<TEST_EXECUTION_SPACE>;
    using device_handle_t = Kokkos::Impl::DeviceHandle<TEST_EXECUTION_SPACE>;

    for (const auto& member: std::meta::members_of(^^graph_t, std::meta::access_context::current())) {
        if (!std::meta::is_constructor(member) || std::meta::is_default_constructor(member)
            || std::meta::is_copy_constructor(member) || std::meta::is_move_constructor(member))
            continue;

        if (const auto params = std::meta::parameters_of(member); !params.empty()) {
            const auto first_param_type = std::meta::type_of(params.at(0));
            if (!std::meta::is_lvalue_reference_type(first_param_type)
                || !std::meta::is_const_type(std::meta::remove_reference(first_param_type))
                || std::meta::remove_cvref(first_param_type) != ^^device_handle_t)
                throw std::meta::display_string_of(first_param_type);
        } else {
            throw "Unsupported case.";
        }
    }

    return true;
}

static_assert(test_graph_constructor_takes_device_handle_by_const_lvalue());
#endif

/**
 * @test Check how many copies and moves are involved during graph lifecycle.
 *
 * Update the expected counts once https://github.com/kokkos/kokkos/pull/9780 is merged.
 */
TEST_F(TEST_CATEGORY(GraphTest), copies_and_moves) {
    using counter_t = Tests::Utils::Functors::Counter;

    counter_t counter;

    counter_t::reset();

    [[maybe_unused]]
    const auto graph_from_lvalue_functor = Kokkos::Experimental::create_graph(
        Kokkos::Experimental::get_device_handle(exec), [&](const auto& root) { root.then_parallel_for(42, counter); });

    CHECK_COUNTER_COPIES_AND_MOVES(EXPECT, 0, 3, 0, 0)

    counter_t::reset();

    [[maybe_unused]]
    const auto graph_from_xvalue_functor =
        Kokkos::Experimental::create_graph(Kokkos::Experimental::get_device_handle(exec), [&](const auto& root) {
            root.then_parallel_for(42, std::move(counter));
        });

    CHECK_COUNTER_COPIES_AND_MOVES(EXPECT, 0, 2, 0, 1)

    counter_t::reset();

    [[maybe_unused]]
    const auto graph_from_prvalue_functor =
        Kokkos::Experimental::create_graph(Kokkos::Experimental::get_device_handle(exec), [](const auto& root) {
            root.then_parallel_for(42, counter_t{});
        });

    CHECK_COUNTER_COPIES_AND_MOVES(EXPECT, 0, 2, 0, 1)
}

} // namespace Tests
