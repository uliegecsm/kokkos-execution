#include "gtest/gtest.h"

#include "kokkos-execution/impl/properties.hpp"
#include "kokkos-execution/impl/type_traits.hpp"

/**
 * @addtogroup unittests
 *
 * Type traits utilities
 * ---------------------
 *
 * This group of tests check the behavior of type traits utilities from @ref kokkos-execution/impl/type_traits.hpp.
 *
 * The tests can be found in @ref tests/impl/test_type_traits.cpp.
 */

namespace Tests::Impl {

struct Derived : Kokkos::Execution::Impl::properties<int> { };

struct Plain { };

//! @test Check the behavior of @ref Kokkos::Execution::Impl::is_instance_of.
consteval bool test_is_instance_of() {
    static_assert(Kokkos::Execution::Impl::is_instance_of<std::vector<int>, std::vector>);
    static_assert(Kokkos::Execution::Impl::is_instance_of<
                  Kokkos::Execution::Impl::properties<>,
                  Kokkos::Execution::Impl::properties
    >);
    static_assert(Kokkos::Execution::Impl::is_instance_of<
                  Kokkos::Execution::Impl::properties<int, double>,
                  Kokkos::Execution::Impl::properties
    >);
    static_assert(Kokkos::Execution::Impl::is_instance_of<
                  Kokkos::Execution::Impl::properties<Kokkos::Execution::Impl::properties<int>>,
                  Kokkos::Execution::Impl::properties
    >);

    static_assert(!Kokkos::Execution::Impl::is_instance_of<
                  Kokkos::Execution::Impl::properties<Kokkos::Execution::Impl::properties<int>>,
                  std::vector
    >);
    static_assert(!Kokkos::Execution::Impl::is_instance_of<std::vector<int>, Kokkos::Execution::Impl::properties>);

    static_assert(!Kokkos::Execution::Impl::is_instance_of<int, std::vector>);
    static_assert(!Kokkos::Execution::Impl::is_instance_of<Plain, Kokkos::Execution::Impl::properties>);
    static_assert(!Kokkos::Execution::Impl::is_instance_of<void, Kokkos::Execution::Impl::properties>);
    static_assert(!Kokkos::Execution::Impl::is_instance_of<int*, Kokkos::Execution::Impl::properties>);

    //! Inheritance is not instantiation.
    static_assert(!Kokkos::Execution::Impl::is_instance_of<Derived, Kokkos::Execution::Impl::properties>);

    return true;
}

static_assert(test_is_instance_of());

//! Because we need at least one discoverable runtime test per unit.
TEST(is, useless) {
}

} // namespace Tests::Impl
