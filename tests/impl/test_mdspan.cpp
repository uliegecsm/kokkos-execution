#include "gtest/gtest.h"

#include "desul/atomics.hpp"

#include "kokkos-utils/tests/scoped/ExecutionSpace.hpp"

#include "kokkos-execution/impl/mdspan.hpp"

#include "tests/utils/category.hpp"

/**
 * Utilities for @c std::mdspan
 * ----------------------------
 *
 * This group of tests check the utilities from @ref kokkos-execution/impl/mdspan.hpp.
 *
 * The tests can be found in @ref tests/impl/test_mdspan.cpp.
 */

namespace Tests {

//! @test Check the behavior of @ref Kokkos::Execution::Impl::without_reference_counting_accessor_t.
consteval bool test_without_reference_counting_accessor_t() {
    {
        using nested_t = Kokkos::default_accessor<double>;
        using ref_t = Kokkos::Impl::ReferenceCountedAccessor<Kokkos::HostSpace, nested_t>;
        static_assert(std::same_as<Kokkos::Execution::Impl::without_reference_counting_accessor_t<ref_t>, nested_t>);
    }
    {
        using nested_t = Kokkos::Impl::AtomicAccessorRelaxed<double, desul::MemoryScopeCore>;
        using ref_t = Kokkos::Impl::ReferenceCountedAccessor<Kokkos::HostSpace, nested_t>;
        static_assert(std::same_as<Kokkos::Execution::Impl::without_reference_counting_accessor_t<ref_t>, nested_t>);
    }
    {
        using nested_t = Kokkos::Impl::SpaceAwareAccessor<Kokkos::HostSpace, Kokkos::default_accessor<double>>;
        static_assert(std::same_as<Kokkos::Execution::Impl::without_reference_counting_accessor_t<nested_t>, nested_t>);
    }
    {
        using view_t = Kokkos::View<int[42], Kokkos::LayoutRight, TEST_EXECUTION_SPACE>;
        using mdspan_t = typename view_t::mdspan_type;
        static_assert(std::same_as<
                      mdspan_t,
                      Kokkos::mdspan<
                          int,
                          Kokkos::extents<unsigned long, 42>,
                          Kokkos::layout_right_padded<>,
                          Kokkos::Impl::SpaceAwareAccessor<
                              typename TEST_EXECUTION_SPACE::memory_space,
                              Kokkos::Impl::ReferenceCountedAccessor<
                                  typename TEST_EXECUTION_SPACE::memory_space,
                                  Kokkos::default_accessor<int>
                              >
                          >
                      >
        >);
        static_assert(std::same_as<
                      Kokkos::Execution::Impl::without_reference_counting_accessor_t<typename mdspan_t::accessor_type>,
                      Kokkos::Impl::SpaceAwareAccessor<
                          typename TEST_EXECUTION_SPACE::memory_space,
                          Kokkos::default_accessor<int>
                      >
        >);
    }
    {
        using view_t =
            Kokkos::View<int[42], Kokkos::LayoutRight, TEST_EXECUTION_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        using mdspan_t = typename view_t::mdspan_type;
        static_assert(std::same_as<
                      mdspan_t,
                      Kokkos::mdspan<
                          int,
                          Kokkos::extents<unsigned long, 42>,
                          Kokkos::layout_right_padded<>,
                          Kokkos::Impl::SpaceAwareAccessor<
                              typename TEST_EXECUTION_SPACE::memory_space,
                              Kokkos::default_accessor<int>
                          >
                      >
        >);
        static_assert(std::same_as<
                      Kokkos::Execution::Impl::without_reference_counting_accessor_t<typename mdspan_t::accessor_type>,
                      Kokkos::Impl::SpaceAwareAccessor<
                          typename TEST_EXECUTION_SPACE::memory_space,
                          Kokkos::default_accessor<int>
                      >
        >);
    }

    return true;
}

static_assert(test_without_reference_counting_accessor_t());

class TEST_CATEGORY(MdspanTest)
    : public virtual testing::Test
    , public Kokkos::utils::tests::scoped::ExecutionSpace<TEST_EXECUTION_SPACE> { };

//! @test Check that @c Kokkos::View::to_mdspan returns a reference counted @c mdspan by default.
TEST_F(TEST_CATEGORY(MdspanTest), mdspan_from_view_is_reference_counted) {
    using view_t = Kokkos::View<int, TEST_EXECUTION_SPACE>;

    const view_t data(Kokkos::view_alloc(exec, "data"));

    ASSERT_EQ(data.use_count(), 1);

    const auto mdspan = data.to_mdspan();

    static_assert(std::same_as<decltype(mdspan), const typename view_t::mdspan_type>);

    ASSERT_EQ(data.use_count(), 2);
}

//! @test @c Kokkos::View::to_mdspan is a template over the accessor type and can provide an untracked @c mdspan.
TEST_F(TEST_CATEGORY(MdspanTest), request_non_tracked_mdspan_from_view) {
    using view_t = Kokkos::View<int, TEST_EXECUTION_SPACE>;
    using type = Kokkos::Execution::Impl::without_reference_counting_t<typename view_t::mdspan_type>;

    const view_t data(Kokkos::view_alloc(exec, "data"));

    ASSERT_EQ(data.use_count(), 1);

    const auto mdspan = data.template to_mdspan<typename type::accessor_type>();

    static_assert(std::same_as<decltype(mdspan), const type>);

    ASSERT_EQ(data.use_count(), 1);
}

} // namespace Tests
