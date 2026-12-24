#include "gtest/gtest.h"

#include "Kokkos_Macros.hpp"
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#    include "Kokkos_Core.hpp"
#endif

#include "kokkos-execution/parallel_for.hpp"

#include "tests/utils/functors/counter.hpp"
#include "tests/utils/functors/no_op.hpp"
#include "tests/utils/properties.hpp"
#include "tests/utils/stdexec.hpp"

/**
 * @addtogroup unittests
 *
 * Sender adaptor @c Kokkos::Execution::parallel_for
 * -------------------------------------------------
 *
 * This group of tests check @ref Kokkos::Execution::parallel_for.
 *
 * The tests can be found in @ref tests/test_parallel_for.cpp.
 */

namespace Tests {

//! @test The @ref Kokkos::Execution::parallel_for_t operator may be used in a constant expression.
consteval bool test_parallel_for_in_constant_expression() {
    using functor_t = Tests::Utils::Functors::NoOp<false, false, false>;

    [[maybe_unused]]
    const auto sndr_a = Kokkos::Execution::parallel_for(42, functor_t{});

    [[maybe_unused]]
    const auto sndr_b = Kokkos::Execution::parallel_for(Kokkos::range_slice<size_t, size_t>{42, 43}, functor_t{});

    return std::is_constant_evaluated();
}

static_assert(test_parallel_for_in_constant_expression());

//! @test The uncustomized @ref Kokkos::Execution::parallel_for adds @c stdexec::set_error_t only if the functor may throw.
consteval bool test_parallel_for_completion_signatures() {
    // NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(_policy_or_iter_space_, _functor_, _sigs_, ...)                        \
    {                                                                                                                  \
        using sndr_t = decltype(Kokkos::Execution::parallel_for(                                                       \
            std::declval<Tests::Utils::just_sndr_t>(),                                                                 \
            std::declval<KOKKOS_IMPL_STRIP_PARENS(_policy_or_iter_space_)>(),                                          \
            std::declval<KOKKOS_IMPL_STRIP_PARENS(_functor_)>()));                                                     \
        static_assert(                                                                                                 \
            stdexec::get_completion_signatures<sndr_t>()                                                               \
            == stdexec::completion_signatures<_sigs_ __VA_OPT__(, ) __VA_ARGS__>{});                                   \
    }

    using nothrow_t = Tests::Utils::Functors::NoOp<false, false, false>;
    using throw_t = Tests::Utils::Functors::NoOp<true, false, false>;

    struct WorkTag { };

    //! With a @c Kokkos::dims.
    {
        using dims_t = Kokkos::dims<1, int>;

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(dims_t, nothrow_t, stdexec::set_value_t())

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(
            dims_t, throw_t, stdexec::set_value_t(), stdexec::set_error_t(std::exception_ptr))
    }

    //! With a @c Kokkos::RangePolicy.
    {
        using range_t = Kokkos::RangePolicy<TEST_EXECUTION_SPACE>;

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(range_t, nothrow_t, stdexec::set_value_t())

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(
            range_t, throw_t, stdexec::set_value_t(), stdexec::set_error_t(std::exception_ptr))
    }

    //! With a tagged @c Kokkos::RangePolicy.
    {
        using tagged_range_t = Kokkos::RangePolicy<TEST_EXECUTION_SPACE, WorkTag>;

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(tagged_range_t, nothrow_t, stdexec::set_value_t())

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(
            tagged_range_t, throw_t, stdexec::set_value_t(), stdexec::set_error_t(std::exception_ptr))
    }

    //! With a @c Kokkos::MDRangePolicy.
    {
        using md_range_t = Kokkos::MDRangePolicy<TEST_EXECUTION_SPACE, Kokkos::Rank<2>>;

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(md_range_t, nothrow_t, stdexec::set_value_t())

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(
            md_range_t, throw_t, stdexec::set_value_t(), stdexec::set_error_t(std::exception_ptr))
    }

    //! With a tagged @c Kokkos::MDRangePolicy.
    {
        using md_range_t = Kokkos::MDRangePolicy<TEST_EXECUTION_SPACE, Kokkos::Rank<2>, WorkTag>;

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(md_range_t, nothrow_t, stdexec::set_value_t())

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(
            md_range_t, throw_t, stdexec::set_value_t(), stdexec::set_error_t(std::exception_ptr))
    }

    //! With a @c Kokkos::TeamPolicy.
    {
        using team_t = Kokkos::TeamPolicy<TEST_EXECUTION_SPACE>;

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(team_t, nothrow_t, stdexec::set_value_t())

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(
            team_t, throw_t, stdexec::set_value_t(), stdexec::set_error_t(std::exception_ptr))
    }

    //! With a tagged @c Kokkos::TeamPolicy.
    {
        using team_t = Kokkos::TeamPolicy<TEST_EXECUTION_SPACE, WorkTag>;

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(team_t, nothrow_t, stdexec::set_value_t())

        TEST_PARALLEL_FOR_COMPLETION_SIGNATURES(
            team_t, throw_t, stdexec::set_value_t(), stdexec::set_error_t(std::exception_ptr))
    }

    //! The error and stopped completions of the predecessor are kept, and nothing is added if it never completes with values.
    {
        using sndr_t = decltype(Kokkos::Execution::parallel_for(
            stdexec::just_error(42), Kokkos::dims<1, int>{42}, std::declval<throw_t>()));

        static_assert(
            stdexec::get_completion_signatures<sndr_t>()
            == stdexec::completion_signatures<stdexec::set_error_t(int)>{});
    }
    {
        using sndr_t = decltype(Kokkos::Execution::parallel_for(
            stdexec::just_stopped(), Kokkos::dims<1, int>{42}, std::declval<throw_t>()));

        static_assert(
            stdexec::get_completion_signatures<sndr_t>() == stdexec::completion_signatures<stdexec::set_stopped_t()>{});
    }

    return true;
}

static_assert(test_parallel_for_completion_signatures());

class ParallelForDataTest : public testing::Test {
   public:
    using functor_t = Tests::Utils::Functors::NoOp<false, false, false>;
    using iter_space_t = Kokkos::range_slice<int, int>;

    using data_t = Kokkos::Execution::Impl::ParallelForData<functor_t, iter_space_t>;

    using labeled_data_t = Kokkos::Execution::Impl::ParallelForData<
        functor_t,
        iter_space_t,
        Kokkos::Execution::Impl::Label<std::string_view>
    >;

    using multi_data_t = Kokkos::Execution::Impl::ParallelForData<
        functor_t,
        iter_space_t,
        Kokkos::Execution::Impl::Label<std::string>,
        std::monostate
    >;
};

//! @test Check that @ref Kokkos::Execution::Impl::parallel_for_data works as expected.
consteval bool test_parallel_for_data_concept() {
    static_assert(!Kokkos::Execution::Impl::parallel_for_data<int>);
    static_assert(Kokkos::Execution::Impl::parallel_for_data<typename ParallelForDataTest::data_t>);
    static_assert(Kokkos::Execution::Impl::parallel_for_data<typename ParallelForDataTest::labeled_data_t>);
    static_assert(Kokkos::Execution::Impl::parallel_for_data<typename ParallelForDataTest::multi_data_t>);

    return true;
}

static_assert(test_parallel_for_data_concept());

//! @test Check @ref Kokkos::Execution::Impl::ParallelForData traits.
consteval bool test_parallel_for_data_traits() {
    //! Is an aggregate.
    static_assert(std::is_aggregate_v<typename ParallelForDataTest::data_t>);
    static_assert(std::is_aggregate_v<typename ParallelForDataTest::labeled_data_t>);
    static_assert(std::is_aggregate_v<typename ParallelForDataTest::multi_data_t>);

    //! Is nothrow move constructible.
    static_assert(std::is_nothrow_move_constructible_v<typename ParallelForDataTest::data_t>);
    static_assert(std::is_nothrow_move_constructible_v<typename ParallelForDataTest::labeled_data_t>);
    static_assert(std::is_nothrow_move_constructible_v<typename ParallelForDataTest::multi_data_t>);

    //! Aliases.
    static_assert(
        std::same_as<typename ParallelForDataTest::data_t::functor_t, typename ParallelForDataTest::functor_t>);
    static_assert(std::same_as<
                  typename ParallelForDataTest::data_t::policy_or_iter_space_t,
                  typename ParallelForDataTest::iter_space_t
    >);
    static_assert(
        std::same_as<typename ParallelForDataTest::data_t::properties_t, Kokkos::Execution::Impl::properties<>>);
    static_assert(std::same_as<
                  typename ParallelForDataTest::labeled_data_t::properties_t,
                  Kokkos::Execution::Impl::properties<Kokkos::Execution::Impl::Label<std::string_view>>
    >);

    //! Is labeled with @ref Kokkos::Execution::Impl::labeled.
    static_assert(!Kokkos::Execution::Impl::labeled<typename ParallelForDataTest::data_t>);
    static_assert(Kokkos::Execution::Impl::labeled<typename ParallelForDataTest::labeled_data_t>);

    return true;
}

static_assert(test_parallel_for_data_traits());

//! @test Check that @ref Kokkos::Execution::Impl::ParallelForData size depends on the given properties.
consteval bool test_parallel_for_data_size() {
    static_assert(sizeof(typename ParallelForDataTest::functor_t) == 1);
    static_assert(std::alignment_of_v<typename ParallelForDataTest::functor_t> == 1);

#if defined(KOKKOS_COMPILER_NVCC) && !defined(MDSPAN_IMPL_USE_ATTRIBUTE_NO_UNIQUE_ADDRESS)
    static_assert(sizeof(typename ParallelForDataTest::iter_space_t) == 12);
#else
    static_assert(sizeof(typename ParallelForDataTest::iter_space_t) == 8);
#endif
    static_assert(std::alignment_of_v<typename ParallelForDataTest::iter_space_t> == 4);

    static_assert(std::is_empty_v<typename ParallelForDataTest::functor_t>);
    static_assert(std::is_standard_layout_v<typename ParallelForDataTest::data_t>);

    static_assert(offsetof(typename ParallelForDataTest::data_t, functor) == 0);
    static_assert(offsetof(typename ParallelForDataTest::data_t, policy_or_iter_space) == 4);

#if defined(KOKKOS_COMPILER_NVCC) && !defined(MDSPAN_IMPL_USE_ATTRIBUTE_NO_UNIQUE_ADDRESS)
    static_assert(sizeof(typename ParallelForDataTest::data_t) == 16);
#else
    static_assert(sizeof(typename ParallelForDataTest::data_t) == 12);
#endif
    static_assert(sizeof(typename ParallelForDataTest::labeled_data_t) == 32);

    return true;
}

static_assert(test_parallel_for_data_size());

//! @test Check that the @c noexcept contract of @ref Kokkos::Execution::parallel_for is as expected.
consteval bool test_parallel_for_noexcept_contract() {
    using label_t = std::string;
    using policy_t = Kokkos::RangePolicy<TEST_EXECUTION_SPACE>;

    static_assert(noexcept(Kokkos::Execution::parallel_for(
        std::declval<label_t>(),
        std::declval<policy_t>(),
        std::declval<Tests::Utils::Functors::NoOp<false, false, false>>())));

    static_assert(!noexcept(Kokkos::Execution::parallel_for(
        std::declval<const label_t&>(),
        std::declval<policy_t>(),
        std::declval<Tests::Utils::Functors::NoOp<false, false, false>>())));

    static_assert(!noexcept(Kokkos::Execution::parallel_for(
        std::declval<const char*>(),
        std::declval<policy_t>(),
        std::declval<Tests::Utils::Functors::NoOp<false, false, false>>())));

    static_assert(!noexcept(Kokkos::Execution::parallel_for(
        std::declval<label_t>(),
        std::declval<policy_t>(),
        std::declval<Tests::Utils::Functors::NoOp<false, true, false>&>())));

    static_assert(!noexcept(Kokkos::Execution::parallel_for(
        std::declval<label_t>(),
        std::declval<policy_t>(),
        std::declval<Tests::Utils::Functors::NoOp<false, false, true>>())));

    static_assert(noexcept(
        stdexec::just()
        | Kokkos::Execution::parallel_for(
            std::declval<label_t>(),
            std::declval<policy_t>(),
            std::declval<Tests::Utils::Functors::NoOp<false, false, false>>())));

    static_assert(!noexcept(
        stdexec::just()
        | Kokkos::Execution::parallel_for(
            std::declval<const label_t&>(),
            std::declval<policy_t>(),
            std::declval<Tests::Utils::Functors::NoOp<false, false, false>>())));

    //! With @ref Kokkos::Execution::Impl::Label directly.
    using label_of_string_t = Kokkos::Execution::Impl::Label<std::string>;

    static_assert(noexcept(Kokkos::Execution::parallel_for(
        stdexec::just(),
        std::declval<policy_t>(),
        std::declval<Tests::Utils::Functors::NoOp<false, false, false>>(),
        std::declval<label_of_string_t>())));

    static_assert(!noexcept(Kokkos::Execution::parallel_for(
        stdexec::just(),
        std::declval<policy_t>(),
        std::declval<Tests::Utils::Functors::NoOp<false, false, false>>(),
        std::declval<const label_of_string_t&>())));

    return true;
}

static_assert(test_parallel_for_noexcept_contract());

//! @test Check how @ref Kokkos::Execution::parallel_for_t deals with the label.
consteval bool test_label_storage() {
    using functor_t = Tests::Utils::Functors::NoOp<false, false, false>;
    const auto clsr_literal = Kokkos::Execution::parallel_for("label", 42, functor_t{});
    const auto clsr_label = Kokkos::Execution::parallel_for(Kokkos::Execution::label("label"), 42, functor_t{});
    static_assert(std::same_as<
                  decltype(clsr_literal),
                  const stdexec::__closure<
                      Kokkos::Execution::parallel_for_t,
                      Kokkos::dims<1, int>,
                      functor_t,
                      Kokkos::Execution::Impl::Label<std::string>
                  >
    >);
    static_assert(std::same_as<
                  decltype(clsr_label),
                  const stdexec::__closure<
                      Kokkos::Execution::parallel_for_t,
                      Kokkos::dims<1, int>,
                      functor_t,
                      Kokkos::Execution::Impl::Label<std::string_view>
                  >
    >);

    return true;
}

static_assert(test_label_storage());

//! @test Check that @ref Kokkos::Execution::parallel_for_t accepts arbitrary properties.
consteval bool test_parallel_for_many_properties() {
    using functor_t = Tests::Utils::Functors::NoOp<false, false, false>;

    const auto clsr_props = Kokkos::Execution::parallel_for(
        stdexec::just(),
        Kokkos::dims<1, int>{42},
        functor_t{},
        Kokkos::Execution::Impl::Label<std::string>{"my label"},
        Utils::MyPropA{"sun"},
        Utils::MyPropB{3.14});

    static_assert(std::same_as<
                  decltype(clsr_props),
                  const Kokkos::Execution::Impl::ParallelForSender<
                      stdexec::__just_sender<>,
                      Kokkos::Execution::Impl::ParallelForData<
                          functor_t,
                          Kokkos::dims<1, int>,
                          Kokkos::Execution::Impl::Label<std::string>,
                          Utils::MyPropA,
                          Utils::MyPropB
                      >
                  >
    >);

    return true;
}

static_assert(test_parallel_for_many_properties());

//! @test Check decomposition of @ref Kokkos::Execution::Impl::ParallelForSender into the algorithm tag, data, and child sender.
consteval bool test_parallel_for_sndr_decomposition() {
    //! Parallel for sender.
    using label_t = std::string;
    using functor_t = Tests::Utils::Functors::NoOp<false, false, false>;
    using policy_t = Kokkos::RangePolicy<TEST_EXECUTION_SPACE>;
    using pfor_data_t = Kokkos::Execution::Impl::ParallelForData<functor_t, policy_t, label_t>;
    using pfor_sndr_t = Kokkos::Execution::Impl::ParallelForSender<Tests::Utils::just_sndr_t, pfor_data_t>;

    //! Is decomposable into the expected algorithm tag, data, and child sender.
    static_assert(stdexec::__sender_for<pfor_sndr_t, Kokkos::Execution::parallel_for_t>);

    static_assert(std::same_as<stdexec::__data_of<pfor_sndr_t>, pfor_data_t>);

    static_assert(stdexec::__nbr_children_of<pfor_sndr_t> == 1);
    static_assert(std::same_as<stdexec::__child_of<pfor_sndr_t>, Tests::Utils::just_sndr_t>);

    return true;
}

static_assert(test_parallel_for_sndr_decomposition());

//! @test Check @ref Kokkos::Execution::parallel_for closure object creation perfectly forwards the functor.
TEST(ParallelForTest, closure_object_creation_perfectly_forwards_functor) {
    using counter_t = Tests::Utils::Functors::Counter;

    const Kokkos::RangePolicy<TEST_EXECUTION_SPACE> policy(0, 1);
    counter_t counter;
    counter_t::reset();

    [[maybe_unused]]
    const auto closure_from_lvalue_functor = Kokkos::Execution::parallel_for("label", policy, counter);

    ASSERT_EQ(counter_t::copy_constructions, 1);
    ASSERT_EQ(counter_t::move_constructions, 0);

    [[maybe_unused]]
    const auto closure_from_xvalue_functor = Kokkos::Execution::parallel_for("label", policy, std::move(counter));

    ASSERT_EQ(counter_t::copy_constructions, 1);
    ASSERT_EQ(counter_t::move_constructions, 1);

    [[maybe_unused]]
    const auto closure_from_prvalue_functor = Kokkos::Execution::parallel_for("label", policy, counter_t{});

    ASSERT_EQ(counter_t::copy_constructions, 1);
    ASSERT_EQ(counter_t::move_constructions, 2);
}

} // namespace Tests
