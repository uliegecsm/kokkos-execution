#include "gtest/gtest.h"

#include "kokkos-execution/impl/attributes.hpp"

/**
 * @addtogroup unittests
 *
 * Attributes of @c Kokkos::Execution::Impl::ForwardingAttributes
 * --------------------------------------------------------------
 *
 * The error completions of an adaptor are those of its child plus its own ones. These tests check the rules used to
 * answer the queries about the error channel, with fake child senders such that every case is reachable:
 *
 * | Error completions        | Error domain            | Error scheduler                                  |
 * |--------------------------|-------------------------|--------------------------------------------------|
 * | none                     | not answered            | not answered                                     |
 * | own only                 | child value domain      | value scheduler                                  |
 * | child only               | child error domain      | value scheduler, if the child's errors are on it |
 * | child and own            | join of the two domains | value scheduler, if the child's errors are on it |
 *
 * The tests can be found in @ref tests/impl/test_attributes.cpp.
 */

namespace Tests::Impl {

struct DomainA : stdexec::default_domain { };

struct DomainB : stdexec::default_domain { };

struct Scheduler {
    using scheduler_concept = stdexec::scheduler_tag;

    struct Sender {
        using sender_concept = stdexec::sender_tag;
        using completion_signatures = stdexec::completion_signatures<stdexec::set_value_t()>;

        struct Attrs {
            constexpr auto
                query(stdexec::get_completion_scheduler_t<stdexec::set_value_t>) const noexcept -> Scheduler {
                return {};
            }
        };

        constexpr auto get_env() const noexcept -> Attrs {
            return {};
        }
    };

    constexpr auto schedule() const noexcept -> Sender {
        return {};
    }

    constexpr auto query(stdexec::get_completion_domain_t<stdexec::set_value_t>) const noexcept -> DomainA {
        return {};
    }

    friend bool operator==(const Scheduler &, const Scheduler &) noexcept = default;
};

/**
 * Child sender completing as described by @p Sigs.
 *
 * @tparam ErrorDomain Claimed domain of the error completions, or @c void to claim nothing.
 * @tparam OneScheduler Whether it declares, and answers, one scheduler for all completions.
 */
template <typename Sigs, typename ErrorDomain = void, bool OneScheduler = false>
struct Child {
    using sender_concept = stdexec::sender_tag;
    using completion_signatures = Sigs;

    struct Attrs {
        static constexpr bool __one_completion_scheduler = OneScheduler; // NOLINT(bugprone-reserved-identifier)

        constexpr auto query(stdexec::get_completion_domain_t<stdexec::set_value_t>) const noexcept -> DomainA {
            return {};
        }

        constexpr auto query(stdexec::get_completion_scheduler_t<stdexec::set_value_t>) const noexcept -> Scheduler {
            return {};
        }

        constexpr auto query(stdexec::get_completion_domain_t<stdexec::set_error_t>) const noexcept -> ErrorDomain
            requires(!std::is_void_v<ErrorDomain>)
        {
            return {};
        }

        constexpr auto query(stdexec::get_completion_scheduler_t<stdexec::set_error_t>) const noexcept -> Scheduler
            requires OneScheduler
        {
            return {};
        }
    };

    constexpr auto get_env() const noexcept -> Attrs {
        return {};
    }
};

using value_only = stdexec::completion_signatures<stdexec::set_value_t()>;
using value_and_error = stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(int)>;
using error_only = stdexec::completion_signatures<stdexec::set_error_t(int)>;

using no_own = stdexec::completion_signatures<>;
using own = stdexec::completion_signatures<stdexec::set_error_t(std::exception_ptr)>;

using error_domain_query = stdexec::get_completion_domain_t<stdexec::set_error_t>;
using error_scheduler_query = stdexec::get_completion_scheduler_t<stdexec::set_error_t>;

//! Check what is answered about the error channel. A @p Domain equal to @c void means "not answered".
template <typename ChildSndr, typename Own, typename Domain, bool HasScheduler>
consteval bool check() {
    using attrs_t = Kokkos::Execution::Impl::ForwardingAttributes<ChildSndr, Own>;

    if constexpr (std::is_void_v<Domain>) {
        static_assert(!stdexec::__queryable_with<attrs_t, error_domain_query, stdexec::env<> const &>);
    } else {
        static_assert(
            std::same_as<stdexec::__query_result_t<attrs_t, error_domain_query, stdexec::env<> const &>, Domain>);
    }
    static_assert(stdexec::__queryable_with<attrs_t, error_scheduler_query, stdexec::env<> const &> == HasScheduler);
    return true;
}

//! @test No error completion at all: nothing is answered.
static_assert(check<Child<value_only>, no_own, void, false>());

//! @test Own errors only: they happen where the child completes with values.
static_assert(check<Child<value_only>, own, DomainA, true>());

//! @test Own errors are not added if the child cannot complete with @c stdexec::set_value_t.
static_assert(check<Child<error_only, DomainB>, own, DomainB, false>());

//! @test Child errors only, on one scheduler.
static_assert(check<Child<value_and_error, DomainA, true>, no_own, DomainA, true>());

//! @test Child errors only, at an unknown place: the scheduler is not guessed.
static_assert(check<Child<value_and_error, DomainB>, no_own, DomainB, false>());

//! @test Child and own errors on one scheduler.
static_assert(check<Child<value_and_error, DomainA, true>, own, DomainA, true>());

//! @test Child and own errors in two domains: the domain is indeterminate, there is no scheduler.
static_assert(check<Child<value_and_error, DomainB>, own, stdexec::indeterminate_domain<DomainA, DomainB>, false>());

//! @test The adaptor itself declares one completion scheduler, such that it can be composed.
static_assert(Kokkos::Execution::Impl::ForwardingAttributes<Child<value_only>, own>::__one_completion_scheduler);

//! Because we need at least one discoverable runtime test per unit.
TEST(attributes, useless) {
}

} // namespace Tests::Impl
