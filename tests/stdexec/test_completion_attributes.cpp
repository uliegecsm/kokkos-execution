#include "gtest/gtest.h"

#include "kokkos-execution/stdexec.hpp"

#include "stdexec/__detail/__receiver_ref.hpp"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
KOKKOS_EXECUTION_STDEXEC_PRAGMA_DIAGNOSTIC_IGNORED
#include "exec/fork_join.hpp"
PRAGMA_DIAGNOSTIC_POP

#include "kokkos-execution/impl/immovable.hpp"
#include "kokkos-execution/impl/schedulers.hpp"

#include "tests/utils/schedulers/basic_inline_scheduler.hpp"

/**
 * @addtogroup unittests
 *
 * Tests for @c stdexec completion attributes
 * ------------------------------------------
 *
 * This group of tests check the behavior of @c stdexec completion attributes.
 *
 * The tests can be found in @ref tests/stdexec/test_completion_attributes.cpp.
 */

namespace Tests {

template <stdexec::sender Sndr, typename Shape, typename Functor>
struct MyBulkSender;

//! A domain that implements @c stdexec::bulk itself.
struct MyDomain {
    template <typename Sndr, typename Env>
    requires stdexec::__sender_for<Sndr, stdexec::bulk_t>
    static auto transform_sender(stdexec::set_value_t, Sndr&& sndr, const Env&) {
        auto&& [tag, data, child] = std::forward<Sndr>(sndr);
        auto&& [policy, shape, functor] = stdexec::__forward_like<Sndr>(data);
        return MyBulkSender{stdexec::__forward_like<Sndr>(child), shape, stdexec::__forward_like<Sndr>(functor)};
    }
};

inline bool launch_fails = false;
inline int num_my_domain_bulk_launches = 0;

template <stdexec::sender Sndr, typename Shape, typename Functor>
struct MyBulkSender {
    static_assert(!std::is_reference_v<Sndr> && !std::is_reference_v<Shape> && !std::is_reference_v<Functor>);

    using sender_concept = stdexec::sender_tag;

    using completion_signatures =
        stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(std::exception_ptr)>;

    struct Attrs {
        //! See https://github.com/NVIDIA/stdexec/blob/e3ceb3e08071760940df18f9cec2483d48ab12fd/include/stdexec/__detail/__facade_resolve.hpp#L226-L239.
        static constexpr bool __one_completion_scheduler = true; // NOLINT(bugprone-reserved-identifier)

        template <stdexec::__one_of<stdexec::set_value_t, stdexec::set_error_t> Tag, typename... Env>
        constexpr auto query(stdexec::get_completion_scheduler_t<Tag>, const Env&...) const noexcept
            -> Tests::Utils::Schedulers::BasicInlineScheduler<MyDomain> {
            return {};
        }

        template <stdexec::__one_of<stdexec::set_value_t, stdexec::set_error_t> Tag, typename... Env>
        constexpr auto query(stdexec::get_completion_domain_t<Tag>, const Env&...) const noexcept -> MyDomain {
            return {};
        }
    };

    template <stdexec::receiver Rcvr>
    struct OpState : public Kokkos::Execution::Impl::Immovable {
        using operation_state_concept = stdexec::operation_state_tag;

        using rcvr_t = stdexec::__receiver_ref<OpState, stdexec::env_of_t<Rcvr>>;

        using inner_op_state_t = stdexec::connect_result_t<Sndr, rcvr_t>;

        constexpr explicit OpState(Sndr&& sndr, Shape&& shape_, Functor&& functor_, Rcvr rcvr_)
            : rcvr(std::move(rcvr_))
            , shape(std::move(shape_))
            , functor(std::move(functor_))
            , inner_op_state(stdexec::connect(std::move(sndr), rcvr_t{*this})) {
        }

        void set_value() && noexcept {
            ++num_my_domain_bulk_launches;

            try {
                if (launch_fails) {
                    throw std::runtime_error("launch failed");
                }
                for (Shape idx = 0; idx < shape; ++idx) {
                    functor(idx);
                }
            } catch (...) {
                stdexec::set_error(std::move(rcvr), std::current_exception());
                return;
            }
            stdexec::set_value(std::move(rcvr));
        }

        void start() & noexcept {
            inner_op_state.start();
        }

        [[nodiscard]]
        constexpr auto get_env() const noexcept -> stdexec::env_of_t<Rcvr> {
            return stdexec::get_env(rcvr);
        }

        Rcvr rcvr;
        Shape shape;
        Functor functor;
        inner_op_state_t inner_op_state;
    };

    constexpr auto get_env() const noexcept -> Attrs {
        static_assert(false, "This is never called.");
        return {};
    }

    template <stdexec::receiver Rcvr>
    constexpr auto connect(Rcvr rcvr) && -> OpState<Rcvr> {
        return OpState<Rcvr>(std::move(sndr), std::move(shape), std::move(functor), std::move(rcvr));
    }

    Sndr sndr;
    Shape shape;
    Functor functor;
};

/**
 * @test Querying the completion signatures of a sender with an environment returns the completion signatures
 *       of the transformed sender. However, querying other completion attributes of a sender with an environment
 *       returns the attributes of the uncustomized sender.
 */
consteval bool test_completion_attributes() {
    const auto sndr = stdexec::schedule(Tests::Utils::Schedulers::BasicInlineScheduler<MyDomain>{})
                    | stdexec::bulk(stdexec::par, 4, [](int) noexcept { });

    using sndr_t = std::remove_const_t<decltype(sndr)>;

    static_assert(!stdexec::dependent_sender<sndr_t>);

    //! Querying completion signatures of the transformed sender does not answer the same set as if querying the untransformed sender.
    static_assert(
        stdexec::get_completion_signatures<sndr_t>() == stdexec::completion_signatures<stdexec::set_value_t()>{});

    //! The transformed sender may complete with an error.
    static_assert(
        stdexec::get_completion_signatures<sndr_t, stdexec::env<>>()
        == stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(std::exception_ptr)>{});

    //! But the query for the error completion scheduler is not answered.
    static_assert(stdexec::__is_instance_of<stdexec::env_of_t<sndr_t>, stdexec::__facade::__attrs>);
    static_assert(!std::invocable<
                  stdexec::get_completion_scheduler_t<stdexec::set_error_t>,
                  stdexec::env_of_t<sndr_t>,
                  stdexec::env<>
    >);

    //! But the query for the error completion domain returns the default domain.
    static_assert(std::same_as<
                  stdexec::__detail::__completing_domain_t<stdexec::set_error_t, sndr_t, stdexec::env<>>,
                  stdexec::default_domain
    >);

    return true;
}

static_assert(test_completion_attributes());

//! @test The @c stdexec::let_error returned sender should be transformed by @ref MyDomain.
TEST(completion_attributes, let_error_returned_sender_starts_in_my_domain) {
    auto sndr = stdexec::schedule(Tests::Utils::Schedulers::BasicInlineScheduler<MyDomain>{})
              | stdexec::bulk(stdexec::par, 4, [](int) noexcept { })
              | stdexec::let_error([](auto&&) noexcept { // NOLINT(performance-move-const-arg)
                    //! @bug The returned sender should be transformed by the custom domain.
                    return stdexec::just() | stdexec::then([]() { launch_fails = false; })
                         | stdexec::bulk(stdexec::par, 1, [](int) noexcept { });
                });

    num_my_domain_bulk_launches = 0;
    launch_fails = true;

    stdexec::sync_wait(std::move(sndr)); // NOLINT(performance-move-const-arg)

    //! @bug This should be two.
    ASSERT_EQ(num_my_domain_bulk_launches, 1);
}

//! @test Similar to the preceding test, but using @c exec::fork_join.
TEST(completion_attributes, fork_join) {
    auto head = stdexec::schedule(Tests::Utils::Schedulers::BasicInlineScheduler<MyDomain>{})
              | stdexec::bulk(stdexec::par, 4, [](int) noexcept { });

    //! This query does not answer for the transformed sender.
    static_assert(!stdexec::__facade::__reports_one_completion_scheduler<stdexec::env_of_t<decltype(head)>>);

    // NOLINTNEXTLINE(performance-move-const-arg)
    auto sndr = std::move(head)
              | exec::fork_join(
                    stdexec::let_error([](auto&&) noexcept {
                        return stdexec::just();
                        /// @bug Replacing the previous line with this line doesn't compile because the domain is indeterminate.
                        /// @code{.cpp}
                        /// return stdexec::read_env(stdexec::get_start_scheduler) | stdexec::then([]<typename Schd>(Schd) noexcept {
                        ///            static_assert(std::same_as<Schd, Tests::Utils::Schedulers::BasicInlineScheduler<MyDomain>>);
                        ///        });
                        /// @endcode
                    }),
                    stdexec::let_error([](auto&&) noexcept { return stdexec::just(); }));

    const auto result = stdexec::sync_wait(std::move(sndr)); // NOLINT(performance-move-const-arg)
    ASSERT_TRUE(result.has_value());
}

} // namespace Tests
