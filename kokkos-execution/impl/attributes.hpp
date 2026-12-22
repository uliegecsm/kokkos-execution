#ifndef KOKKOS_EXECUTION_IMPL_ATTRIBUTES_HPP
#define KOKKOS_EXECUTION_IMPL_ATTRIBUTES_HPP

#include "kokkos-execution/stdexec.hpp"

namespace Kokkos::Execution::Impl {

template <stdexec::sender Sndr, typename Own = stdexec::completion_signatures<>>
struct ForwardingAttributes;

//! Whether @p Sndr can complete with @p Tag. It is @c false if @p Sndr cannot tell in @p Env.
template <typename Tag, typename Sndr, typename... Env>
consteval bool can_complete_with() {
    if constexpr (stdexec::sender_in<Sndr, Env...>) {
        return stdexec::completion_signatures_of_t<Sndr, Env...>{}.__count(Tag{}) > 0;
    } else {
        return false;
    }
}

/**
 * @brief Filter queries on a sender to allow forwarding queries only, and derive the attributes of the error channel.
 *
 * The error completions of an adaptor are those of its child @p Sndr, plus its own ones, described by @p Own:
 *  * either completion signatures, added where the child completes with @c stdexec::set_value_t;
 *  * or the sender whose operation the adaptor runs.
 *
 * As in @c stdexec::__facade, a query on the error channel is answered only if the channel has completions, the domain
 * is the join of the domains of these completions, and the scheduler is reported only if they all happen on the same one.
 *
 * See also:
 *  * https://github.com/NVIDIA/stdexec/blob/5076be2b35de2e78330201b888d82c81b8cb428b/include/nvexec/stream/common.cuh#L455
 *  * https://github.com/NVIDIA/stdexec/blob/5076be2b35de2e78330201b888d82c81b8cb428b/include/stdexec/__detail/__on.hpp#L97
 *  * https://github.com/NVIDIA/stdexec/blob/722c7859/include/stdexec/__detail/__facade_attrs.hpp
 */
template <stdexec::sender Sndr, typename Own>
struct ForwardingAttributes {
    using child_env_t = std::remove_cvref_t<stdexec::env_of_t<Sndr>>;

    /**
     * @brief All the completion schedulers reported here are the same one, see @c stdexec::__facade::__ctx.
     *
     * It is required for algorithms that start work on several completions of their child, such as @c exec::fork_join.
     * The error scheduler is only reported when it is the value one, but the stopped one is forwarded from the child.
     */
    static constexpr bool __one_completion_scheduler = // NOLINT(bugprone-reserved-identifier)
        stdexec::__facade::__reports_one_completion_scheduler<child_env_t>
        || !std::invocable<stdexec::get_completion_scheduler_t<stdexec::set_stopped_t>, stdexec::env_of_t<Sndr>>;

    template <typename Query>
    static constexpr bool is_error_completion_query_v =
        std::same_as<Query, stdexec::get_completion_domain_t<stdexec::set_error_t>>
        || std::same_as<Query, stdexec::get_completion_scheduler_t<stdexec::set_error_t>>;

    template <stdexec::__forwarding_query Query, typename... Args>
    requires(!is_error_completion_query_v<Query>) && stdexec::__queryable_with<stdexec::env_of_t<Sndr>, Query, Args...>
    [[nodiscard]]
    constexpr auto query(Query, Args &&...args) const
        noexcept(stdexec::__nothrow_queryable_with<stdexec::env_of_t<Sndr>, Query, Args...>)
            -> stdexec::__query_result_t<stdexec::env_of_t<Sndr>, Query, Args...> {
        return stdexec::__query<Query>()(stdexec::get_env(sndr), std::forward<Args>(args)...);
    }

    template <typename... Env>
    static consteval bool has_child_errors() {
        return can_complete_with<stdexec::set_error_t, Sndr, Env...>();
    }

    template <typename... Env>
    static consteval bool has_own_errors() {
        if constexpr (stdexec::sender<Own>) {
            return can_complete_with<stdexec::set_error_t, Own, Env...>();
        } else {
            return Own{}.__count(stdexec::set_error) > 0 && can_complete_with<stdexec::set_value_t, Sndr, Env...>();
        }
    }

    //! Domain of the @p Tag completions of @p Source, as a @c stdexec::__mtype.
    template <typename Tag, typename Source, typename... Env>
    static consteval auto domain_of() {
        using query_t = stdexec::get_completion_domain_t<Tag>;
        if constexpr (std::invocable<query_t, stdexec::env_of_t<Source>, Env const &...>) {
            return stdexec::__mtype<
                std::remove_cvref_t<std::invoke_result_t<query_t, stdexec::env_of_t<Source>, Env const &...>>
            >{};
        } else {
            return stdexec::__mtype<void>{};
        }
    }

    //! Join of the domains of the error completions, or @c void if there are none or one of them is unknown.
    template <typename... Env>
    static consteval auto error_domain() {
        constexpr bool child = has_child_errors<Env...>();
        constexpr bool own = has_own_errors<Env...>();

        const auto join = []<typename... Domains>(stdexec::__mtype<Domains>... domains) {
            if constexpr (sizeof...(Domains) == 0 || (std::is_void_v<Domains> || ...)) {
                return stdexec::__mtype<void>{};
            } else {
                return stdexec::__facade::__join_domains(domains...);
            }
        };
        const auto own_domain = [] {
            if constexpr (stdexec::sender<Own>) {
                return domain_of<stdexec::set_error_t, Own, Env...>();
            } else {
                return domain_of<stdexec::set_value_t, Sndr, Env...>();
            }
        };

        if constexpr (child && own) {
            return join(domain_of<stdexec::set_error_t, Sndr, Env...>(), own_domain());
        } else if constexpr (child) {
            return join(domain_of<stdexec::set_error_t, Sndr, Env...>());
        } else if constexpr (own) {
            return join(own_domain());
        } else {
            return stdexec::__mtype<void>{};
        }
    }

    template <typename... Env>
    using error_domain_t = typename decltype(error_domain<Env...>())::__t;

    template <typename... Env>
    requires(sizeof...(Env) <= 1) && (!std::is_void_v<error_domain_t<Env...>>)
    [[nodiscard]]
    constexpr auto query(stdexec::get_completion_domain_t<stdexec::set_error_t>, Env const &...) const noexcept
        -> error_domain_t<Env...> {
        return {};
    }

    /**
     * @brief Whether the error completions of @p Sndr happen on its value completion scheduler.
     *
     * Either its attributes declare that they report one completion scheduler, or they are derived by
     * @c stdexec::__facade, which knows the expression naming the scheduler of each channel.
     */
    template <typename... Env>
    static consteval bool child_errors_on_value_scheduler() {
        using error_query_t = stdexec::get_completion_scheduler_t<stdexec::set_error_t>;
        if constexpr (!std::invocable<error_query_t, stdexec::env_of_t<Sndr>, Env const &...>) {
            return false;
        } else if constexpr (stdexec::__facade::__reports_one_completion_scheduler<child_env_t>) {
            return true;
        } else if constexpr (requires { child_env_t::template __scheduler<stdexec::set_error_t, Env...>(); }) {
            return stdexec::__facade::__same(
                child_env_t::template __scheduler<stdexec::set_error_t, Env...>(),
                child_env_t::template __scheduler<stdexec::set_value_t, Env...>());
        } else {
            return false;
        }
    }

    //! Whether there are error completions and they all happen on the value completion scheduler.
    template <typename... Env>
    static consteval bool errors_on_value_scheduler() {
        constexpr bool child = has_child_errors<Env...>();
        constexpr bool own = has_own_errors<Env...>();

        if constexpr (!child && !own) {
            return false;
        } else {
            if constexpr (child) {
                if constexpr (!child_errors_on_value_scheduler<Env...>()) {
                    return false;
                }
            }
            //! The operation of @p Own must not leave the domain of the child's value completions.
            if constexpr (own && stdexec::sender<Own>) {
                using own_domain_t = typename decltype(domain_of<stdexec::set_error_t, Own, Env...>())::__t;
                using value_domain_t = typename decltype(domain_of<stdexec::set_value_t, Sndr, Env...>())::__t;
                return std::same_as<own_domain_t, value_domain_t>;
            } else {
                return true;
            }
        }
    }

    template <typename... Env>
    requires(sizeof...(Env) <= 1) && (errors_on_value_scheduler<Env...>())
         && std::invocable<
                stdexec::get_completion_scheduler_t<stdexec::set_value_t>,
                stdexec::env_of_t<Sndr>,
                Env const &...
         >
    [[nodiscard]]
    constexpr auto query(stdexec::get_completion_scheduler_t<stdexec::set_error_t>, Env const &...env) const noexcept {
        return stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(sndr), env...);
    }

    Sndr const &sndr; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
};

// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define KOKKOS_EXECUTION_IMPL_FORWARDING_ATTRIBUTES_GET_ENV(_type_, _obj_, ...)                                        \
    [[nodiscard]]                                                                                                      \
    constexpr auto get_env() const noexcept                                                                            \
        -> Kokkos::Execution::Impl::ForwardingAttributes<_type_ __VA_OPT__(, ) __VA_ARGS__> {                          \
        return {_obj_};                                                                                                \
    }

} // namespace Kokkos::Execution::Impl

#endif // KOKKOS_EXECUTION_IMPL_ATTRIBUTES_HPP
