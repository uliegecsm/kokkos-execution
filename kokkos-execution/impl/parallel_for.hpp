#ifndef KOKKOS_EXECUTION_IMPL_PARALLEL_FOR_HPP
#define KOKKOS_EXECUTION_IMPL_PARALLEL_FOR_HPP

namespace Kokkos::Execution::Impl {

template <typename Functor, typename WorkTag, typename Index, typename Indices>
struct IsNothrowDispatchable;

template <typename Functor, typename WorkTag, typename Index, size_t... Is>
struct IsNothrowDispatchable<Functor, WorkTag, Index, std::index_sequence<Is...>> {
    template <size_t>
    using index_t = Index;

    //! @note @c Kokkos always invokes the functor call operator on a @c const& value.
    static constexpr bool value = [] {
        if constexpr (std::is_void_v<WorkTag>) {
            return std::is_nothrow_invocable_v<const Functor&, index_t<Is>...>;
        } else {
            return std::is_nothrow_invocable_v<const Functor&, const WorkTag&, index_t<Is>...>;
        }
    }();
};

/**
 * @brief Whether calling @p Functor, as dispatched over @p ExecPolicyOrIterSpace, is @c nothrow.
 *
 * @todo To be replaced by a @c nothrow check on the default implementation once
 *       https://github.com/uliegecsm/kokkos-execution/pull/394/changes is merged.
 */
template <typename Functor, execution_policy_or_iteration_space ExecPolicyOrIterSpace>
consteval bool is_nothrow_dispatchable() {
    if constexpr (Kokkos::ExecutionPolicy<ExecPolicyOrIterSpace>) {
        using work_tag_t = typename ExecPolicyOrIterSpace::work_tag;
        using member_t = typename ExecPolicyOrIterSpace::member_type;

        if constexpr (requires { ExecPolicyOrIterSpace::rank; }) {
            return IsNothrowDispatchable<
                Functor,
                work_tag_t,
                typename ExecPolicyOrIterSpace::index_type,
                std::make_index_sequence<ExecPolicyOrIterSpace::rank>
            >::value;
        } else {
            return IsNothrowDispatchable<Functor, work_tag_t, member_t, std::make_index_sequence<1>>::value;
        }
    } else {
        return IsNothrowDispatchable<
            Functor,
            void,
            index_type_for_t<ExecPolicyOrIterSpace>,
            std::make_index_sequence<1>
        >::value;
    }
}

} // namespace Kokkos::Execution::Impl

#endif // KOKKOS_EXECUTION_IMPL_PARALLEL_FOR_HPP
