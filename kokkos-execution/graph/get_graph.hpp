#ifndef KOKKOS_EXECUTION_GRAPH_GET_GRAPH_HPP
#define KOKKOS_EXECUTION_GRAPH_GET_GRAPH_HPP

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/graph/get_node.hpp"
#include "kokkos-execution/impl/pack.hpp"
#include "kokkos-execution/impl/queryable.hpp"
#include "kokkos-execution/impl/type_traits.hpp"

namespace Kokkos::Execution::GraphImpl {

/**
 * Query an object for its graph.
 *
 * See also https://github.com/NVIDIA/cccl/blob/6e592beda9c50aeb3cc62dd1036d509f540ccbe7/libcudacxx/include/cuda/__stream/get_stream.h.
 */
struct get_graph_t : public stdexec::__query<get_graph_t> { };

inline constexpr get_graph_t get_graph{};

//! Inspired by https://github.com/NVIDIA/stdexec/blob/8c5eedd0fcf9a8ebcdb75d988f72f88efcf64a37/include/stdexec/__detail/__completion_behavior.hpp#L33.
struct GraphComposition {
    //! Attach to the existing graph of the predecessor.
    struct Attach { };

    //! Create a new graph and attach after the root node.
    struct Create { };

    //! Index of the first of @p Queryables that is queryable with @ref get_node_t.
    template <typename... Queryables>
    static constexpr std::size_t node_source_index_v =
        Impl::find_first_index_v<Impl::queryable_for<get_node_t>::type, Queryables...>;

    //! Use the @ref Attach policy if any @p Queryables is queryable with @ref get_node_t.
    template <typename... Queryables>
    using policy_t = std::conditional_t<(node_source_index_v<Queryables...> < sizeof...(Queryables)), Attach, Create>;

    template <typename...>
    struct node_helper_t;

    template <typename Exec, typename... Queryables>
    requires std::same_as<policy_t<Queryables...>, Create>
    struct node_helper_t<Exec, Queryables...> {
        using type = typename Kokkos::Experimental::Graph<Exec>::root_t;
    };

    template <typename Exec, typename... Queryables>
    requires std::same_as<policy_t<Queryables...>, Attach>
    struct node_helper_t<Exec, Queryables...> {
        using type = stdexec::__query_result_t<
            Impl::pack_element_t<node_source_index_v<Queryables...>, Queryables...>,
            get_node_t
        >;
    };

    /**
     * If @ref policy_t is @ref Create, it is set to the type of the root node.
     * Otherwise, it is set as the first valid @ref get_node_t query result in the @p Queryables.
     */
    template <typename Exec, typename... Queryables>
    using node_t = typename node_helper_t<Exec, Queryables...>::type;

    //! Query the first of @p queryables that is queryable with @ref get_node_t.
    template <typename... Queryables>
    requires std::same_as<policy_t<Queryables...>, Attach>
    [[nodiscard]]
    static constexpr auto node_of(const Queryables&... queryables) noexcept -> decltype(auto) {
        return Impl::get<node_source_index_v<Queryables...>>(queryables...).query(get_node);
    }
};

} // namespace Kokkos::Execution::GraphImpl

#endif // KOKKOS_EXECUTION_GRAPH_GET_GRAPH_HPP
