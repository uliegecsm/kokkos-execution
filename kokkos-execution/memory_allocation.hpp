#ifndef KOKKOS_EXECUTION_MEMORY_ALLOCATION_HPP
#define KOKKOS_EXECUTION_MEMORY_ALLOCATION_HPP

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
#include "exec/completion_behavior.hpp"
#include "exec/enter_scope_sender.hpp"
PRAGMA_DIAGNOSTIC_POP

#include "Kokkos_Macros.hpp"
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#    include "Kokkos_Core.hpp"
#endif

#include "kokkos-execution/impl/immovable.hpp"
#include "kokkos-execution/impl/macros.hpp"
#include "kokkos-execution/impl/mdspan.hpp"

namespace Kokkos::Execution {

namespace Impl {

template <typename T>
constexpr bool is_allowable_memory_allocation_argument_v = []() {
    //! If it is a @c Kokkos::Impl::ViewCtorProp, it must not contain an execution space instance, nor a pointer.
    if constexpr (Kokkos::Impl::is_specialization_of_v<T, Kokkos::Impl::ViewCtorProp>) {
        if constexpr (T::has_execution_space)
            return false;
    }
    //! It must not be an execution space.
    return !Kokkos::ExecutionSpace<T>;
}();

template <typename T>
concept allowable_memory_allocation_argument = is_allowable_memory_allocation_argument_v<T>;

/**
 * @brief The enter scope sender and the exit scope sender of @ref Kokkos::Execution::memory_allocation.
 *
 * When the operation is started, @p Fn is called inline, such that the operation completes inline with what
 * @p Fn returned.
 */
template <std::move_constructible Fn>
requires std::invocable<Fn>
struct MemoryAllocationScopeSender {
    using sender_concept = stdexec::sender_tag;

    using result_t = std::invoke_result_t<Fn>;

    static constexpr bool is_nothrow_fn = std::is_nothrow_invocable_v<Fn>;

    template <stdexec::receiver Rcvr>
    struct OpState : public Impl::Immovable {
        using operation_state_concept = stdexec::operation_state_tag;

        void start() & noexcept {
            if constexpr (is_nothrow_fn) {
                complete();
            } else {
                try {
                    complete();
                } catch (...) {
                    stdexec::set_error(std::move(rcvr), std::current_exception());
                }
            }
        }

        void complete() noexcept(is_nothrow_fn) {
            if constexpr (std::is_void_v<result_t>) {
                std::move(fn)();
                stdexec::set_value(std::move(rcvr));
            } else {
                stdexec::set_value(std::move(rcvr), std::move(fn)());
            }
        }

        Fn fn;
        Rcvr rcvr;
    };

    struct Attributes {
        template <typename Tag>
        requires std::same_as<Tag, stdexec::set_value_t> || (!is_nothrow_fn && std::same_as<Tag, stdexec::set_error_t>)
        [[nodiscard]]
        constexpr auto query(exec::get_completion_behavior_t<Tag>) const noexcept {
            return exec::completion_behavior::inline_completion;
        }
    };

    template <stdexec::__decays_to<MemoryAllocationScopeSender> Self, typename... Env>
    static consteval auto get_completion_signatures() {
        using error_sig_t = std::conditional_t<
            is_nothrow_fn,
            stdexec::completion_signatures<>,
            stdexec::completion_signatures<stdexec::set_error_t(std::exception_ptr)>
        >;
        if constexpr (std::is_void_v<result_t>) {
            return stdexec::__concat_completion_signatures(
                stdexec::completion_signatures<stdexec::set_value_t()>{}, error_sig_t{});
        } else {
            return stdexec::__concat_completion_signatures(
                stdexec::completion_signatures<stdexec::set_value_t(result_t)>{}, error_sig_t{});
        }
    }

    template <stdexec::__decays_to<MemoryAllocationScopeSender> Self, stdexec::receiver Rcvr>
    [[nodiscard]]
    constexpr auto STDEXEC_EXPLICIT_THIS_BEGIN(connect)(this Self&& self, Rcvr rcvr)
        KOKKOS_EXECUTION_RETURNS_BRACED(OpState<Rcvr>, {}, std::forward<Self>(self).fn, std::move(rcvr))
    STDEXEC_EXPLICIT_THIS_END(connect)

    [[nodiscard]]
    constexpr auto get_env() const noexcept -> Attributes {
        return {};
    }

    Fn fn;
};

} // namespace Impl

/**
 * When entering the scope, allocates a @c Kokkos view of type @ref view_t.
 * When exiting the scope, deallocates it.
 *
 * While the data is managed by @ref view_t, when used with a @c exec::lifetime, the user receives
 * a @ref type (which is a @c std::mdspan). This is on purpose to avoid that users inadvertently copy the view,
 * which is reference counted, and thus fiddle with the @c exec::lifetime promise.
 *
 * For use cases that really require a @c Kokkos::View, the user can use `exec::sync_object<Kokkos::View<...>>` directly.
 *
 * See also @cite P3955R2.
 *
 * The allocation and initialization (if needed) have completed before the lambda is called.
 *
 * @note Both allocation and deallocation are host operations.
 *       If @ref Kokkos::Execution::memory_allocation had used @c stdexec::then or @c exec::just_from
 *       to implement its enter and exit scope senders, it would have led to invalid code because
 *       @ref Kokkos::Execution domains currently already customize @c stdexec::then to dispatch the
 *       operation to the device.
 *       Therefore, we use the dedicated @ref Kokkos::Execution::Impl::MemoryAllocationScopeSender
 *       instead of algorithms such as @c stdexec::then or @c stdexec::just_from.
 *
 * @todo The idea could be extended to a custom algorithm that, under @ref Kokkos::Execution::ExecutionSpaceContext,
 *       enqueues the allocation and deallocation operations on the underlying execution space instance, and that, under
 *       @ref Kokkos::Execution::GraphContext, uses memory nodes.
 */
template <typename ViewType, typename... Args>
struct memory_allocation {
    using view_t = ViewType;
    using mdspan_t = typename view_t::mdspan_type;
    using args_t = std::tuple<Args...>;

    //! @ref view_t is a @c Kokkos::View.
    static_assert(Kokkos::is_view_v<view_t>);

    //! The @ref m_args must not contain an execution space instance, which would be hard to make sense of semantically.
    static_assert((Impl::allowable_memory_allocation_argument<std::remove_cvref_t<Args>> && ...));

    //! @ref view_t is constructible from @ref m_args and a default-constructed @ref view_t is not allowable.
    static_assert(std::is_constructible_v<view_t, Args&&...>);
    static_assert(sizeof...(Args) > 0);

    /**
     * Constructing @ref view_t from @ref m_args leads to a reference-counted accessor, *i.e.* an allocation happens.
     * This check rejects any unmanaged @c Kokkos::View.
     */
    static_assert(Impl::is_instance_of<typename mdspan_t::data_handle_type, Kokkos::Impl::ReferenceCountedDataHandle>);

    //! The exposed type is **not** reference-counted.
    using type = Kokkos::Execution::Impl::without_reference_counting_t<mdspan_t>;

    template <typename... Ts>
    requires(std::is_constructible_v<Args, Ts> && ...)
    constexpr explicit memory_allocation(Ts&&... args)
        KOKKOS_EXECUTION_NOEXCEPT_INIT((m_args, args_t, {std::forward<Ts>(args)...})) {
    }

    template <typename Self>
    constexpr experimental::execution::enter_scope_sender auto
        STDEXEC_EXPLICIT_THIS_BEGIN(operator())(this Self&& self, type* storage)
        //! The @ref m_args are decay-copied into the sender and then moved during sender composition.
        noexcept(
            std::is_nothrow_constructible_v<args_t, stdexec::__copy_cvref_t<Self, args_t>>
            && std::is_nothrow_move_constructible_v<args_t>) {
        return Impl::MemoryAllocationScopeSender<EnterScope>{
            EnterScope{.storage = storage, .args = std::forward<Self>(self).m_args}
        };
    }
    STDEXEC_EXPLICIT_THIS_END(operator())

   private:
    //! Destroy @ref type and deallocate.
    struct ExitScope {
        type* ptr;
        std::optional<view_t> view;

        constexpr void
            operator()() && noexcept(std::is_nothrow_destructible_v<type> && std::is_nothrow_destructible_v<view_t>) {
            std::destroy_at(ptr);
            view.reset();
        }
    };

    //! Allocate and return the exit scope sender.
    struct EnterScope {
        type* storage;
        args_t args;

        constexpr auto operator()() && noexcept(std::is_nothrow_constructible_v<view_t, Args&&...>) {
            auto view = std::make_from_tuple<view_t>(std::move(args));
            type* const ptr = std::construct_at(storage, view.template to_mdspan<typename type::accessor_type>());
            return Impl::MemoryAllocationScopeSender<ExitScope>{
                ExitScope{.ptr = ptr, .view = {std::move(view)}}
            };
        }
    };

    args_t m_args;
};

template <typename... ViewArgs, typename... Args>
constexpr memory_allocation<Kokkos::View<ViewArgs...>, std::decay_t<Args>...>
    make_memory_allocation(Args&&... args) noexcept(std::is_nothrow_constructible_v<
                                                    memory_allocation<Kokkos::View<ViewArgs...>, std::decay_t<Args>...>,
                                                    Args&&...
    >) {
    return memory_allocation<Kokkos::View<ViewArgs...>, std::decay_t<Args>...>(std::forward<Args>(args)...);
}

template <typename ElementType, typename Extents, typename LayoutPolicy, typename AccessorPolicy>
KOKKOS_FUNCTION Kokkos::View<ElementType, Extents, LayoutPolicy, AccessorPolicy>
    as_view(const Kokkos::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>& buffer) {
    return Kokkos::View<ElementType, Extents, LayoutPolicy, AccessorPolicy>(buffer);
}

} // namespace Kokkos::Execution

#endif // KOKKOS_EXECUTION_MEMORY_ALLOCATION_HPP
