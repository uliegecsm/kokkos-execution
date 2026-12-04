#ifndef KOKKOS_EXECUTION_MEMORY_ALLOCATION_HPP
#define KOKKOS_EXECUTION_MEMORY_ALLOCATION_HPP

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
PRAGMA_DIAGNOSTIC_IGNORED("-Wdeprecated-declarations")
PRAGMA_DIAGNOSTIC_IGNORED("-Wshadow")
#include "kokkos-execution/stdexec/P3955/enter_scope_sender.hpp"
PRAGMA_DIAGNOSTIC_POP

#include "Kokkos_Macros.hpp"
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#    include "Kokkos_Core.hpp"
#endif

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

//! Whether a value of type @p T is @c nothrow constructible from @p From, and can then be moved without throwing.
template <typename T, typename From>
concept nothrow_forwardable = std::is_nothrow_constructible_v<T, From> && std::is_nothrow_move_constructible_v<T>;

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
 * @todo The idea could be extended to a custom algorithm that, under @ref Kokkos::Execution::ExecutionSpaceContext,
 *       enqueues the allocation and deallocation operations on the underlying execution space instance, and that, under
 *       @ref Kokkos::Execution::GraphContext, uses memory nodes.
 */
template <typename ViewType, typename... Args>
struct memory_allocation {
    using view_t = ViewType;
    using mdspan_t = typename view_t::mdspan_type;
    using args_t = std::tuple<Args...>;
    using type = Kokkos::Execution::Impl::without_reference_counting_t<mdspan_t>;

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
    static_assert(Impl::is_reference_counted_accessor_v<typename mdspan_t::accessor_type>);

    template <typename... Ts>
    requires(std::is_constructible_v<Args, Ts> && ...)
    constexpr explicit memory_allocation(Ts&&... args) noexcept((std::is_nothrow_constructible_v<Args, Ts> && ...))
        : m_args(std::forward<Ts>(args)...) {
    }

    template <typename Self>
    constexpr experimental::execution::enter_scope_sender auto
        STDEXEC_EXPLICIT_THIS_BEGIN(operator())(this Self&& self, type* storage)
        //! Use @ref Impl::nothrow_forwardable because the @ref m_args are decay-copied into @c stdexec::just and then moved during sender composition.
        noexcept(Impl::nothrow_forwardable<args_t, stdexec::__copy_cvref_t<Self, args_t>>) {
        return stdexec::just(std::forward<Self>(self).m_args)
             | stdexec::then([storage](args_t&& args) noexcept(std::is_nothrow_constructible_v<view_t, Args&&...>) {
                   //! @todo Better understand what should happen if the allocation fails.
                   auto view = std::make_from_tuple<view_t>(std::move(args));
                   // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
                   type* const ptr = ::new (static_cast<void*>(storage))
                       type(view.template to_mdspan<typename type::accessor_type>());
                   return stdexec::just()
                        | stdexec::then(
                              [ptr, view = std::optional<view_t>{std::move(view)}]() mutable noexcept(
                                  std::is_nothrow_destructible_v<type>&& std::is_nothrow_destructible_v<view_t>) {
                                  ptr->~type();
                                  view.reset();
                              });
               });
    }
    STDEXEC_EXPLICIT_THIS_END(operator())

   private:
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

} // namespace Kokkos::Execution

#endif // KOKKOS_EXECUTION_MEMORY_ALLOCATION_HPP
