#ifndef KOKKOS_EXECUTION_MEMORY_ALLOCATION_HPP
#define KOKKOS_EXECUTION_MEMORY_ALLOCATION_HPP

#include <sys/mman.h>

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

#include "kokkos-execution/impl/macros.hpp"
#include "kokkos-execution/impl/mdspan.hpp"
#include "kokkos-execution/impl/pack.hpp"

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
        //! The @ref m_args are decay-copied into @c stdexec::just and then moved during sender composition.
        noexcept(
            std::is_nothrow_constructible_v<args_t, stdexec::__copy_cvref_t<Self, args_t>>
            && std::is_nothrow_move_constructible_v<args_t>) {
        return stdexec::just(std::forward<Self>(self).m_args)
             | stdexec::then([storage](args_t&& args) noexcept(std::is_nothrow_constructible_v<view_t, Args&&...>) {
                   //! @todo Better understand what should happen if the allocation fails.
                   auto view = std::make_from_tuple<view_t>(std::move(args));
                   type* const ptr =
                       std::construct_at(storage, view.template to_mdspan<typename type::accessor_type>());
                   return stdexec::just()
                        | stdexec::then(
                              [ptr, view = std::optional<view_t>{std::move(view)}]() mutable noexcept(
                                  std::is_nothrow_destructible_v<type>&& std::is_nothrow_destructible_v<view_t>) {
                                  std::destroy_at(ptr);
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

namespace Impl {

template <typename MappingType, typename ValueType, typename... Args>
struct GetMappingFrom;

template <typename MappingType, typename ValueType, typename... Args>
requires((sizeof...(Args) > 0) && Impl::is_instance_of<Impl::pack_element_t<0, Args...>, Kokkos::Impl::ViewCtorProp>)
struct GetMappingFrom<MappingType, ValueType, Args...> {
    auto operator()(Args&&... args) const {
        return Kokkos::Impl::mapping_from_ctor_and_sizes<MappingType, sizeof(ValueType)>(std::forward<Args>(args)...);
    }
};

template <typename MappingType, typename ValueType, typename... Args>
requires((sizeof...(Args) > 0) && !Impl::is_instance_of<Impl::pack_element_t<0, Args...>, Kokkos::Impl::ViewCtorProp>)
struct GetMappingFrom<MappingType, ValueType, Args...> {
    auto operator()(Args&&... args) const {
        return Kokkos::Impl::mapping_from_ctor_and_sizes<MappingType, sizeof(ValueType)>(
            Kokkos::view_alloc(), std::forward<Args>(args)...);
    }
};

template <typename MappingType, typename ValueType>
struct GetMappingFrom<MappingType, ValueType> {
    auto operator()() const -> MappingType {
        return {};
    }
};

//! @todo Improve this helper so that it properly manages its reservation in a RAII manner (to avoid leaks).
template <typename ViewType, typename... Args>
struct Buffer {
    using view_t = ViewType;
    using mdspan_t = typename view_t::mdspan_type;
    using args_t = std::tuple<Args...>;

    //! @ref view_t is a @c Kokkos::View.
    static_assert(Kokkos::is_view_v<view_t>);

    //! The @ref m_args must not contain an execution space instance, which would be hard to make sense of semantically.
    static_assert((Impl::allowable_memory_allocation_argument<std::remove_cvref_t<Args>> && ...));

    //! @ref view_t is constructible from @ref m_args.
    static_assert(std::is_constructible_v<view_t, Args&&...>);

    /**
     * Constructing @ref view_t from @ref m_args leads to a reference-counted accessor, *i.e.* an allocation happens.
     * This check rejects any unmanaged @c Kokkos::View.
     */
    static_assert(Impl::is_instance_of<typename mdspan_t::data_handle_type, Kokkos::Impl::ReferenceCountedDataHandle>);

    //! The exposed type is **not** reference-counted.
    using type = Kokkos::Execution::Impl::without_reference_counting_t<mdspan_t>;

    /**
     * @todo For now, the allocation assumes a trivialy constructible/destructible type.
     *       Otherwise, it would require mimicking the whole @c Kokkos::View allocation mechanism.
     */
    static_assert(std::is_trivially_constructible_v<typename ViewType::value_type>);
    static_assert(std::is_trivially_destructible_v<typename ViewType::value_type>);

    template <typename... Ts>
    requires(std::is_constructible_v<Args, Ts> && ...)
    constexpr explicit Buffer(Ts&&... args)
        KOKKOS_EXECUTION_NOEXCEPT_INIT((m_args, args_t, {std::forward<Ts>(args)...})) {
    }

    //! Reserve a virtual address of the right size.
    void reserve() {
        KOKKOS_ASSERT(!mdspan.has_value());

        //! Construct the mapping with the received arguments.
        const auto mapping = std::apply(
            []<typename... Ts>(Ts&&... args) {
                return GetMappingFrom<typename mdspan_t::mapping_type, typename mdspan_t::value_type, Args...>{}(
                    std::forward<Ts>(args)...);
            },
            std::move(m_args));

        //! From the mapping, retrieve the layout.
        auto layout =
            Kokkos::Impl::array_layout_from_mapping<typename ViewType::array_layout, typename ViewType::mdspan_type>(
                mapping);

        //! From the layout, retrieve the number of bytes to reserve.
        num_bytes = ViewType::required_allocation_size(layout);

        void* const ptr = ::mmap(nullptr, num_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) {
            throw std::bad_alloc();
        }

        //! @todo Probably broken under @c Kokkos::AllowPadding.
        mdspan =
            type{typename type::data_handle_type{static_cast<typename ViewType::value_type*>(ptr)}, mapping.extents()};
    }

    //! Commit the reservation.
    void commit() const {
        KOKKOS_ASSERT(mdspan.has_value());

        [[maybe_unused]]
        int const code = ::mprotect(mdspan->data_handle(), num_bytes, PROT_READ | PROT_WRITE);
        assert(code == 0);
    }

    //! Decommit the reservation.
    void decommit() const {
        KOKKOS_ASSERT(mdspan.has_value());

        [[maybe_unused]]
        int const code = ::mprotect(mdspan->data_handle(), num_bytes, PROT_NONE);
        assert(code == 0);
        ::madvise(mdspan->data_handle(), num_bytes, MADV_DONTNEED);
    }

    //! Release the virtual address.
    void release() {
        KOKKOS_ASSERT(mdspan.has_value());

        ::munmap(mdspan->data_handle(), num_bytes);
        mdspan.reset();
    }

    template <typename Self>
    [[nodiscard]]
    auto STDEXEC_EXPLICIT_THIS_BEGIN(get)(this Self&& self) -> stdexec::__copy_cvref_t<Self, type> {
        KOKKOS_ASSERT(self.mdspan.has_value());
        return self.mdspan.value();
    }
    STDEXEC_EXPLICIT_THIS_END(get)

   private:
    args_t m_args;
    std::size_t num_bytes = 0;
    std::optional<type> mdspan = std::nullopt;
};

/**
 * @todo Customize @ref WithBuffersSender for @ref Kokkos::Execution::ExecutionSpaceContext
 *       and @ref Kokkos::Execution::GraphContext, so that the memory reservation/commit/release
 *       can be enqueued or included in the underlying @c Kokkos::Experimental::Graph.
 */
template <stdexec::sender Sndr, typename Factory, typename... Buffers>
struct WithBuffersSender {
    using sender_concept = stdexec::sender_tag;

    Sndr sndr;
    Factory factory;
    stdexec::__tuple<Buffers...> buffers;

    //! @todo Rework all the value categories.
    static auto compose(WithBuffersSender&& self) {
        return stdexec::__apply(
            [&](Buffers&... buffers) {
                (buffers.reserve(), ...);

                auto body = std::move(self.factory)(buffers.get()...)(std::move(self.sndr));

                auto scope = stdexec::just() | stdexec::then([storage = self.buffers]() mutable {
                                 stdexec::__apply([](auto&... tmp) { ((tmp.commit()), ...); }, storage);
                                 return stdexec::just() | stdexec::then([storage = storage] mutable noexcept {
                                            stdexec::__apply(
                                                [](auto&... tmp) {
                                                    ((tmp.decommit()), ...);
                                                    ((tmp.release()), ...);
                                                },
                                                storage);
                                        });
                             });

                //! @todo @c exec::within should be customized by @ref Kokkos::Execution to avoid unnecessary synchronization.
                return ::exec::within(std::move(scope), std::move(body));
            },
            self.buffers);
    }

    using composed_t = decltype(compose(std::declval<WithBuffersSender&&>()));

    template <class Self, class... Env>
    static consteval auto get_completion_signatures() {
        return stdexec::get_completion_signatures<composed_t, Env...>();
    }

    // within advertises no attributes: assume that the closure stays where pred completes.
    auto get_env() const noexcept {
        return stdexec::__fwd_env(stdexec::get_env(sndr));
    }

    //! @todo Make it a @c self to allow @c const @c lvalue connect.
    template <stdexec::receiver Rcvr>
    auto connect(Rcvr rcvr) && {
        return stdexec::connect(compose(std::move(*this)), std::move(rcvr));
    }
};

template <class Factory, class... Specs>
struct WithBuffersClosure : stdexec::sender_adaptor_closure<WithBuffersClosure<Factory, Specs...>> {
    Factory factory;
    stdexec::__tuple<Specs...> specs;

    WithBuffersClosure(Factory f, Specs... s)
        : factory(std::move(f))
        , specs(std::move(s)...) {
    }

    template <stdexec::sender Pred>
    auto operator()(Pred pred) && {
        return WithBuffersSender<Pred, Factory, Specs...>{std::move(pred), std::move(factory), std::move(specs)};
    }
};

} // namespace Impl

//! @todo Proper @c noexcept.
template <typename... ViewArgs, typename... Args>
[[nodiscard]]
auto buffer(Args&&... args) -> Impl::Buffer<Kokkos::View<ViewArgs...>, Args...> {
    return Impl::Buffer<Kokkos::View<ViewArgs...>, Args...>(std::forward<Args>(args)...);
}

//! @todo Proper @c noexcept.
template <typename Factory, typename... Buffers>
[[nodiscard]]
auto with_buffers(Factory&& factory, Buffers&&... buffers) {
    return Impl::WithBuffersClosure<Factory, Buffers...>{
        std::forward<Factory>(factory), std::forward<Buffers>(buffers)...};
}

} // namespace Kokkos::Execution

#endif // KOKKOS_EXECUTION_MEMORY_ALLOCATION_HPP
