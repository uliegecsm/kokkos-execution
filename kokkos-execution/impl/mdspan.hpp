#ifndef KOKKOS_EXECUTION_IMPL_MDSPAN_HPP
#define KOKKOS_EXECUTION_IMPL_MDSPAN_HPP

#include "Kokkos_Macros.hpp"
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
import kokkos.core_impl;
#else
#    include "Kokkos_Core.hpp"
#endif

namespace Kokkos::Execution::Impl {

/**
 * @name Determine if an accessor is reference-counted.
 *
 * It is inspired by
 * https://github.com/kokkos/kokkos/blob/2240ad9acf1b1aea75737cf54a393c3b8b68e5e7/core/src/View/MDSpan/Kokkos_MDSpan_Accessor.hpp#L389-L398,
 * which does not cover *e.g.* @c Kokkos::Impl::SpaceAwareAccessor.
 */
///@{
template <typename>
struct IsReferenceCountedAccessor : std::false_type { };

template <typename MemorySpace, typename NestedAccessor>
struct IsReferenceCountedAccessor<Kokkos::Impl::ReferenceCountedAccessor<MemorySpace, NestedAccessor>>
    : std::true_type { };

template <typename MemorySpace, typename NestedAccessor>
struct IsReferenceCountedAccessor<Kokkos::Impl::SpaceAwareAccessor<MemorySpace, NestedAccessor>>
    : public IsReferenceCountedAccessor<NestedAccessor> { };

template <typename T>
constexpr bool is_reference_counted_accessor_v = IsReferenceCountedAccessor<T>::value;
///@}

//! Purposefully undefined.
template <typename>
struct WithoutReferenceCountingAccessor;

template <typename ElementType>
struct WithoutReferenceCountingAccessor<Kokkos::default_accessor<ElementType>> {
    using type = Kokkos::default_accessor<ElementType>;
};

template <typename MemorySpace, typename NestedAccessor>
struct WithoutReferenceCountingAccessor<Kokkos::Impl::ReferenceCountedAccessor<MemorySpace, NestedAccessor>> {
    using type = NestedAccessor;
};

template <typename MemorySpace, typename NestedAccessor>
struct WithoutReferenceCountingAccessor<Kokkos::Impl::SpaceAwareAccessor<MemorySpace, NestedAccessor>> {
    using type =
        Kokkos::Impl::SpaceAwareAccessor<MemorySpace, typename WithoutReferenceCountingAccessor<NestedAccessor>::type>;
};

//! Remove the reference counting part of the type.
template <typename T>
using without_reference_counting_accessor_t = typename WithoutReferenceCountingAccessor<T>::type;

template <typename>
struct WithoutReferenceCounting;

template <typename ElementType, typename Extents, typename LayoutPolicy, typename AccessorPolicy>
struct WithoutReferenceCounting<Kokkos::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>> {
    using type =
        Kokkos::mdspan<ElementType, Extents, LayoutPolicy, without_reference_counting_accessor_t<AccessorPolicy>>;
};

template <typename T>
using without_reference_counting_t = typename WithoutReferenceCounting<T>::type;

} // namespace Kokkos::Execution::Impl

#endif // KOKKOS_EXECUTION_IMPL_MDSPAN_HPP
