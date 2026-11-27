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

//! Purposefully undefined.
template <typename>
struct WithoutReferenceCountingAccessor;

template <typename MemorySpace, typename NestedAccessor>
struct WithoutReferenceCountingAccessor<
    Kokkos::Impl::SpaceAwareAccessor<MemorySpace, Kokkos::Impl::ReferenceCountedAccessor<MemorySpace, NestedAccessor>>
> {
    using type = Kokkos::Impl::SpaceAwareAccessor<MemorySpace, NestedAccessor>;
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
