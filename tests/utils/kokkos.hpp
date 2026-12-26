#ifndef KOKKOS_EXECUTION_TESTS_UTILS_KOKKOS_HPP
#define KOKKOS_EXECUTION_TESTS_UTILS_KOKKOS_HPP

#include <bit>
#include <concepts>
#include <iostream>
#include <string_view>

#include "Kokkos_Macros.hpp"
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#    include "Kokkos_Core.hpp"
#endif

namespace Tests::Utils {

template <Kokkos::ExecutionSpace Exec, Kokkos::ExecutionSpace OtherExec>
bool are_same_instances(const Exec& exec, const OtherExec& other_exec) {
    if constexpr (std::same_as<Exec, OtherExec>) {
        return exec == other_exec;
    } else {
        return false;
    }
}

template <Kokkos::ExecutionSpace Exec>
constexpr bool on_device() {
#if defined(KOKKOS_ENABLE_CUDA)
    return std::same_as<Exec, Kokkos::Cuda>;
#elif defined(KOKKOS_ENABLE_HIP)
    return std::same_as<Exec, Kokkos::HIP>;
#elif defined(KOKKOS_ENABLE_SYCL)
    return std::same_as<Exec, Kokkos::SYCL>;
#else
    return false;
#endif
}

template <Kokkos::ExecutionSpace Exec>
void show_exec_space_id(const Exec& exec, std::string_view label = "", std::ostream& out = std::cout) {
    out << "Execution space instance " << label << " has device ID " << Kokkos::Tools::Experimental::device_id(exec)
        << '.' << std::endl;
}

//! Get a @c std::span from a rank-one @c Kokkos::View.
template <typename ViewType>
requires(ViewType::rank() == 1)
auto span_from(const ViewType& view) noexcept {
    return std::span{view.data(), view.size()};
}

//! Choose a team size, based on the concurrency.
template <Kokkos::ExecutionSpace Exec, std::unsigned_integral T>
constexpr std::tuple<T, T> pick_team_size(const Exec& exec, const T size) noexcept {
    static_assert(std::same_as<decltype(exec.concurrency()), int>);

    /**
     * @c Kokkos hardcodes a maximum team size of 1 on @c HPX.
     * See also https://github.com/kokkos/kokkos/blob/1c6efc105c2366a95fa3d0012b38bbf4c03aecd5/core/src/HPX/Kokkos_HPX.hpp#L742-L747.
     */
#if defined(KOKKOS_ENABLE_HPX)
    if constexpr (std::same_as<Exec, Kokkos::Experimental::HPX>) {
        return {size, T{1}};
    }
#endif

    //! Every positive @c int must be representable in @c T.
    static_assert(std::numeric_limits<T>::max() >= std::numeric_limits<int>::max());

    KOKKOS_EXPECTS(size > 0);
    KOKKOS_EXPECTS(std::has_single_bit(size));

    if (size == 1)
        return {T{1}, T{1}};

    const int concurrency = exec.concurrency();
    KOKKOS_EXPECTS(concurrency > 0);

    const T capped = std::min(static_cast<T>(concurrency), size / 2);
    const T team_size = std::bit_floor(capped);

    KOKKOS_ENSURES(team_size > 0);

    // NOLINTNEXTLINE(clang-analyzer-core.DivideZero)
    return {size / team_size, team_size};
}

} // namespace Tests::Utils

#endif // KOKKOS_EXECUTION_TESTS_UTILS_KOKKOS_HPP
