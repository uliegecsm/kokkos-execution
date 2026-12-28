#ifndef KOKKOS_EXECUTION_EXAMPLES_CG_CG_HPP
#define KOKKOS_EXECUTION_EXAMPLES_CG_CG_HPP

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
KOKKOS_EXECUTION_STDEXEC_PRAGMA_DIAGNOSTIC_IGNORED
PRAGMA_DIAGNOSTIC_IGNORED("-Wdeprecated-declarations")
#include "exec/fork_join.hpp"
#include "exec/lifetime.hpp"
#include "exec/repeat_until.hpp"
PRAGMA_DIAGNOSTIC_POP

#include "Kokkos_Macros.hpp"
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#    include "Kokkos_Core.hpp"
#endif

#include "kokkos-execution/memory_allocation.hpp"

#include "linalg.hpp"

namespace Examples::CG {

template <typename MagnitudeType>
struct SolverSummary {
    using magnitude_t = MagnitudeType;

    size_t iter_count;
    magnitude_t res_norm_sq;
};

template <typename MatrixType, typename RhsViewType, typename SolViewType, typename MagnitudeType>
stdexec::sender auto
    cg(stdexec::scheduler auto schd,
       MatrixType mat,  // NOLINT(performance-unnecessary-value-param)
       RhsViewType rhs, // NOLINT(performance-unnecessary-value-param)
       SolViewType sol, // NOLINT(performance-unnecessary-value-param)
       MagnitudeType tol,
       size_t max_iter = Kokkos::finite_max_v<size_t>) {
    using execution_space = typename RhsViewType::execution_space;
    using scalar_t = typename RhsViewType::non_const_value_type;

    using vector_t = Kokkos::View<scalar_t*, execution_space, Kokkos::MemoryUnmanaged>;
    using scalars_t = Kokkos::View<scalar_t[6], Kokkos::SharedHostPinnedSpace, Kokkos::MemoryUnmanaged>;
    using count_t = Kokkos::View<size_t, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;

    // clang-format off
    return exec::lifetime(
        [=](const vector_t& res, const vector_t& dir, const vector_t& mat_dir, const scalars_t& scalars, const count_t& iter_count) {
            const auto res_res = Kokkos::subview(scalars, 0);
            const auto dir_mat_dir = Kokkos::subview(scalars, 1);
            const auto alpha = Kokkos::subview(scalars, 2);
            const auto alpha_neg = Kokkos::subview(scalars, 3);
            const auto res_res_new = Kokkos::subview(scalars, 4);
            const auto beta = Kokkos::subview(scalars, 5);

            return stdexec::schedule(schd)
                | deep_copy(res, rhs)
                | spmv(scalar_t{-1}, mat, sol, scalar_t{1}, res) // NOLINT(performance-unnecessary-value-param)
                | dot(res_res, res, res)
                | deep_copy(dir, res)
                | stdexec::let_value([=]() {
                    return experimental::execution::repeat_until(
                        stdexec::schedule(schd)
                            | spmv(scalar_t{1}, mat, dir, scalar_t{0}, mat_dir)
                            | dot(dir_mat_dir, dir, mat_dir)
                            | stdexec::then(KOKKOS_LAMBDA() noexcept {
                                alpha() = res_res() / dir_mat_dir();
                                alpha_neg() = -alpha();
                            })
                            | experimental::execution::fork_join(
                                stdexec::continues_on(schd)
                                    | axpby(alpha, dir, scalar_t{1}, sol),
                                stdexec::continues_on(schd)
                                    | axpby(alpha_neg, mat_dir, scalar_t{1}, res)
                                    | dot(res_res_new, res, res)
                                    | stdexec::then(KOKKOS_LAMBDA() noexcept {
                                        beta() = res_res_new() / res_res();
                                        res_res() = res_res_new();
                                    }))
                            | stdexec::continues_on(schd)
                            | axpby(scalar_t{1}, res, beta, dir)
                            | stdexec::let_value([=]() noexcept {
                                return stdexec::just(
                                    Kokkos::sqrt(Kokkos::abs(res_res())) < tol || ++iter_count() >= max_iter);
                            }))
                    | stdexec::let_value([=]() noexcept {
                        return stdexec::just(SolverSummary{iter_count(), res_res()});
                    });
                });
        }, Kokkos::Execution::make_memory_allocation<scalar_t*, execution_space>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "res"), rhs.size()),
           Kokkos::Execution::make_memory_allocation<scalar_t*, execution_space>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "dir"), rhs.size()),
           Kokkos::Execution::make_memory_allocation<scalar_t*, execution_space>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "mat * dir"), rhs.size()),
           Kokkos::Execution::make_memory_allocation<scalar_t[6], Kokkos::SharedHostPinnedSpace>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "scalars")),
           Kokkos::Execution::make_memory_allocation<size_t, Kokkos::HostSpace>(
                Kokkos::view_alloc("iter count"))
        );
    // clang-format on
}

} // namespace Examples::CG

#endif // KOKKOS_EXECUTION_EXAMPLES_CG_CG_HPP
