#ifndef KOKKOS_EXECUTION_IMPL_DEPENDENCY_HPP
#define KOKKOS_EXECUTION_IMPL_DEPENDENCY_HPP

#include "Kokkos_Macros.hpp"
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#    include "Kokkos_Core.hpp"
#endif

#include "kokkos-execution/impl/dispatch_label.hpp"
#include "kokkos-execution/impl/event.hpp"

namespace Kokkos::Execution::Impl {

template <Kokkos::ExecutionSpace Exec>
struct HasExecWaitEvent : std::false_type { };

//! Determine if the @c Kokkos backend can enqueue a wait for an event into an execution space instance.
template <typename Exec>
concept has_exec_wait_event = HasExecWaitEvent<Exec>::value;

/**
 * @brief This is the default implementation.
 *
 * Create a dependency between operations enqueued into one execution space instance @p exec_from (from any thread)
 * with those that will be enqueued into another execution space instance @p exec_to.
 *
 * The dependency results in the same semantic guarantees as a @c Kokkos fence, *i.e.* it
 * guarantees both the ordering and the side effects visibility.
 *
 * References:
 *  - https://kokkos.org/kokkos-core-wiki/API/core/parallel-dispatch/fence.html#semantics
 */
template <Kokkos::ExecutionSpace Exec>
struct Dependency {
    Dependency(const Exec& exec_to, const Exec& exec_from) {
        if (exec_from != exec_to) {
            exec_from.fence(std::string(KOKKOS_EXECUTION_IMPL_DISPATCH_LABEL(Exec, ": dependency")));
        }
    }
};

template <Kokkos::ExecutionSpace Exec>
requires has_exec_wait_event<Exec>
struct [[nodiscard]]
Dependency<Exec> {
    Event<Exec> event{};

    //! The @ref Dependency object owning the event must outlive the wait it anchors.
    Dependency(const Exec& exec_to, const Exec& exec_from) {
        if (exec_from != exec_to) {
            record(event, exec_from);
            wait(exec_to, event);
        }
    }
};

//! Optionally stores a reference to a @c const @ref Impl::Event.
template <Kokkos::ExecutionSpace Exec>
using OptionalConstEventRef = OptionalRef<const Event<Exec>>;

//! Blocks the calling host thread until the @p deps complete.
template <Kokkos::ExecutionSpace... ExecsFrom>
void wait_on(OptionalConstEventRef<ExecsFrom>... deps) {
    if ((deps.has_value() && ...))
        return wait(deps.get()...);

#if defined(__cpp_expansion_statements) && __cpp_expansion_statements >= 202506L
    template for (auto& dep: {deps...}) {
        if (dep.has_value())
            wait(dep.get());
    }
#else
    const auto wait_on_if = [](const auto& dep) {
        if (dep.has_value()) {
            wait(dep.get());
        }
    };
    (..., wait_on_if(deps));
#endif
}

/**
 * @brief Order future operations enqueued into @p exec_to after the @p deps.
 *
 * @todo Refactor this function so that non-blocking dependencies are enqueued first.
 */
template <Kokkos::ExecutionSpace ExecTo, Kokkos::ExecutionSpace... ExecsFrom>
void wait_on(const ExecTo& exec_to, OptionalConstEventRef<ExecsFrom>... deps) {
    if constexpr (has_exec_wait_event<ExecTo> && (std::same_as<ExecsFrom, ExecTo> && ...)) {
        if ((deps.has_value() && ...))
            return wait(exec_to, deps.get()...);
    }

#if defined(__cpp_expansion_statements) && __cpp_expansion_statements >= 202506L
    template for (auto& dep: {deps...}) {
        if (dep.has_value()) {
            if constexpr (
                std::same_as<std::remove_cvref_t<decltype(dep)>, OptionalConstEventRef<ExecTo>>
                && has_exec_wait_event<ExecTo>) {
                wait(exec_to, dep.get());
            } else {
                wait(dep.get());
            }
        }
    }
#else
    const auto wait_on_if = [&]<Kokkos::ExecutionSpace ExecFrom>(const OptionalConstEventRef<ExecFrom>& dep) {
        if (dep.has_value()) {
            if constexpr (std::same_as<ExecFrom, ExecTo> && has_exec_wait_event<ExecTo>) {
                wait(exec_to, dep.get());
            } else {
                wait(dep.get());
            }
        }
    };
    (..., wait_on_if(deps));
#endif
}

} // namespace Kokkos::Execution::Impl

#if defined(KOKKOS_ENABLE_CUDA)
#    include "kokkos-execution/impl/Cuda/dependency.hpp"
#endif
#if defined(KOKKOS_ENABLE_HIP)
#    include "kokkos-execution/impl/HIP/dependency.hpp"
#endif
#if defined(KOKKOS_ENABLE_HPX)
#    include "kokkos-execution/impl/HPX/dependency.hpp"
#endif
#if defined(KOKKOS_ENABLE_SYCL)
#    include "kokkos-execution/impl/SYCL/dependency.hpp"
#endif

#endif // KOKKOS_EXECUTION_IMPL_DEPENDENCY_HPP
