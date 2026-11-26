#ifndef KOKKOS_EXECUTION_TESTS_UTILS_CALLBACK_MATCHERS_HPP
#define KOKKOS_EXECUTION_TESTS_UTILS_CALLBACK_MATCHERS_HPP

#include <string>
#include <string_view>

#include "Kokkos_Macros.hpp"
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#    include "Kokkos_Core.hpp"
#endif

#include "kokkos-utils/callbacks/Helpers.hpp"

#include "kokkos-execution/impl/event.hpp"
#include "kokkos-execution/impl/type_info.hpp"

/**
 * @file
 *
 * This file provides some helpers for matchers from @ref Kokkos::utils::callbacks.
 *
 * @todo Let's revisit these helpers in light of what happens in https://github.com/uliegecsm/kokkos-utils/issues/42.
 */

// NOLINTBEGIN(cppcoreguidelines-macro-usage)
#define MATCHER_FOR_NAME(_type_, _name_)                                                                               \
    ::testing::Field(&Kokkos::utils::callbacks::_type_##Event::name, ::testing::StrEq(_name_))

#define MATCHER_FOR_DEV_ID(_type_, _exec_)                                                                             \
    ::testing::Field(                                                                                                  \
        &Kokkos::utils::callbacks::_type_##Event::dev_id,                                                              \
        ::testing::Eq(Kokkos::Tools::Experimental::device_id(_exec_)))

#define MATCHER_FOR_BEGIN_FENCE(_exec_, _label_)                                                                       \
    ABeginFenceEvent(MATCHER_FOR_NAME(BeginFence, _label_), MATCHER_FOR_DEV_ID(BeginFence, _exec_))
#define MATCHER_FOR_BEGIN_PFOR(_exec_, _label_)                                                                        \
    ABeginParallelForEvent(MATCHER_FOR_NAME(BeginParallelFor, _label_), MATCHER_FOR_DEV_ID(BeginParallelFor, _exec_))
#define MATCHER_FOR_BEGIN_PRED(_exec_, _label_)                                                                        \
    ABeginParallelReduceEvent(                                                                                         \
        MATCHER_FOR_NAME(BeginParallelReduce, _label_), MATCHER_FOR_DEV_ID(BeginParallelReduce, _exec_))
#define MATCHER_FOR_BEGIN_SINGLE(_exec_, _label_)                                                                      \
    ABeginSingleEvent(MATCHER_FOR_NAME(BeginSingle, _label_), MATCHER_FOR_DEV_ID(BeginSingle, _exec_))
#define MATCHER_FOR_PUSH_REGION(_label_) APushRegionEventWithName(::testing::StrEq(_label_))
#define MATCHER_FOR_POP_REGION()         APopRegionEvent()

#define MATCHER_FOR_BEGIN_DEEP_COPY(_dst_, _src_)                                                                      \
    ABeginDeepCopyEvent(                                                                                               \
        Kokkos::utils::callbacks::PartialMatcher<Kokkos::utils::callbacks::BeginDeepCopyEvent>{}(                      \
            Kokkos::utils::callbacks::BeginDeepCopyEvent{                                                              \
                .dst = KOKKOS_IMPL_STRIP_PARENS(_dst_), .src = KOKKOS_IMPL_STRIP_PARENS(_src_)}))

#define MATCHER_FOR_ALLOCATE_DATA(_label_)                                                                             \
    AAllocateDataEvent(                                                                                                \
        testing::Field(                                                                                                \
            &Kokkos::utils::callbacks::AllocateDataEvent::alloc,                                                       \
            testing::Field(&Kokkos::utils::callbacks::AllocDescriptor::name, testing::StrEq(_label_))))

#define MATCHER_FOR_DEALLOCATE_DATA(_label_)                                                                           \
    ADeallocateDataEvent(                                                                                              \
        testing::Field(                                                                                                \
            &Kokkos::utils::callbacks::DeallocateDataEvent::alloc,                                                     \
            testing::Field(&Kokkos::utils::callbacks::AllocDescriptor::name, testing::StrEq(_label_))))
// NOLINTEND(cppcoreguidelines-macro-usage)

//! Get the dispatch label from @p Exec and @p label.
template <Kokkos::ExecutionSpace Exec>
constexpr std::string dispatch_label(const Exec&, const std::string_view label) {
    constexpr std::string_view prefix{Kokkos::Execution::Impl::display_string_of<Exec>()};

    std::string result;
    result.reserve(prefix.size() + 2 + label.size());
    result.append(prefix).append(": ").append(label);
    return result;
}

#if defined(KOKKOS_EXECUTION_IMPL_EVENT_HPP)
DEFINE_EVENT_MATCHER_IN(Kokkos::Execution::Impl, RecordEvent)
DEFINE_EVENT_MATCHER_IN(Kokkos::Execution::Impl, WaitEvent)
#endif

// NOLINTBEGIN(cppcoreguidelines-macro-usage)
#define MATCHER_FOR_RECORD_EVENT(_exec_)                                                                               \
    ARecordEvent(                                                                                                      \
        ::testing::Field(                                                                                              \
            &Kokkos::Execution::Impl::RecordEvent::dev_id,                                                             \
            ::testing::Eq(Kokkos::Tools::Experimental::device_id(_exec_))))

#define MATCHER_FOR_WAIT_EVENT(_record_event_variant_)                                                                 \
    AWaitEvent(                                                                                                        \
        ::testing::Field(                                                                                              \
            &Kokkos::Execution::Impl::WaitEvent::event_id,                                                             \
            ::testing::Eq(std::get<Kokkos::Execution::Impl::RecordEvent>(_record_event_variant_).event_id)),           \
        ::testing::Field(                                                                                              \
            &Kokkos::Execution::Impl::WaitEvent::dev_id, ::testing::Eq(Kokkos::Execution::Impl::invalid_dev_id)))

#define MATCHER_FOR_WAIT_EXEC_EVENT(_exec_, _record_event_variant_)                                                    \
    AWaitEvent(                                                                                                        \
        ::testing::Field(                                                                                              \
            &Kokkos::Execution::Impl::WaitEvent::event_id,                                                             \
            ::testing::Eq(std::get<Kokkos::Execution::Impl::RecordEvent>(_record_event_variant_).event_id)),           \
        ::testing::Field(                                                                                              \
            &Kokkos::Execution::Impl::WaitEvent::dev_id,                                                               \
            ::testing::Eq(Kokkos::Tools::Experimental::device_id(_exec_))))

// NOLINTEND(cppcoreguidelines-macro-usage)

//! Matcher to filter out events that are just noise for tests.
template <Kokkos::ExecutionSpace Exec>
struct EventDiscardMatcher {
#if defined(KOKKOS_ENABLE_SYCL)
    //! Filter out any @ref Kokkos::utils::callbacks::BeginFenceEvent induced by https://github.com/kokkos/kokkos/blob/91584fc13aaf09330bc391466dbae0249895291f/core/src/SYCL/Kokkos_SYCL_Instance.hpp#L133.
    bool operator()(const Kokkos::utils::callbacks::BeginFenceEvent& event) const
        requires std::same_as<Exec, Kokkos::SYCL>
    {
        return event.name.find("Kokkos::SYCLInternal::USMObject") == std::string::npos;
    }

    //! Filter out any @ref Kokkos::utils::callbacks::AllocateDataEvent induced by https://github.com/kokkos/kokkos/blob/91584fc13aaf09330bc391466dbae0249895291f/core/src/SYCL/Kokkos_SYCL_Instance.cpp#L306.
    bool operator()(const Kokkos::utils::callbacks::AllocateDataEvent& event) const
        requires std::same_as<Exec, Kokkos::SYCL>
    {
        return event.alloc.name.find("Kokkos::SYCL::USMObject") == std::string::npos;
    }
#endif
#if defined(KOKKOS_ENABLE_THREADS)
    //! Filter out any @ref Kokkos::utils::callbacks::BeginFenceEvent induced by https://github.com/kokkos/kokkos/blob/301c37189a7fef46e68768ad9df160113f7ea052/core/src/Threads/Kokkos_Threads_ParallelFor_Range.hpp#L99.
    bool operator()(const Kokkos::utils::callbacks::BeginFenceEvent& event) const {
        return event.name.find("Kokkos::ThreadsInternal::fence: Unnamed Instance Fence") == std::string::npos;
    }
#endif

#if defined(KOKKOS_ENABLE_HPX)
    /**
     * Even after an HPX instance has been fenced, operation states created internally in HPX holding the enqueued work
     * may still be alive and worker threads created internally in HPX may still touch and destroy them. The belated
     * destruction of instances held in such operation states may lead to spurious fence events later on.
     *
     * See https://github.com/uliegecsm/kokkos-execution/issues/150.
     */
    static constexpr bool hpx_on_destruction(const Kokkos::utils::callbacks::BeginFenceEvent& event) noexcept {
        return event.name != "Kokkos::Experimental::HPX: fence on destruction";
    }

    bool operator()(const Kokkos::utils::callbacks::BeginFenceEvent& event) const noexcept
        requires std::same_as<Exec, Kokkos::Experimental::HPX>
    {
        return hpx_on_destruction(event);
    }
#endif

    template <Kokkos::utils::callbacks::Event EventType>
    constexpr bool operator()(const EventType&) const {
        return true;
    }
};

//! As of CUDA 13.5, @c nvcc does not accept lambdas whose @c constexpr branches return different types.
#if defined(KOKKOS_COMPILER_NVCC)
#    define FIX_NVCC_LAMBDA_RETURN_TYPE(_what_) ->testing::Matcher<decltype(_what_)>
#else
#    define FIX_NVCC_LAMBDA_RETURN_TYPE(...)
#endif

/**
 * Creates a pair of matchers for a @ref Kokkos::Execution::Impl::RecordEvent event, and its
 * matching @ref Kokkos::Execution::Impl::WaitEvent.
 */
template <Kokkos::ExecutionSpace Exec>
auto matchers_for_paired_record_and_wait(const Exec& exec) {
    const auto link = std::make_shared<std::optional<std::uint64_t>>();

    auto record_event_matcher = ARecordEvent(
        testing::AllOf(
            testing::Field(
                &Kokkos::Execution::Impl::RecordEvent::dev_id,
                testing::Eq(Kokkos::Tools::Experimental::device_id(exec))),
            testing::Truly([link](const Kokkos::Execution::Impl::RecordEvent& event) {
                link->emplace(event.event_id);
                return true;
            })));

    auto wait_event_matcher = AWaitEvent(
        testing::Field(
            &Kokkos::Execution::Impl::WaitEvent::event_id, testing::Truly([link](const std::uint64_t event_id) {
                if (!link->has_value())
                    return false;
                return link->value() == event_id;
            })),
        testing::Field(
            &Kokkos::Execution::Impl::WaitEvent::dev_id, testing::Eq(Kokkos::Execution::Impl::invalid_dev_id)));

    return std::pair{std::move(record_event_matcher), std::move(wait_event_matcher)};
}

#endif // KOKKOS_EXECUTION_TESTS_UTILS_CALLBACK_MATCHERS_HPP
