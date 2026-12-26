#ifndef KOKKOS_EXECUTION_IMPL_PROFILING_HPP
#define KOKKOS_EXECUTION_IMPL_PROFILING_HPP

#if defined(KOKKOS_EXECUTION_ENABLE_EVENT_DISPATCH)
#    include "kokkos-utils/callbacks/Manager.hpp"
#endif

namespace Kokkos::Execution::Impl {

template <Kokkos::ExecutionSpace Exec>
struct Event;

static constexpr auto invalid_dev_id = Kokkos::Experimental::finite_max_v<uint32_t>;
static constexpr auto invalid_event_id = Kokkos::Experimental::finite_max_v<uint64_t>;

//! Event to be sent to @ref Kokkos::utils::callbacks::dispatch when calling @ref record.
struct RecordEvent {
    uint32_t dev_id = 0;
    uint64_t event_id = 0;

    constexpr auto operator<=>(const RecordEvent&) const = default;

    friend std::ostream& operator<<(std::ostream& out, const RecordEvent& event) {
        return out << "RecordEvent: {dev_id = " << event.dev_id << ", event_id = " << event.event_id << '}';
    }
};

template <Kokkos::ExecutionSpace Exec>
void mark_record_event(const Exec& exec, uint64_t& event_id) {
#if defined(KOKKOS_EXECUTION_ENABLE_EVENT_DISPATCH)
    event_id = Kokkos::utils::callbacks::get_next_event_id();
    Kokkos::utils::callbacks::dispatch(
        RecordEvent{.dev_id = Kokkos::Tools::Experimental::device_id(exec), .event_id = event_id});
#endif
}

//! Event to be sent to @ref Kokkos::utils::callbacks::dispatch when calling @ref wait.
struct WaitEvent {
    uint32_t dev_id = 0;
    uint64_t event_id = 0;

    constexpr auto operator<=>(const WaitEvent&) const = default;

    friend std::ostream& operator<<(std::ostream& out, const WaitEvent& event) {
        return out << "WaitEvent: {dev_id = " << event.dev_id << ", event_id = " << event.event_id << '}';
    }
};

template <Kokkos::ExecutionSpace Exec>
void mark_wait_event(const Event<Exec>& event) {
#if defined(KOKKOS_EXECUTION_ENABLE_EVENT_DISPATCH)
    Kokkos::utils::callbacks::dispatch(WaitEvent{.dev_id = invalid_dev_id, .event_id = event.m_event_id});
#endif
}

template <Kokkos::ExecutionSpace ExecTo, Kokkos::ExecutionSpace ExecFrom>
void mark_wait_event(const ExecTo& exec, const Event<ExecFrom>& event) {
#if defined(KOKKOS_EXECUTION_ENABLE_EVENT_DISPATCH)
    Kokkos::utils::callbacks::dispatch(
        WaitEvent{.dev_id = Kokkos::Tools::Experimental::device_id(exec), .event_id = event.m_event_id});
#endif
}

} // namespace Kokkos::Execution::Impl

#endif // KOKKOS_EXECUTION_IMPL_PROFILING_HPP
