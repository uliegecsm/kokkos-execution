#ifndef TESTS_UTILS_SENDERS_PER_CHANNEL_SCHEDULER_HPP
#define TESTS_UTILS_SENDERS_PER_CHANNEL_SCHEDULER_HPP

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/impl/immovable.hpp"
#include "kokkos-execution/impl/macros.hpp"

namespace Tests::Utils::Senders {

/**
 * @brief A sender that can complete on any of the three channels, and that
 *        advertises a (possibly different) completion scheduler for each of them.
 *
 * @note Inspired by https://github.com/NVIDIA/stdexec/blob/722c7859f10612b402578dd35f9ae8dcbe3b4569/test/test_common/senders.hpp#L371-L441.
 */
template <
    stdexec::scheduler ValueSchd,
    stdexec::scheduler ErrorSchd,
    stdexec::scheduler StoppedSchd,
    stdexec::__completion_tag CompletionTag = stdexec::set_value_t
>
struct PerChannelSchedulerSender {
    using sender_concept = stdexec::sender_tag;

    using completion_signatures =
        stdexec::completion_signatures<stdexec::set_value_t(int), stdexec::set_error_t(int), stdexec::set_stopped_t()>;

    struct Attrs {
        [[nodiscard]]
        constexpr auto query(stdexec::get_completion_scheduler_t<stdexec::set_value_t>) const noexcept -> ValueSchd {
            return value_schd;
        }

        [[nodiscard]]
        constexpr auto query(stdexec::get_completion_scheduler_t<stdexec::set_error_t>) const noexcept -> ErrorSchd {
            return error_schd;
        }

        [[nodiscard]]
        constexpr auto
            query(stdexec::get_completion_scheduler_t<stdexec::set_stopped_t>) const noexcept -> StoppedSchd {
            return stopped_schd;
        }

        ValueSchd value_schd;
        ErrorSchd error_schd;
        StoppedSchd stopped_schd;
    };

    template <stdexec::receiver Rcvr>
    struct OpState : public Kokkos::Execution::Impl::Immovable {
        using operation_state_concept = stdexec::operation_state_tag;

        constexpr void start() & noexcept {
            if constexpr (std::same_as<CompletionTag, stdexec::set_stopped_t>) {
                CompletionTag{}(std::move(rcvr));
            } else {
                CompletionTag{}(std::move(rcvr), 42);
            }
        }

        Rcvr rcvr;
    };

    template <stdexec::receiver Rcvr>
    constexpr auto connect(Rcvr rcvr) const KOKKOS_EXECUTION_RETURNS_BRACED(OpState<Rcvr>, {}, std::move(rcvr))

    [[nodiscard]]
    constexpr auto get_env() const noexcept -> Attrs {
        return attrs;
    }

    Attrs attrs;
};

} // namespace Tests::Utils::Senders

#endif // TESTS_UTILS_SENDERS_PER_CHANNEL_SCHEDULER_HPP
