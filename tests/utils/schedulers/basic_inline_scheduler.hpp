#ifndef KOKKOS_EXECUTION_TESTS_UTILS_SCHEDULERS_BASIC_INLINE_SCHEDULER_HPP
#define KOKKOS_EXECUTION_TESTS_UTILS_SCHEDULERS_BASIC_INLINE_SCHEDULER_HPP

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/impl/immovable.hpp"
#include "kokkos-execution/impl/macros.hpp"
#include "kokkos-execution/impl/schedulers.hpp"

namespace Tests::Utils::Schedulers {

//! See also https://github.com/NVIDIA/stdexec/blob/722c7859f10612b402578dd35f9ae8dcbe3b4569/test/test_common/schedulers.hpp#L230.
template <typename Domain>
struct BasicInlineScheduler {
    using scheduler_concept = stdexec::scheduler_tag;

    template <stdexec::receiver Rcvr>
    struct OpState : public Kokkos::Execution::Impl::Immovable {
        using operation_state_concept = stdexec::operation_state_tag;

        void start() & noexcept {
            stdexec::set_value(std::move(rcvr));
        }

        Rcvr rcvr;
    };

    struct Sender {
        using sender_concept = stdexec::sender_tag;

        using completion_signatures = stdexec::completion_signatures<stdexec::set_value_t()>;

        struct Attrs {
            [[nodiscard]]
            constexpr auto query(stdexec::get_completion_scheduler_t<stdexec::set_value_t>) const noexcept
                -> BasicInlineScheduler {
                return {};
            }

            [[nodiscard]]
            constexpr auto query(stdexec::get_completion_domain_t<stdexec::set_value_t>) const noexcept -> Domain {
                return {};
            }
        };

        template <typename Rcvr>
            [[nodiscard]]
            constexpr auto connect(Rcvr rcvr)
            && KOKKOS_EXECUTION_RETURNS_BRACED(OpState<Rcvr>, {}, {std::move(rcvr)})

        [[nodiscard]]
        constexpr auto get_env() const noexcept -> Attrs {
            return {};
        }
    };

    [[nodiscard]]
    constexpr auto schedule() const noexcept -> Sender {
        return {};
    }

    [[nodiscard]]
    constexpr auto
        query(stdexec::get_completion_scheduler_t<stdexec::set_value_t>) const noexcept -> BasicInlineScheduler {
        return *this;
    }

    [[nodiscard]]
    constexpr auto query(stdexec::get_completion_domain_t<stdexec::set_value_t>) const noexcept -> Domain {
        return {};
    }

    constexpr auto operator==(const BasicInlineScheduler&) const noexcept -> bool = default;
};

} // namespace Tests::Utils::Schedulers

#endif // KOKKOS_EXECUTION_TESTS_UTILS_SCHEDULERS_BASIC_INLINE_SCHEDULER_HPP
