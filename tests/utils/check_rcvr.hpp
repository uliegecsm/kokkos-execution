#ifndef KOKKOS_EXECUTION_TESTS_UTILS_CHECK_RCVR_HPP
#define KOKKOS_EXECUTION_TESTS_UTILS_CHECK_RCVR_HPP

#include "kokkos-execution/stdexec.hpp"

#include "kokkos-execution/impl/attributes.hpp"
#include "kokkos-execution/impl/completion_signatures.hpp"
#include "kokkos-execution/impl/type_traits.hpp"

namespace Tests::Utils {

template <typename ExpectedRcvr, typename Sndr>
struct CheckRcvrSender {
    using sender_concept = stdexec::sender_tag;

    Sndr sndr;

    KOKKOS_EXECUTION_COMPL_SIGS_KEEP(CheckRcvrSender, Sndr)

    template <stdexec::__decays_to<CheckRcvrSender> Self, stdexec::receiver Rcvr>
    [[nodiscard]]
    constexpr auto STDEXEC_EXPLICIT_THIS_BEGIN(
        connect)(this Self&& self, Rcvr rcvr) // NOLINT(cppcoreguidelines-missing-std-forward)
        noexcept(stdexec::__nothrow_connectable<KOKKOS_EXECUTION_IMPL_MEMBER_CVREF_T(Self, sndr), Rcvr&&>)
            -> stdexec::connect_result_t<KOKKOS_EXECUTION_IMPL_MEMBER_CVREF_T(Self, sndr), Rcvr&&> {
        if constexpr (!stdexec::__is_debug_env<stdexec::env_of_t<Rcvr>>) {
            static_assert(std::same_as<ExpectedRcvr, Rcvr>);
        }
        return stdexec::connect(std::forward<Self>(self).sndr, std::move(rcvr));
    }
    STDEXEC_EXPLICIT_THIS_END(connect)

    KOKKOS_EXECUTION_IMPL_FORWARDING_ATTRIBUTES_GET_ENV(Sndr, sndr)
};

//! Check that the receiver is of type @p ExpectedRcvr.
template <typename ExpectedRcvr>
struct check_rcvr_t {
    [[nodiscard]]
    constexpr auto operator()() const noexcept {
        return stdexec::__closure(*this);
    }

    template <stdexec::sender Sndr>
    [[nodiscard]]
    constexpr auto operator()(Sndr&& sndr) const {
        return CheckRcvrSender<ExpectedRcvr, Sndr>{std::forward<Sndr>(sndr)};
    }
};

template <stdexec::receiver ExpectedRcvr>
inline constexpr check_rcvr_t<ExpectedRcvr> check_rcvr{};

} // namespace Tests::Utils

#endif // KOKKOS_EXECUTION_TESTS_UTILS_CHECK_RCVR_HPP
