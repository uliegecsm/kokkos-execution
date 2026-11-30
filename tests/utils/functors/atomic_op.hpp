#ifndef TESTS_UTILS_FUNCTORS_ATOMIC_OP_HPP
#define TESTS_UTILS_FUNCTORS_ATOMIC_OP_HPP

namespace Tests::Utils::Functors {

template <typename ViewType>
struct AtomicCompareExchange {
    static_assert(ViewType::rank() == 0);

    ViewType data;
    typename ViewType::value_type expected, desired;

    KOKKOS_FUNCTION
    void operator()() const noexcept {
        Kokkos::atomic_compare_exchange(&data(), expected, desired);
    }
};

} // namespace Tests::Utils::Functors

#endif // TESTS_UTILS_FUNCTORS_ATOMIC_OP_HPP
