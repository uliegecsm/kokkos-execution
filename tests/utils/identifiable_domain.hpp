#ifndef TESTS_UTILS_IDENTIFIABLE_DOMAIN_HPP
#define TESTS_UTILS_IDENTIFIABLE_DOMAIN_HPP

#include "kokkos-execution/stdexec.hpp"

namespace Tests::Utils {

template <char ID>
struct identifiable_domain : public stdexec::default_domain { };

} // namespace Tests::Utils

#endif // TESTS_UTILS_IDENTIFIABLE_DOMAIN_HPP
