#ifndef TESTS_UTILS_ENV_HPP
#define TESTS_UTILS_ENV_HPP

#include "kokkos-execution/stdexec.hpp"

namespace Tests::Utils {

//! An environment queryable for @c stdexec::get_stop_token_t.
using env_with_stop_token_t = stdexec::prop<stdexec::get_stop_token_t, stdexec::inplace_stop_token>;

} // namespace Tests::Utils

#endif // TESTS_UTILS_ENV_HPP
