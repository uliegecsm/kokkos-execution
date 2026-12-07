#ifndef KOKKOS_EXECUTION_IMPL_MACROS_HPP
#define KOKKOS_EXECUTION_IMPL_MACROS_HPP

// NOLINTBEGIN(cppcoreguidelines-macro-usage)

#include "Kokkos_Macros.hpp"

/**
 * @brief Define a function by returning a list-initialized object of an explicit type.
 *
 * Expands to a @c noexcept-specifier, a trailing return type and the function body, so that
 * @code
 * auto make(A a, B b) KOKKOS_EXECUTION_RETURNS_BRACED((Pair<A, B>), a, b)
 * @endcode
 * is equivalent to
 * @code
 * auto make(A a, B b) noexcept(noexcept(Pair<A, B>{a, b})) -> Pair<A, B> {
 *     return Pair<A, B>{a, b};
 * }
 * @endcode
 *
 * @note Prefer @c STDEXEC_AUTO_RETURN whenever the return type can be deduced from the expression.
 *       Use this macro only when it cannot, that is, when the return type must be stated explicitly.
 */
#define KOKKOS_EXECUTION_RETURNS_BRACED(_type_, ...)                                                                   \
    noexcept(noexcept(KOKKOS_IMPL_STRIP_PARENS(_type_){__VA_ARGS__}))->KOKKOS_IMPL_STRIP_PARENS(_type_) {              \
        return KOKKOS_IMPL_STRIP_PARENS(_type_){__VA_ARGS__};                                                          \
    }

#define KOKKOS_EXECUTION_IMPL_EXPAND_R2(...)                                                                           \
    STDEXEC_PP_EXPAND(STDEXEC_PP_EXPAND(STDEXEC_PP_EXPAND(STDEXEC_PP_EXPAND(__VA_ARGS__))))
#define KOKKOS_EXECUTION_IMPL_EXPAND_R1(...)                                                                           \
    KOKKOS_EXECUTION_IMPL_EXPAND_R2(KOKKOS_EXECUTION_IMPL_EXPAND_R2(                                                   \
        KOKKOS_EXECUTION_IMPL_EXPAND_R2(KOKKOS_EXECUTION_IMPL_EXPAND_R2(__VA_ARGS__))))
#define KOKKOS_EXECUTION_IMPL_EXPAND_R(...)                                                                            \
    KOKKOS_EXECUTION_IMPL_EXPAND_R1(KOKKOS_EXECUTION_IMPL_EXPAND_R1(                                                   \
        KOKKOS_EXECUTION_IMPL_EXPAND_R1(KOKKOS_EXECUTION_IMPL_EXPAND_R1(__VA_ARGS__))))

#define KOKKOS_EXECUTION_IMPL_FOR_EACH_AGAIN() KOKKOS_EXECUTION_IMPL_FOR_EACH_1
#define KOKKOS_EXECUTION_IMPL_FOR_EACH_1(_M, _A, ...)                                                                  \
    _M(_A) __VA_OPT__(KOKKOS_EXECUTION_IMPL_FOR_EACH_2(_M, __VA_ARGS__))
#define KOKKOS_EXECUTION_IMPL_FOR_EACH_2(_M, _A, ...)                                                                  \
    _M(_A) __VA_OPT__(KOKKOS_EXECUTION_IMPL_FOR_EACH_3(_M, __VA_ARGS__))
#define KOKKOS_EXECUTION_IMPL_FOR_EACH_3(_M, _A, ...)                                                                  \
    _M(_A) __VA_OPT__(KOKKOS_EXECUTION_IMPL_FOR_EACH_4(_M, __VA_ARGS__))
#define KOKKOS_EXECUTION_IMPL_FOR_EACH_4(_M, _A, ...)                                                                  \
    _M(_A) __VA_OPT__(KOKKOS_EXECUTION_IMPL_FOR_EACH_AGAIN STDEXEC_PP_PARENS()(_M, __VA_ARGS__))

#define KOKKOS_EXECUTION_IMPL_FOR_EACH(_M, ...)                                                                        \
    __VA_OPT__(KOKKOS_EXECUTION_IMPL_EXPAND_R(KOKKOS_EXECUTION_IMPL_FOR_EACH_1(_M, __VA_ARGS__)))

#define KOKKOS_EXECUTION_NOEXCEPT_INIT_TYPE(_id_, _type_, ...) _type_ __VA_ARGS__

#define KOKKOS_EXECUTION_NOEXCEPT_INIT_ID(_id_, _type_, ...)   _id_ __VA_ARGS__

#define KOKKOS_EXECUTION_NOEXCEPT_INIT_ONE_NOEXCEPT(_item_)    &&noexcept(KOKKOS_EXECUTION_NOEXCEPT_INIT_TYPE _item_)

#define KOKKOS_EXECUTION_NOEXCEPT_INIT_ONE_INIT(_item_)        , KOKKOS_EXECUTION_NOEXCEPT_INIT_ID _item_

//! Useful to deduce the @c noexcept expression from the member initializer list.
#define KOKKOS_EXECUTION_NOEXCEPT_INIT(_first_, ...)                                                                   \
    noexcept(noexcept(KOKKOS_EXECUTION_NOEXCEPT_INIT_TYPE _first_)                                                     \
                 KOKKOS_EXECUTION_IMPL_FOR_EACH(KOKKOS_EXECUTION_NOEXCEPT_INIT_ONE_NOEXCEPT, __VA_ARGS__))             \
        : KOKKOS_EXECUTION_NOEXCEPT_INIT_ID _first_                                                                    \
        KOKKOS_EXECUTION_IMPL_FOR_EACH(KOKKOS_EXECUTION_NOEXCEPT_INIT_ONE_INIT, __VA_ARGS__)

// NOLINTEND(cppcoreguidelines-macro-usage)

#endif // KOKKOS_EXECUTION_IMPL_MACROS_HPP
