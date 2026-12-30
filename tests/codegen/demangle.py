import functools

import cxxfilt


@functools.cache
def demangle(symbol: str) -> str:
    """
    Demangle `symbol`. A symbol that cannot be demangled is returned as is.
    """
    try:
        return cxxfilt.demangle(symbol)
    except cxxfilt.InvalidName:
        return symbol
