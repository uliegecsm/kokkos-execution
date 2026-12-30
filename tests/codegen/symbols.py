import dataclasses
import functools
import pathlib

import elftools.elf.elffile
import elftools.elf.sections

from tests.codegen.demangle import demangle


@dataclasses.dataclass(frozen=True, kw_only=True)
class Symbol:
    symbol: elftools.elf.sections.Symbol

    @functools.cached_property
    def demangled(self) -> str:
        return demangle(self.symbol.name)

@dataclasses.dataclass(frozen=True, kw_only=True)
class Symbols:
    functions: tuple[Symbol, ...]
    """
    The functions that the object file defines.
    """

    undefined: tuple[Symbol, ...]
    """
    The symbols that the object file references.
    """

@functools.cache
def read_symbols(objfile: pathlib.Path) -> Symbols:
    """
    Read the symbol table of `objfile`, which must be a relocatable ELF object file.

    References:

    * https://github.com/eliben/pyelftools
    """
    functions: list[Symbol] = []
    undefined: list[Symbol] = []

    with objfile.open('rb') as stream:
        elf = elftools.elf.elffile.ELFFile(stream)

        if elf.header['e_type'] != 'ET_REL':
            raise ValueError(f'{objfile} is not a relocatable object file.')

        symtab = elf.get_section_by_name('.symtab')

        if not isinstance(symtab, elftools.elf.sections.SymbolTableSection):
            raise TypeError(f'{objfile} has no symbol table.')

        for symbol in symtab.iter_symbols():
            if not symbol.name:
                continue
            if symbol['st_shndx'] == 'SHN_UNDEF':
                undefined.append(Symbol(symbol=symbol))
            elif symbol['st_info']['type'] == 'STT_FUNC':
                functions.append(Symbol(symbol=symbol))

    return Symbols(functions=tuple(functions), undefined=tuple(undefined))
