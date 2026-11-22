"""
Check whether moves implied by the composition of senders are optimized away by compilers
-----------------------------------------------------------------------------------------

Composing sender adaptors performs many moves of the child sender tree (recursively).

therefore, when a sender in the tree stores a functor, the functor is also moved around many times.

For functors with :code:`Kokkos::View` members, a move has no side effect.
It leaves the moved-from view untracked, hence the destructor of a moved-from view does not decrement any reference count.

In an optimized build, all these moves and destructors implied by the sender construction
are thus expected to boil down to initializing the final sender object from the functors that were passed in.

This cannot be observed at runtime, but can be tested from the compiled object files themselves.

This test looks at the object file resulting from constructing increasingly long sender compositions.
The goal is to check up-to which composition length a compiler is able to optimize the moves away.

For each composition length:
* :py:ref:`TestMoveElision.test_moves_are_optimized_away` looks for anything related to :py:obj:`REFERENCE_COUNTING`.
* :py:ref:`TestMoveElision.test_tuple_destructors` looks at :py:obj:`TUPLE_DESTRUCTOR`.

Both tests should agree on up-to-which composition length a compiler is able to optimize the moves away.
The length threshold depends on the compiler, and build arguments.
"""

import dataclasses
import functools
import json
import logging
import os
import pathlib
import shlex
import subprocess
import typing

import cxxfilt
import elftools.elf.elffile
import elftools.elf.sections
import pytest
import regex

from tests.utils.cmake import FileAPI

LENGTH_MACRO: typing.Final[str] = 'COMPOSITION_LENGTH'
"""
The macro that sets the length of the composition in ``test_move_elision.cpp``.
"""

ELIDED_UP_TO: typing.Final[dict[str, dict[str, int]]] = {
    'Clang': {'Release': 4, 'RelWithDebInfo': 4},
    'GNU': {'Release': 28, 'RelWithDebInfo': 26},
    'IntelLLVM': {'Release': 5, 'RelWithDebInfo': 5},
}
"""
The length of the longest composition for which the moves are optimized away, as they are for every shorter one,
per compiler and per build type.

It changes with the compiler, with Kokkos and with stdexec. The tests log the length that they measure.
"""

INLINING_REMARKS: typing.Final[dict[str, tuple[str, ...]]] = {
    'Clang': ('-Rpass=inline', '-Rpass-missed=inline'),
}
"""
The options with which a compiler reports the calls that it inlined and those that it did not, in the format
that `Composition.collect` reads.
"""

INLINING_REMARK: typing.Final[regex.Pattern[str]] = regex.compile(
    r"remark: '(?P<callee>[^']+)' (?P<missed>not )?inlined into '(?P<caller>[^']+)'"
    r'(?:.*?\(cost=(?P<cost>-?\d+), threshold=(?P<threshold>-?\d+)\))?',
)
"""
What a compiler reports about a call when it is run with `INLINING_REMARKS`. A typical line looks like::

    <file>:<line>:<column>: remark: '<callee>' not inlined into '<caller>' because too costly to inline (cost=325, threshold=325) [-Rpass-missed=inline]

The names are mangled. The cost and the threshold are missing when the decision does not depend on them.
"""

REFERENCE_COUNTING: typing.Final[regex.Pattern[str]] = regex.compile(
    r'SharedAllocationRecord<void, void>::(?:increment|decrement)\(',
)
"""
The functions that count the references to a Kokkos allocation, demangled.
"""

COMPOSE: typing.Final[str] = 'Tests::Codegen::compose('
"""
The function that composes the senders, demangled.
"""

TUPLE_DESTRUCTOR: typing.Final[regex.Pattern[str]] = regex.compile(
    r'stdexec::__tup::__tuple<Kokkos::Execution::parallel_for_t, Kokkos::Execution::Impl::ParallelForData<.*>::~__tuple\(\)',
)
"""
The destructor of the :code:`stdexec::__tup::__tuple`
used in :code:`Kokkos::Execution::Impl::ParallelForSender`
that holds the tag, the data and the child.
"""

PARALLEL_FOR_SENDER: typing.Final[str] = 'Kokkos::Execution::Impl::ParallelForSender<'
"""
How the type of a ``parallel_for`` sender starts, demangled.
"""

@functools.cache
def demangle(symbol: str) -> str:
    """
    Demangle `symbol`. A symbol that cannot be demangled is returned as is.
    """
    try:
        return cxxfilt.demangle(symbol)
    except cxxfilt.InvalidName:
        return symbol

def get_composition_length_from(function: str) -> int | None:
    """
    If `function` matches :py:obj:`TUPLE_DESTRUCTOR`, the length of the composition
    is deduced from the number of nested :py:ref:`PARALLEL_FOR_SENDER`.
    """
    if TUPLE_DESTRUCTOR.fullmatch(function) is None:
        return None
    return 1 + function.count(PARALLEL_FOR_SENDER)

@dataclasses.dataclass(frozen=True, kw_only=True)
class Symbol:
    symbol: elftools.elf.sections.Symbol
    demangled: str = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'demangled', demangle(self.symbol.name))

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

def reference_counting(objfile: pathlib.Path) -> list[str]:
    """
    Return the functions from `objfile` that count the references to a :code:`Kokkos::Impl::r'SharedAllocationRecord`.
    """
    SYMBOLS: typing.Final[Symbols] = read_symbols(objfile)

    assert any(function.demangled.startswith(COMPOSE) for function in SYMBOLS.functions)

    return [symbol for symbol in SYMBOLS.undefined if REFERENCE_COUNTING.search(symbol.demangled)]

@dataclasses.dataclass(frozen=True, kw_only=True)
class Remark:
    """
    What the compiler reports about a call that it inlined, or that it did not inline.
    """

    callee: str
    """
    The function that is called, demangled.
    """

    caller: str
    """
    The function that calls it, demangled.
    """

    inlined: bool
    """
    Whether the compiler inlined the call.
    """

    cost: int | None = None
    """
    The cost that the compiler assigns to inlining the call, if it reports one.
    """

    threshold: int | None = None
    """
    The cost from which the compiler does not inline the call, if it reports one.
    """

    @classmethod
    def parse(cls, line: str) -> typing.Self | None:
        """
        Read a line of what the compiler wrote. Return nothing if the line is not about a call (see :py:obj:`INLINING_REMARK`).
        """
        if (matched := INLINING_REMARK.search(line)) is None:
            return None

        return cls(
            callee=demangle(matched['callee']),
            caller=demangle(matched['caller']),
            inlined=matched['missed'] is None,
            cost=None if matched['cost'] is None else int(matched['cost']),
            threshold=None if matched['threshold'] is None else int(matched['threshold']),
        )

class Composition:
    """
    Compile ``test_move_elision.cpp`` for any length of the composition, with the command of the build system.
    """

    def __init__(
        self,
        *,
        cmake_file_api: FileAPI,
        compile_commands: list[dict[str, str]],
        build: pathlib.Path,
        target: str,
        output: pathlib.Path,
    ) -> None:
        """
        The command is the one with which the build system, whose build tree is `build`, compiles the object library
        `target`. The object files and what the compiler writes go to the directory `output`.
        """
        self.target = target
        self.output = output

        compiler = cmake_file_api.toolchains['CXX']['compiler']

        self.compiler_id: typing.Final[str] = compiler['id']
        self.build_type: typing.Final[str] = cmake_file_api.cache['CMAKE_BUILD_TYPE']['value']

        logging.info(f'CXX compiler is {self.compiler_id} {compiler["version"]} ({compiler["path"]}).')

        # The file API gives the object file relative to the top of the build tree. The compile commands give it either
        # like that or as an absolute path, depending on the generator.
        assert len(cmake_file_api.target(name=target)['artifacts']) == 1

        artifacts = {
            os.path.normpath(build / artifact['path']) for artifact in cmake_file_api.target(name=target)['artifacts']
        }
        logging.info(f'Artifacts are {artifacts!r}.')

        commands = [command for command in compile_commands if os.path.normpath(build / command['output']) in artifacts]

        assert len(commands) == 1, f'Expecting one compile command for target {target!r} but found {len(commands)}.'
        logging.info(f'Command is {commands[0]["command"]!r}.')

        self.directory: typing.Final[str] = commands[0]['directory']
        logging.info(f'Directory is {self.directory!r}.')

        # The compile commands do not include the launcher.
        launcher = cmake_file_api.cache.get('CMAKE_CXX_COMPILER_LAUNCHER', {}).get('value', '')

        self.command: typing.Final[set[str]] = (
            *(x for x in launcher.split(';') if x),
            *self.strip(shlex.split(s=commands[0]['command'])),
            *INLINING_REMARKS.get(self.compiler_id, ()),
        )

        logging.info(
            f'A composition of length <n> is compiled in {self.directory} with:'
            f'\n\t{shlex.join(self.command)} -D{LENGTH_MACRO}=<n> -o {self.objfile_path("<n>")}',
        )

        self.objfiles: dict[int, pathlib.Path] = {}

    @staticmethod
    def strip(arguments: list[str]) -> list[str]:
        """
        Remove from `arguments` what is specific to the object file of the build system, namely its path, its name
        in the dependency file, the path of the latter, and the length of the composition.
        """
        kept: list[str] = []
        lengths = outputs = 0
        skip = False

        for argument in arguments:
            if skip:
                skip = False
            elif argument == '-o':
                outputs += 1
                skip = True
            elif argument in {'-MT', '-MQ', '-MF'}:
                skip = True
            elif argument.startswith(f'-D{LENGTH_MACRO}='):
                lengths += 1
            else:
                kept.append(argument)

        assert outputs == 1, f'Expecting one output in {arguments} but found {outputs}.'
        assert lengths == 1, f'Expecting one definition of {LENGTH_MACRO} in {arguments} but found {lengths}.'

        return kept

    @property
    def sanitizes_addresses(self) -> bool:
        """
        Whether the object files are instrumented by `AddressSanitizer`.
        """
        return any(x.startswith('-fsanitize=') and 'address' in x for x in self.command)

    @property
    def reports_inlining(self) -> bool:
        """
        Whether `collect` is implemented for the compiler.
        """
        return self.compiler_id in INLINING_REMARKS

    def may_skip(self) -> None:
        if self.compiler_id not in ELIDED_UP_TO:
            assert False, f'{self.compiler_id}is not supported yet.'

        if self.compiler_id == 'GNU' and self.sanitizes_addresses:
            pytest.skip('With AddressSanitizer, GNU keeps calls that it removes otherwise, even for a composition of length 1.')

    def objfile_path(self, length: int) -> pathlib.Path:
        """
        Return where the object file of a composition of length `length` is written.
        """
        return self.output / f'{self.target}.{length}.o'

    def log(self, length: int) -> pathlib.Path:
        """
        Return the file that holds what the compiler wrote when compiling a composition of length `length`.
        """
        return self.objfile_path(length).with_suffix('.log')

    def objfile(self, length: int) -> pathlib.Path:
        """
        Return the object file of a composition of length `length`.

        .. note::

            It is compiled if it was not yet.
        """
        if length not in self.objfiles:
            objfile = self.objfile_path(length)

            self.output.mkdir(parents=True, exist_ok=True)

            with self.log(length).open('w+') as log:
                logging.info(f'Compiling for {length!r} using log file {self.log(length)!r}.')

                subprocess.check_call(
                    args=[*self.command, f'-D{LENGTH_MACRO}={length}', '-o', str(objfile)],
                    cwd=self.directory,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )

            self.objfiles[length] = objfile

        return self.objfiles[length]

    def collect(self, length: int) -> list[Remark]:
        """
        Collect what the compiler reports about the calls that it inlined, and about those that it did not inline,
        when compiling a composition of length `length`.

        For Clang, this is what it writes with::

            -Rpass=inline -Rpass-missed=inline
        """
        if not self.reports_inlining:
            raise NotImplementedError(f'Collecting what {self.compiler_id} inlines is not implemented.')

        assert self.objfile(length).exists()

        with self.log(length).open(encoding='utf-8') as log:
            remarks = [remark for line in log if (remark := Remark.parse(line)) is not None]

        assert remarks, f'{self.log(length)} does not report any call.'

        return remarks

    def tuple_destructors_not_inlined(self, length: int) -> dict[int, Remark]:
        """
        Return what the compiler reports about the destructors of tuples that it did not inline into the code that
        composes the senders, for a composition of length `length`.
        """
        last: dict[int, Remark] = {}

        for remark in self.collect(length):
            if (callee := get_composition_length_from(remark.callee)) is not None and get_composition_length_from(remark.caller) is None:
                last[callee] = remark

        return {callee: remark for callee, remark in last.items() if not remark.inlined}

class TestMoveElision:
    @pytest.fixture(scope='class')
    @classmethod
    def compile_commands(cls) -> list[dict[str, str]]:
        with (pathlib.Path(os.environ['CMAKE_BINARY_DIR']) / 'compile_commands.json').open(encoding='utf-8') as fin:
            return json.load(fin)

    @pytest.fixture(scope='class')
    @classmethod
    def composition(cls, compile_commands: list[dict[str, str]]) -> Composition:
        target = os.environ['TARGET_NAME']

        return Composition(
            cmake_file_api=FileAPI(cmake_build_directory=pathlib.Path(os.environ['CMAKE_BINARY_DIR'])),
            compile_commands=compile_commands,
            build=pathlib.Path(os.environ['CMAKE_BINARY_DIR']),
            target=target,
            output=pathlib.Path(os.environ['CMAKE_CURRENT_BINARY_DIR']) / f'{target}.lengths',
        )

    def test_moves_are_optimized_away(self, composition: Composition) -> None:
        """
        Check that the moves are optimized away for compositions of length up to the value encoded
        in :py:obj:`ELIDED_UP_TO`, and that they are not for the next length.
        """
        composition.may_skip()

        EXPECTED: typing.Final[int] = ELIDED_UP_TO[composition.compiler_id][composition.build_type]

        for length in range(1, EXPECTED + 1):
            assert not reference_counting(composition.objfile(length))

        assert reference_counting(composition.objfile(EXPECTED + 1))

    def test_tuple_destructors(self, composition: Composition) -> None:
        """
        Find the shortest composition for which the destructor of some tuple is not inlined, and the lengths of
        the tuples that are concerned (see `tuple_length`). The longer the tuple, the more its destructor destroys, and
        the more inlining it costs. Such a destructor checks at run time whether to decrement a reference count, hence
        the moves cannot be optimized away from there on. They may stop being optimized away earlier, for another reason.

        This is found in two ways. The object files tell it for any compiler. What the compiler reports tells it along
        with the reason, for the compilers for which `Composition.collect` is implemented.
        """
        composition.may_skip()

        EXPECTED: typing.Final[int] = ELIDED_UP_TO[composition.compiler_id][composition.build_type]

        # An object file defines the destructors that are not inlined.
        IS_DESTRUCTOR_PRESENT: dict[int, list[tuple[int, Symbol]]] = {
            composition_length: [
                (tuple_destructor_length, function)
                for function in read_symbols(objfile=composition.objfile(length=composition_length)).functions
                if (tuple_destructor_length := get_composition_length_from(function.demangled)) is not None]
            for composition_length in range(1, EXPECTED + 2)
        }

        # The list of symbols related to a tuple destructor may contain duplicates.
        # These duplicates are required to demangle to the same value.
        # Such duplicates may happen e.g. when using the Itanium C++ ABI; 3 destructors
        # that demangle to the same value may appear:
        #   1. deleting
        #   2. base object
        #   3. complete object
        # See also https://itanium-cxx-abi.github.io/cxx-abi/abi.html.
        for destructors in IS_DESTRUCTOR_PRESENT.values():
            for destructor in destructors:
                for other in destructors:
                    if destructor == other:
                        continue
                    assert destructor[1].demangled == other[1].demangled

        # If we cannot find a tuple destructor, it's been inlined.
        for composition_length, destructors in IS_DESTRUCTOR_PRESENT.items():
            logging.info(f'For composition length {composition_length!r}, the composition length deduced from the presence of a tuple destructor is {destructors!r}.')
            if composition_length <= EXPECTED:
                assert not destructors
            else:
                assert destructors

        if not composition.reports_inlining:
            logging.warning(f'The compiler {composition.compiler_id!r} does not report inlining.')
            return

        for composition_length, destructors in IS_DESTRUCTOR_PRESENT.items():
            remarks = [
                remark
                for remark in composition.collect(length=composition_length)
                if TUPLE_DESTRUCTOR.fullmatch(remark.callee)
            ]

            # Every sender but the last one is a temporary, hence the composition destroys a tuple of each shorter
            # length, and the compiler reports about each of their destructors.
            callees = {callee for remark in remarks if (callee := get_composition_length_from(function=remark.callee))}

            logging.info(f'For a composition length {composition_length}, callees lengths are {callees!r}.')

            assert callees == set(range(1, composition_length))

            missed = composition.tuple_destructors_not_inlined(length=composition_length)

            logging.info(f'Missed inlining are {missed!r}.')

            # A destructor that is not inlined is defined. If some are defined, one of them is called by the code
            # that composes the senders.
            assert set(missed) <= {destructor[0] for destructor in destructors}
            assert bool(missed) == bool(destructors)

            for callee, remark in sorted(missed.items()):
                logging.info(
                    f'For a composition of length {composition_length}, the destructor of the tuple of length {callee} is not'
                    f' inlined into\n\t{remark.caller}\nfor which the compiler reports a cost of {remark.cost} and'
                    f' a threshold of {remark.threshold}.',
                )
