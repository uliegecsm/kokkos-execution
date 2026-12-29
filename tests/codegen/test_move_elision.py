"""
Check whether moves implied by the composition of senders are optimized away by compilers
-----------------------------------------------------------------------------------------

Composing sender adaptors recursively moves their child sender trees.

Consequently, a functor stored in a sender is also moved multiple times
while the sender composition is constructed.

For functors containing :code:`Kokkos::View` members,
moving a view transfers its ownership and leaves the moved-from view untracked.
Consequently, the moved-from :code:`Kokkos::View` destructor is trivial, since there is no reference counting involved.

In an optimized build, the compiler is thus expected to elide/eliminate intermediate moves and destructions
implied by the sender composition.

This test inspects the generated object files resulting from constructing increasingly longer sender compositions.
The goal is to check up to what composition length a compiler is able to optimize the moves away.

For each composition length:
* :py:meth:`TestMoveElision.test_moves_are_optimized_away` looks for :py:obj:`REFERENCE_COUNTING`
  among the undefined symbols. Indeed, the :code:`increment` and :code:`decrement` functions of the
  :code:`Kokkos::Impl::SharedAllocationRecord` are declared in a :code:`Kokkos` header but compiled
  in a separate translation unit. Absence indicates that reference-counting code did not survive optimisation.
* :py:meth:`TestMoveElision.test_tuple_destructors` looks at :py:obj:`TUPLE_DESTRUCTOR`
  among the functions in the symbol table. Indeed, composing sender adaptors nests the underlying
  tag/data/child tuples. Intermediate temporaries are destroyed. If the compiler inlines, it can prove
  that views have been moved from and their destructors must not call :code:`decrement`.

Both tests provide complementary evidence for the same optimization threshold below which
a compiler is able to optimize the moves away (see :py:obj:`ELIDED_UP_TO`).
The composition length threshold depends on the compiler version, dependencies, and build options.
"""

import concurrent.futures
import json
import logging
import os
import pathlib
import shlex
import subprocess
import typing

import pytest
import regex

from tests.codegen import symbols
from tests.codegen.remarks import base, clang, gcc
from tests.utils.cmake import FileAPI

LENGTH_MACRO: typing.Final[str] = 'COMPOSITION_LENGTH'
"""
The macro that sets the length of the composition in ``tests/codegen/test_move_elision.cpp``.
"""

ELIDED_UP_TO: typing.Final[dict[str, dict[str, int]]] = {
    'Clang': {'Release': 4},
    'GNU': {'Release': 9},
    'IntelLLVM': {'Release': 9},
}
"""
The length of the longest composition for which the moves are optimized away, as they are for every shorter one,
per compiler and per build type.
"""

INLINING_REMARKS: typing.Final[dict[str, tuple[str, ...]]] = {
    'Clang': ('-fsave-optimization-record=yaml', '-foptimization-record-passes=inline'),
    'IntelLLVM': ('-fsave-optimization-record=yaml', '-foptimization-record-passes=inline'),
    # For GCC, we artificially decrease the threshold above which a function is not inlined, so that
    # we don't need to compile too many candidates. The parsing of the optimization record is also quite
    # expensive, so the fewer the candidates, the quicker the test.
    'GNU': ('-fsave-optimization-record', '-finline-limit=80'),
}
"""
The options with which a compiler reports inlining decisions, in the format that :py:meth:`Composition.collect` reads.
"""

REFERENCE_COUNTING: typing.Final[regex.Pattern[str]] = regex.compile(
    r'SharedAllocationRecord<void, void>::(?P<operation>increment|decrement)\(',
)
"""
The function that counts the references to a :code:`Kokkos` allocation, demangled.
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

def get_composition_length_from(function: str) -> int | None:
    """
    If `function` matches :py:obj:`TUPLE_DESTRUCTOR`, the length of the composition
    is deduced from the number of nested :py:obj:`PARALLEL_FOR_SENDER`.
    """
    if TUPLE_DESTRUCTOR.fullmatch(function) is None:
        return None
    return 1 + function.count(PARALLEL_FOR_SENDER)

def reference_counting(objfile: pathlib.Path) -> tuple[symbols.Symbol, ...]:
    """
    Return the undefined symbols in `objfile` that reference the increment
    or decrement operations of :code:`Kokkos::Impl::SharedAllocationRecord`.
    """
    SYMBOLS: typing.Final[symbols.Symbols] = symbols.read_symbols(objfile)

    assert any(function.demangled.startswith(COMPOSE) for function in SYMBOLS.functions)

    return tuple(symbol for symbol in SYMBOLS.undefined if REFERENCE_COUNTING.search(symbol.demangled))

class Composition:
    """
    Compile ``tests/codegen/test_move_elision.cpp`` for any length of the composition, with the command of the build system.
    """
    def __init__(
        self, *,
        cmake_file_api: FileAPI,
        compile_commands: list[dict[str, str]],
        build: pathlib.Path,
        target: str,
        output: pathlib.Path,
    ) -> None:
        """
        The :py:attr:`command` is the one with which the build system, whose build tree is `build`,
        compiles the object library `target`.
        The object files and what the compiler writes go to the directory `output`.
        """
        self.target: typing.Final = target
        self.output: typing.Final = output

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

        # In our CI, we cannot use ccache, because it does not restore the optimization reports.
        # See https://github.com/ccache/ccache/issues/1900.
        launcher = ''

        self.command: typing.Final[tuple[str, ...]] = (
            *(x for x in launcher.split(';') if x),
            *self.strip(shlex.split(s=commands[0]['command'])),
            *INLINING_REMARKS.get(self.compiler_id, ()),
        )

        self.objfiles: dict[int, pathlib.Path] = {}

    @staticmethod
    def strip(arguments: list[str]) -> list[str]:
        """
        Remove from `arguments` what is specific to the object file of the build system.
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
            raise NotImplementedError(f'{self.compiler_id} is not supported yet.')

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

    def report(self, length: int) -> pathlib.Path:
        """
        Return the file that holds the compiler optimization report.
        """
        match self.compiler_id:
            case 'Clang' | 'IntelLLVM':
                return self.objfile_path(length).with_suffix('.opt.yaml')
            case 'GNU':
                return self.objfile_path(length).with_suffix('.cpp.opt-record.json.gz')
            case _:
                raise ValueError(self.compiler_id)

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

                CMD: typing.Final[tuple[str, ...]] = (
                    *self.command,
                    f'-D{LENGTH_MACRO}={length}',
                    '-o', str(objfile),
                )

                logging.info('Compiling length %d in %s (log %s)',
                            length, self.directory, self.log(length))
                logging.debug('Compiler command for length %d: %s',
                            length, shlex.join(CMD))

                subprocess.check_call(
                    args=CMD,
                    cwd=self.directory,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )

            self.objfiles[length] = objfile

        return self.objfiles[length]

    def collect(
        self,
        length: int,
        *,
        predicate: typing.Callable[[base.InliningRemark], bool] | None = None,
    ) -> typing.Sequence[base.InliningRemark]:
        """
        Collect what the compiler reports about inlining for a composition of length `length`.
        """
        assert self.reports_inlining
        assert self.objfile(length).exists()

        report = self.report(length)
        assert report.exists()

        match self.compiler_id:
            case 'GNU':
                return gcc.Report(path=report).parse(predicate=predicate)
            case 'Clang' | 'IntelLLVM':
                return clang.Report(path=report).parse(predicate=predicate)
            case _:
                raise NotImplementedError(self.compiler_id)

@pytest.mark.usefixtures('pre_compile')
class TestMoveElision:
    MAX_WORKERS: typing.Final[int] = 4

    @pytest.fixture(scope='class')
    @classmethod
    def compile_commands(cls) -> list[dict[str, str]]:
        with (pathlib.Path(os.environ['CMAKE_BINARY_DIR']) / 'compile_commands.json').open(encoding='utf-8') as fin:
            commands: list[dict[str, str]] = json.load(fin)
        return commands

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

    @pytest.fixture(scope='class')
    @classmethod
    def pre_compile(cls, composition: Composition) -> None:
        composition.may_skip()

        EXPECTED: typing.Final[int] = ELIDED_UP_TO[composition.compiler_id][composition.build_type]

        lengths = range(1, EXPECTED + 2)

        max_workers = min(len(lengths), cls.MAX_WORKERS)

        logging.info(f"Using {max_workers} workers to pre-compile all composition lengths.")

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            list(executor.map(composition.objfile, lengths))

    def test_moves_are_optimized_away(self, composition: Composition) -> None:
        """
        Check that the moves are optimized away for compositions of length up to the value encoded
        in :py:obj:`ELIDED_UP_TO`, and that they are not for the next length.
        """
        composition.may_skip()

        EXPECTED: typing.Final[int] = ELIDED_UP_TO[composition.compiler_id][composition.build_type]

        for length in range(1, EXPECTED + 1):
            logging.info(f'Checking that there is no reference counting left for a composition of length {length}.')
            assert not reference_counting(composition.objfile(length))

        found: typing.Final = reference_counting(composition.objfile(EXPECTED + 1))

        assert found
        assert len(found) == 1
        matched: typing.Final = REFERENCE_COUNTING.search(found[0].demangled)
        assert matched is not None
        assert matched.capturesdict()['operation'] == ['decrement']

    def test_tuple_destructors(self, composition: Composition) -> None:
        """
        Check whether the destructors of intermediate tuples are inlined.

        For each composition length, inspect the object file for out-of-line definitions of tuple destructors.

        .. note::

            The test assumes that finding an out-of-line tuple destructor definition means that the destructor was not inlined.
            That might not be guaranteed in general.

            For `Clang`, `GCC` and `IntelLLVM`, additionally inspecting the compiler's inlining remarks to identify
            the final inlining decision for each intermediate tuple destructor provides stronger evidence.
        """
        composition.may_skip()

        EXPECTED: typing.Final[int] = ELIDED_UP_TO[composition.compiler_id][composition.build_type]

        # An object file defines the destructors that are not inlined.
        IS_DESTRUCTOR_PRESENT: dict[int, list[tuple[int, symbols.Symbol]]] = {
            composition_length: [
                (tuple_destructor_length, function)
                for function in symbols.read_symbols(objfile=composition.objfile(length=composition_length)).functions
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
            assert len({symbol.demangled for _, symbol in destructors}) <= 1

        # At EXPECTED + 1, we expect at least one out-of-line definition to remain.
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
            remarks = composition.collect(length=composition_length, predicate=lambda remark: TUPLE_DESTRUCTOR.fullmatch(remark.callee) is not None)

            # Every sender but the last one is a temporary, hence the composition destroys a tuple of each shorter
            # length, and the compiler reports about each of their destructors.
            callees = {callee for remark in remarks if (callee := get_composition_length_from(function=remark.callee))}

            logging.info(f'For a composition length {composition_length}, callees lengths are {callees!r}.')

            assert callees == set(range(1, composition_length))

            # Keep remarks about the destructors of tuples that the compiler did not inline into the code that
            # composes the senders.
            last: dict[int, base.InliningRemark] = {}

            for remark in remarks:
                if (callee := get_composition_length_from(remark.callee)) is not None and get_composition_length_from(remark.caller) is None:
                    last[callee] = remark

            missed = {callee: remark for callee, remark in last.items() if not remark.inlined}

            logging.info(f'Missed inlining are {missed!r}.')

            # A destructor that is not inlined is defined. If some are defined, one of them is called by the code
            # that composes the senders.
            assert set(missed) <= {destructor[0] for destructor in destructors}
            assert bool(missed) == bool(destructors)

            for callee, remark in sorted(missed.items()):
                logging.info(
                    f'For a composition of length {composition_length}, the destructor of the tuple of length {callee} is not'
                    f' inlined into\n\t{remark.caller}\n.',
                )
                if isinstance(remark, clang.InliningRemark):
                    logging.info(f'The reason is that the compiler reports a cost of {remark.cost} and'
                        f' a threshold of {remark.threshold}.',
                    )
