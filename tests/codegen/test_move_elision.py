"""
Check, in object files, whether the moves implied by the composition of senders are optimized away.

``test_move_elision.cpp`` explains what is composed, and why this can only be seen in an object file. It is compiled
here for one length of the composition after the other, with the command of the build system. The length of
a composition is the number of sender adaptors that it chains.
"""

import collections.abc
import concurrent.futures
import dataclasses
import functools
import itertools
import json
import logging
import os
import pathlib
import shlex
import subprocess
import typing

import cmake_file_api.kinds
import cmake_file_api.kinds.toolchains.v1
import cmake_file_api.reply.v1
import cxxfilt
import elftools.elf.elffile
import elftools.elf.sections
import ijson
import pytest
import regex

# ADD PYTLINT/RUFF/... and others to the pre-commit!

CacheDict: typing.TypeAlias = dict[str, dict[str, typing.Any]]
"""
The CMake cache is a nested dictionary.

References:

* https://cmake.org/cmake/help/latest/manual/cmake-file-api.7.html#object-kind-cache
"""

ToolchainDict: typing.TypeAlias = dict[str, dict[str, typing.Any]]
"""
The CMake toolchain is a nested dictionary.

References:

* https://cmake.org/cmake/help/latest/manual/cmake-file-api.7.html#object-kind-toolchains
"""

CodemodelDict: typing.TypeAlias = dict[str, str | list[typing.Any]]
"""
The CMake code model is a dictionary.

References:

* https://cmake.org/cmake/help/latest/manual/cmake-file-api.7.html#object-kind-codemodel
"""

TargetDict: typing.TypeAlias = dict[str, typing.Any]
"""
The CMake target is a dictionary.

References:

* https://cmake.org/cmake/help/latest/manual/cmake-file-api.7.html#codemodel-version-2-target-object
"""

class FileAPI:
    """
    Retrieve information about the CMake buildsystem.

    References:

    * https://cmake.org/cmake/help/latest/manual/cmake-file-api.7.html
    * https://github.com/madebr/python-cmake-file-api.
    """
    CACHE_VERSION = 2
    TOOLCHAINS_VERSION = 1
    CODEMODEL_VERSION = 2

    def __init__(self, cmake_build_directory: pathlib.Path) -> None:
        self.reader = cmake_file_api.reply.v1.api.CMakeFileApiV1(build_path=cmake_build_directory)
        self.cmake_reply_path = cmake_build_directory / '.cmake' / 'api' / 'v1' / 'reply'

    @functools.cached_property
    def cache(self) -> CacheDict:
        """
        Retrieve the CMake cache.
        """
        cache_json = self.cmake_reply_path / self.reader.index().reply.stateless[cmake_file_api.kinds.kind.ObjectKind.CACHE, self.CACHE_VERSION].jsonFile

        with cache_json.open('rb') as file:
            entries = ijson.items(file, 'entries.item')
            return {
                entry['name']: {k: v for k, v in entry.items() if k != 'name'}
                for entry in entries
            }

    @functools.cached_property
    def toolchains(self) -> ToolchainDict:
        """
        Retrieve the toolchains information.
        """
        toolchains_json = self.cmake_reply_path / self.reader.index().reply.stateless[cmake_file_api.kinds.kind.ObjectKind.TOOLCHAINS, self.TOOLCHAINS_VERSION].jsonFile

        with toolchains_json.open('rb') as file:
            toolchains = ijson.items(file, 'toolchains.item')
            return {
                toolchain['language']: {k: v for k, v in toolchain.items() if k != 'language'}
                for toolchain in toolchains
            }

    @functools.cached_property
    def codemodel_configuration(self) -> CodemodelDict:
        """
        Retrieve the codemodel information, and extract the information available for the build configuration.

        This function assumes that there is only a single build configuration.
        """
        codemodel_json = self.cmake_reply_path / self.reader.index().reply.stateless[cmake_file_api.kinds.kind.ObjectKind.CODEMODEL, self.CODEMODEL_VERSION].jsonFile

        with codemodel_json.open('rb') as file:
            configurations = list(ijson.items(file, 'configurations.item'))

        assert len(configurations) == 1, "Handling of multiple CMake configurations not implemented."

        return configurations[0]

    @functools.lru_cache(maxsize=128) # ruff:ignore[cached-instance-method]
    def target(self, name: str) -> TargetDict:
        """
        Retrieve the information available for the target `name`.
        """
        for target in typing.cast(list[typing.Any], self.codemodel_configuration['targets']):
            if target['name'] == name:
                with (self.cmake_reply_path / target['jsonFile']).open() as file:
                    return json.load(file)
        raise ValueError(f'Target {name!r} not found.')

    @functools.lru_cache(maxsize=128) # ruff:ignore[cached-instance-method]
    def compiler(self, toolchain: str) -> cmake_file_api.kinds.toolchains.v1.CMakeToolchainCompiler:
        """
        Retrieve the compiler for a given toolchain.
        """
        return cmake_file_api.kinds.toolchains.v1.CMakeToolchainCompiler.from_dict(self.toolchains[toolchain]['compiler'])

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
+
+INLINING_REMARK: typing.Final[regex.Pattern[str]] = regex.compile(
+    r"remark: '(?P<callee>[^']+)' (?P<missed>not )?inlined into '(?P<caller>[^']+)'"
+    r'(?:.*?\(cost=(?P<cost>-?\d+), threshold=(?P<threshold>-?\d+)\))?',
+)
+"""
+What a compiler reports about a call when it is run with `INLINING_REMARKS`. A typical line looks like::
+
+    <file>:<line>:<column>: remark: '<callee>' not inlined into '<caller>' because too costly to inline (cost=325, threshold=325) [-Rpass-missed=inline]
+
+The names are mangled. The cost and the threshold are missing when the decision does not depend on them.
+"""
+
+REFERENCE_COUNTING: typing.Final[regex.Pattern[str]] = regex.compile(
+    r'SharedAllocationRecord<void, void>::(?:increment|decrement)\(',
+)
+"""
+The functions that count the references to a Kokkos allocation, demangled.
+"""
+
+COMPOSE: typing.Final[str] = 'Tests::Codegen::compose('
+"""
+The function that composes the senders, demangled.
+"""
+
+TUPLE_DESTRUCTOR: typing.Final[regex.Pattern[str]] = regex.compile(
+    r'stdexec::__tup::__tuple<Kokkos::Execution::parallel_for_t, .*>::~__tuple\(\)',
+)
+"""
+The destructor of the tuple from which a ``parallel_for`` sender derives, demangled. The tuple holds the tag, the data
+and the child of the sender.
+"""
+
+PARALLEL_FOR_SENDER: typing.Final[str] = 'Kokkos::Execution::Impl::ParallelForSender<'
+"""
+How the type of a ``parallel_for`` sender starts, demangled.
+"""
+
+
+@functools.cache
+def demangle(symbol: str) -> str:
+    """
+    Demangle `symbol`. A symbol that cannot be demangled is returned as is.
+    """
+    try:
+        return cxxfilt.demangle(symbol)
+    except cxxfilt.InvalidName:
+        return symbol
+
+
+def tuple_length(function: str) -> int | None:
+    """
+    If `function` is the destructor of the tuple of a ``parallel_for`` sender, return the length of that tuple, which is
+    the length of the composition that made the sender. Otherwise, return nothing.
+
+    The destructor of a tuple of length ``n`` destroys ``n`` functors, one per sender adaptor.
+    """
+    if TUPLE_DESTRUCTOR.fullmatch(function) is None:
+        return None
+    return 1 + function.count(PARALLEL_FOR_SENDER)
+
+
+@dataclasses.dataclass(frozen=True, kw_only=True)
+class Symbols:
+    """
+    The symbols of an object file, demangled.
+    """
+
+    functions: tuple[str, ...]
+    """
+    The functions that the object file defines. A function that is inlined wherever it is called is not one of them.
+    """
+
+    undefined: tuple[str, ...]
+    """
+    The symbols that the object file references and that another object file must define.
+    """
+
+
+@functools.cache
+def read_symbols(objfile: pathlib.Path) -> Symbols:
+    """
+    Read the symbol table of `objfile`, which must be a relocatable ELF object file.
+
+    References:
+
+    * https://github.com/eliben/pyelftools
+    """
+    functions: list[str] = []
+    undefined: list[str] = []
+
+    with objfile.open('rb') as stream:
+        elf = elftools.elf.elffile.ELFFile(stream)
+
+        if elf.header['e_type'] != 'ET_REL':
+            raise ValueError(f'{objfile} is not a relocatable object file.')
+
+        symtab = elf.get_section_by_name('.symtab')
+
+        if not isinstance(symtab, elftools.elf.sections.SymbolTableSection):
+            raise TypeError(f'{objfile} has no symbol table.')
+
+        for symbol in symtab.iter_symbols():
+            if not symbol.name:
+                continue
+            if symbol['st_shndx'] == 'SHN_UNDEF':
+                undefined.append(demangle(symbol.name))
+            elif symbol['st_info']['type'] == 'STT_FUNC':
+                functions.append(demangle(symbol.name))
+
+    return Symbols(functions=tuple(functions), undefined=tuple(undefined))
+
+
+def reference_counting(objfile: pathlib.Path) -> list[str]:
+    """
+    Return the functions that count the references to a Kokkos allocation and that `objfile` references.
+
+    Such a reference is a call that the optimizer could not remove.
+    """
+    symbols = read_symbols(objfile)
+
+    assert any(function.startswith(COMPOSE) for function in symbols.functions), (
+        f'{objfile} does not define {COMPOSE[:-1]}, thus there is nothing to check.'
+    )
+
+    return sorted(symbol for symbol in symbols.undefined if REFERENCE_COUNTING.search(symbol))
+
+
+def assert_reference_counting(objfile: pathlib.Path, *, present: bool) -> None:
+    """
+    Assert that `objfile` references the functions that count the references to a Kokkos allocation if `present`,
+    and that it does not reference any of them otherwise.
+    """
+    references = reference_counting(objfile)
+
+    if present:
+        assert references, f'{objfile} was expected to reference reference counting functions, but does not.'
+    else:
+        assert not references, (
+            f'{objfile} references reference counting functions, thus some moves were not optimized away:\n\t'
+            + '\n\t'.join(references)
+        )
+
+
+def tuple_destructors(objfile: pathlib.Path) -> list[int]:
+    """
+    Return the lengths of the tuples (see `tuple_length`) whose destructor `objfile` defines.
+
+    The object file defines such a destructor if and only if the compiler did not inline it in some place.
+    """
+    lengths = {tuple_length(function) for function in read_symbols(objfile).functions}
+
+    return sorted(length for length in lengths if length is not None)
+
+
+@dataclasses.dataclass(frozen=True, kw_only=True)
+class Remark:
+    """
+    What the compiler reports about a call that it inlined, or that it did not inline.
+    """
+
+    callee: str
+    """
+    The function that is called, demangled.
+    """

-    def collect(self, name: str, cmake_file_api: FileAPI, compile_commands: dict) -> str:
+    caller: str
+    """
+    The function that calls it, demangled.
+    """
+
+    inlined: bool
+    """
+    Whether the compiler inlined the call.
+    """
+
+    cost: int | None = None
+    """
+    The cost that the compiler assigns to inlining the call, if it reports one.
+    """
+
+    threshold: int | None = None
+    """
+    The cost from which the compiler does not inline the call, if it reports one.
+    """
+
+    @classmethod
+    def parse(cls, line: str) -> typing.Self | None:
+        """
+        Read a line of what the compiler wrote. Return nothing if the line is not about a call (see `INLINING_REMARK`).
+        """
+        if (matched := INLINING_REMARK.search(line)) is None:
+            return None
+
+        return cls(
+            callee=demangle(matched['callee']),
+            caller=demangle(matched['caller']),
+            inlined=matched['missed'] is None,
+            cost=None if matched['cost'] is None else int(matched['cost']),
+            threshold=None if matched['threshold'] is None else int(matched['threshold']),
+        )
+
+
+class Composition:
+    """
+    Compile ``test_move_elision.cpp`` for any length of the composition, with the command of the build system.
+    """
+
+    def __init__(
+        self,
+        *,
+        cmake_file_api: FileAPI,
+        compile_commands: list[dict[str, str]],
+        build: pathlib.Path,
+        target: str,
+        output: pathlib.Path,
+    ) -> None:
+        """
+        The command is the one with which the build system, whose build tree is `build`, compiles the object library
+        `target`. The object files and what the compiler writes go to the directory `output`.
+        """
+        self.target = target
+        self.output = output
+
+        compiler = cmake_file_api.toolchains['CXX']['compiler']
+
+        self.compiler_id: str = compiler['id']
+        self.build_type: str = cmake_file_api.cache['CMAKE_BUILD_TYPE']['value']
+
+        logging.info(f'CXX compiler is {self.compiler_id} {compiler["version"]} ({compiler["path"]}).')
+
+        # The file API gives the object file relative to the top of the build tree. The compile commands give it either
+        # like that or as an absolute path, depending on the generator.
+        artifacts = {
+            os.path.normpath(build / artifact['path']) for artifact in cmake_file_api.target(name=target)['artifacts']
+        }
+
+        commands = [command for command in compile_commands if os.path.normpath(build / command['output']) in artifacts]
+
+        assert len(commands) == 1, f'Expecting one compile command for target {target!r} but found {len(commands)}.'
+
+        self.directory = commands[0]['directory']
+
+        # The compile commands do not include the launcher.
+        launcher = cmake_file_api.cache.get('CMAKE_CXX_COMPILER_LAUNCHER', {}).get('value', '')
+
+        self.command: list[str] = [
+            *(x for x in launcher.split(';') if x),
+            *self.strip(shlex.split(s=commands[0]['command'])),
+            *INLINING_REMARKS.get(self.compiler_id, ()),
+        ]
+
+        logging.info(
+            f'A composition of length <n> is compiled in {self.directory} with:'
+            f'\n\t{shlex.join(self.command)} -D{LENGTH_MACRO}=<n> -o {self.objfile_path("<n>")}',
+        )
+
+        self.objfiles: dict[int, pathlib.Path] = {}
+
+    @staticmethod
+    def strip(arguments: list[str]) -> list[str]:
+        """
+        Remove from `arguments` what is specific to the object file of the build system, namely its path, its name
+        in the dependency file, the path of the latter, and the length of the composition.
+        """
+        kept: list[str] = []
+        lengths = outputs = 0
+        skip = False
+
+        for argument in arguments:
+            if skip:
+                skip = False
+            elif argument == '-o':
+                outputs += 1
+                skip = True
+            elif argument in {'-MT', '-MQ', '-MF'}:
+                skip = True
+            elif argument.startswith(f'-D{LENGTH_MACRO}='):
+                lengths += 1
+            else:
+                kept.append(argument)
+
+        assert outputs == 1, f'Expecting one output in {arguments} but found {outputs}.'
+        assert lengths == 1, f'Expecting one definition of {LENGTH_MACRO} in {arguments} but found {lengths}.'
+
+        return kept
+
+    @property
+    def sanitizes_addresses(self) -> bool:
+        """
+        Whether the object files are instrumented by AddressSanitizer.
+        """
+        return any(x.startswith('-fsanitize=') and 'address' in x for x in self.command)
+
+    @property
+    def reports_inlining(self) -> bool:
+        """
+        Whether `collect` is implemented for the compiler.
+        """
+        return self.compiler_id in INLINING_REMARKS
+
+    def objfile_path(self, length: int | str) -> pathlib.Path:
+        """
+        Return where the object file of a composition of length `length` is written.
+        """
+        return self.output / f'{self.target}.{length}.o'
+
+    def log(self, length: int) -> pathlib.Path:
         """
-        Run the compile command, with::
+        Return the file that holds what the compiler wrote when compiling a composition of length `length`.
+        """
+        return self.objfile_path(length).with_suffix('.log')
+
+    def objfile(self, length: int) -> pathlib.Path:
+        """
+        Return the object file of a composition of length `length`. It is compiled if it was not yet.

-            -Rpass-missed=inline -Rpass=inline
+        This may be called from several threads, for different lengths.
         """
-        target = cmake_file_api.target(name=name)
-        logging.info(target)
+        if length not in self.objfiles:
+            objfile = self.objfile_path(length)
+
+            self.output.mkdir(parents=True, exist_ok=True)
+
+            with self.log(length).open('w') as log:
+                status = subprocess.run(
+                    args=[*self.command, f'-D{LENGTH_MACRO}={length}', '-o', str(objfile)],
+                    cwd=self.directory,
+                    stdout=log,
+                    stderr=subprocess.STDOUT,
+                    check=False,
+                )
+
+            if status.returncode != 0:
+                # The compiler may have a lot to say. The beginning is usually enough.
+                with self.log(length).open() as log:
+                    beginning = ''.join(itertools.islice(log, 50))

-        path = target['artifacts'][0]['path']
+                pytest.fail(
+                    f'Compiling a composition of length {length} failed, see {self.log(length)}, which starts with:'
+                    f'\n{beginning}',
+                )

-        logging.info(path)
+            self.objfiles[length] = objfile

-        command = [x for x in compile_commands if x['output'] == path]
-        assert len(command) == 1
+        return self.objfiles[length]

-        logging.info(command[0])
+    def compile(self, lengths: collections.abc.Iterable[int]) -> None:
+        """
+        Compile the compositions of the given `lengths` that were not compiled yet, several at a time.
+        """
+        with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
+            # Going through the results raises the first error, if any.
+            list(executor.map(self.objfile, lengths))

-        launcher = cmake_file_api.cache['CMAKE_CXX_COMPILER_LAUNCHER']['value']
+    def elided_up_to(self, *, longest: int) -> int:
+        """
+        Return the length of the longest composition for which the moves are optimized away, as they are for every
+        shorter one. Compositions of a length above `longest` are not tried.
+        """
+        lengths = range(1, longest + 1)

-        cmd = shlex.split(s=launcher) + shlex.split(s=command[0]['command']) + ['-Rpass-missed=inline', '-Rpass=inline']
+        self.compile(lengths)

-        output: pathlib.Path = pathlib.Path(os.environ['CMAKE_CURRENT_BINARY_DIR']) / f'{name}.log'
+        return next((length - 1 for length in lengths if reference_counting(self.objfile(length))), longest)

-        logging.info(f'Compiling target {name} with:\n\t{cmd}\nand dumping into:\n\t{output}')
+    def collect(self, length: int) -> list[Remark]:
+        """
+        Collect what the compiler reports about the calls that it inlined, and about those that it did not inline,
+        when compiling a composition of length `length`. For Clang, this is what it writes with::

-        with open(output, 'w+') as out:
-            subprocess.check_call(args=cmd, cwd=command[0]['directory'], stdout=out, stderr=subprocess.STDOUT)
+            -Rpass=inline -Rpass-missed=inline
+        """
+        if not self.reports_inlining:
+            raise NotImplementedError(f'Collecting what {self.compiler_id} inlines is not implemented.')

-        # We are looking for:
-        #   * 'not inlined into'
-        #   * 'inlined into'
-        # A typical line looks like:
-        #   /opt/.../Kokkos_SharedAlloc.hpp:632:30: remark: '__clang_call_terminate' not inlined into 'mangled-symbol-A' because it should never be inlined (cost=never): noinline function attribute [-Rpass-missed=inline]
-        PATTERN: typing.Final[regex.Pattern] = r'[a-zA-Z0-9._/]+: remark: \'(.*)\' not inlined into \'([a-zA-Z0-9._$]+)'
-        with open(output) as out:
-            for line in out:
-                if 'not inlined into' in line:
-                    line = line.lstrip()
-                    print(line)
-                    if (matched := regex.search(pattern=PATTERN, string=line)) is not None:
-                        print("HOURRAY")
-                        print(matched.groups())
-                        for symbol in matched.groups():
-                            print(subprocess.check_output(args=('llvm-cxxfilt', '--types', symbol)).decode().strip())
+        self.objfile(length)

-    def test(self, cmake_file_api: FileAPI, compile_commands: dict) -> None:
-        cxx_compiler = cmake_file_api.toolchains['CXX']['compiler']
+        with self.log(length).open() as log:
+            remarks = [remark for line in log if (remark := Remark.parse(line)) is not None]

-        logging.info(f'CXX compiler is:\n\t{cxx_compiler}')
+        assert remarks, f'{self.log(length)} does not report any call.'

-        match cxx_compiler['id']:
-            case 'Clang':
-                self.collect(name='tests_codegen_move_elision.4', cmake_file_api=cmake_file_api, compile_commands=compile_commands)
-            case _:
-                raise ValueError(cxx_compiler)
+        return remarks
+
+    def tuple_destructors_not_inlined(self, length: int) -> dict[int, Remark]:
+        """
+        Return what the compiler reports about the destructors of tuples that it did not inline into the code that
+        composes the senders, for a composition of length `length`. They are given per length of the tuple (see
+        `tuple_length`).
+
+        The destructor of a tuple also destroys the tuple of the child sender. Whether that one is inlined into the
+        destructor of the longer tuple does not matter by itself, hence such reports are left out.
+
+        When the caller is inlined in turn, the compiler decides again, for the new caller. The last report tells
+        what became of the call.
+        """
+        last: dict[int, Remark] = {}
+
+        for remark in self.collect(length):
+            if (callee := tuple_length(remark.callee)) is not None and tuple_length(remark.caller) is None:
+                last[callee] = remark
+
+        return {callee: remark for callee, remark in last.items() if not remark.inlined}
+
+
+class TestMoveElision:
+    @pytest.fixture(scope='class')
+    @classmethod
+    def cmake_file_api(cls) -> FileAPI:
+        return FileAPI(cmake_build_directory=pathlib.Path(os.environ['CMAKE_BINARY_DIR']))
+
+    @pytest.fixture(scope='class')
+    @classmethod
+    def compile_commands(cls) -> list[dict[str, str]]:
+        with (pathlib.Path(os.environ['CMAKE_BINARY_DIR']) / 'compile_commands.json').open(encoding='utf-8') as fin:
+            return json.load(fin)
+
+    @pytest.fixture(scope='class')
+    @classmethod
+    def composition(cls, cmake_file_api: FileAPI, compile_commands: list[dict[str, str]]) -> Composition:
+        target = os.environ['TARGET_NAME']
+
+        return Composition(
+            cmake_file_api=cmake_file_api,
+            compile_commands=compile_commands,
+            build=pathlib.Path(os.environ['CMAKE_BINARY_DIR']),
+            target=target,
+            output=pathlib.Path(os.environ['CMAKE_CURRENT_BINARY_DIR']) / f'{target}.lengths',
+        )
+
+    @pytest.fixture(scope='class')
+    @classmethod
+    def expected(cls, composition: Composition) -> int:
+        """
+        The length of the longest composition for which the moves are expected to be optimized away (see
+        `ELIDED_UP_TO`).
+
+        The compositions are compiled up to the first one for which the moves are not expected to be optimized away.
+        """
+        if composition.compiler_id == 'GNU' and composition.sanitizes_addresses:
+            pytest.skip('With AddressSanitizer, GNU keeps calls that it removes otherwise, even for a composition of length 1.')
+
+        try:
+            expected = ELIDED_UP_TO[composition.compiler_id][composition.build_type]
+        except KeyError:
+            pytest.skip(f'Nothing is expected from {composition.compiler_id} in a {composition.build_type} build.')
+
+        longest = expected + 1
+        measured = composition.elided_up_to(longest=longest)
+
+        logging.info(
+            f'The moves are optimized away for the compositions of length up to {measured}'
+            f'{", which is the longest that was tried" if measured == longest else ""}. '
+            f'The expected length is {expected}.',
+        )
+
+        return expected
+
+    def test_moves_are_optimized_away(self, composition: Composition, expected: int) -> None:
+        """
+        The moves are optimized away for the compositions of length up to `expected`, and they are not for the next one.
+        """
+        for length in range(1, expected + 1):
+            assert_reference_counting(composition.objfile(length), present=False)
+
+        assert_reference_counting(composition.objfile(expected + 1), present=True)
+
+    def test_tuple_destructors(self, composition: Composition, expected: int) -> None:
+        """
+        Find the shortest composition for which the destructor of some tuple is not inlined, and the lengths of
+        the tuples that are concerned (see `tuple_length`). The longer the tuple, the more its destructor destroys, and
+        the more inlining it costs. Such a destructor checks at run time whether to decrement a reference count, hence
+        the moves cannot be optimized away from there on. They may stop being optimized away earlier, for another reason.
+
+        This is found in two ways. The object files tell it for any compiler. What the compiler reports tells it along
+        with the reason, for the compilers for which `Composition.collect` is implemented.
+        """
+        lengths = range(1, expected + 2)
+
+        # An object file defines the destructors that are not inlined.
+        defined = {length: tuple_destructors(composition.objfile(length)) for length in lengths}
+
+        for length in range(1, expected + 1):
+            assert not defined[length], (
+                f'For a composition of length {length}, the destructors of the tuples of lengths {defined[length]}'
+                ' are not inlined.'
+            )
+
+        logging.info(
+            f'For a composition of length {expected + 1}, '
+            + (
+                f'the destructors of the tuples of lengths {defined[expected + 1]} are not inlined.'
+                if defined[expected + 1]
+                else 'the destructor of every tuple is inlined.'
+            ),
+        )
+
+        if not composition.reports_inlining:
+            return
+
+        for length in lengths:
+            # Every sender but the last one is a temporary, hence the composition destroys a tuple of each shorter
+            # length, and the compiler reports about each of their destructors.
+            callees = {callee for remark in composition.collect(length) if (callee := tuple_length(remark.callee))}
+
+            assert callees == set(range(1, length))
+
+            missed = composition.tuple_destructors_not_inlined(length)
+
+            # A destructor that is not inlined is defined. If some are defined, one of them is called by the code
+            # that composes the senders.
+            assert set(missed) <= set(defined[length])
+            assert bool(missed) == bool(defined[length])
+
+            for callee, remark in sorted(missed.items()):
+                logging.info(
+                    f'For a composition of length {length}, the destructor of the tuple of length {callee} is not'
+                    f' inlined into\n\t{remark.caller}\nfor which the compiler reports a cost of {remark.cost} and'
+                    f' a threshold of {remark.threshold}.',
+                )
