"""
Copied from https://github.com/uliegecsm/reprospect/blob/48c15b9507b2f19d4f7a5f4d882cf4b998af9acf/reprospect/utils/cmake.py.
"""


import functools
import json
import pathlib
import typing

import cmake_file_api.kinds
import cmake_file_api.kinds.toolchains.v1
import cmake_file_api.reply.v1
import ijson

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
            configurations: list[CodemodelDict] = list(ijson.items(file, 'configurations.item'))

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
                    data: TargetDict = json.load(file)
                return data
        raise ValueError(f'Target {name!r} not found.')

    @functools.lru_cache(maxsize=128) # ruff:ignore[cached-instance-method]
    def compiler(self, toolchain: str) -> cmake_file_api.kinds.toolchains.v1.CMakeToolchainCompiler:
        """
        Retrieve the compiler for a given toolchain.
        """
        return cmake_file_api.kinds.toolchains.v1.CMakeToolchainCompiler.from_dict(self.toolchains[toolchain]['compiler'])
