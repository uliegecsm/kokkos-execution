#!/usr/bin/env python

import argparse
import json
import logging
import pathlib

import typeguard


@typeguard.typechecked
def on_or_off(value: str) -> bool:
    """
    Accept either `ON` or `OFF`.
    """
    match value:
        case 'ON':
            return True
        case 'OFF':
            return False
        case _:
            raise ValueError(f'Expecting ON or OFF but got \'{value}\'')

@typeguard.typechecked
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--kokkos-backends', type=str, required=True)
    parser.add_argument('--compiler-family', type=str, required=True)
    parser.add_argument('--dependencies', type=pathlib.Path, required=True)
    parser.add_argument('--cxxmodules', type=on_or_off, required=True)
    parser.add_argument('--kokkos-impl-async', type=on_or_off, required=True)
    parser.add_argument('--cxxstd', type=int, required=True)
    parser.add_argument('--dockerfile', type=pathlib.Path, required=True)
    parser.add_argument('--output', type=pathlib.Path, required=True)
    return parser.parse_args()

@typeguard.typechecked
def get_cxx_compiler_for(family: str) -> str:
    match family:
        case 'gnu':
            return 'g++'
        case 'clang':
            return 'clang++'
        case _:
            raise ValueError

@typeguard.typechecked
def install_cuda_requirements() -> str:
    """
    Requirements for the `CUDA` backend.
    """
    return """
RUN --mount=target=/requirements/requirements.tests.CUDA.txt,type=bind,source=requirements/requirements.tests.CUDA.txt <<EOF
    set -ex

    python -m pip install -r /requirements/requirements.tests.CUDA.txt
EOF
"""

@typeguard.typechecked
def install_hpx_requirements(*, compiler_family: str, dependencies: dict, cxxstd: int) -> str:
    """
    Requirements for the `HPX` backend.
    """
    hpx_ref = dependencies['github']['hpx']
    logging.info(f'Installing requirements for backend HPX (ref {hpx_ref}).')

    cmake_cxx_compiler = get_cxx_compiler_for(family=compiler_family)

    return f"""
ARG HPX_REF={hpx_ref}

RUN --mount=type=tmpfs,target=/tmp/build <<EOF
    set -ex

    # Headers-only libboost-dev because libboost-all-dev brings in libboost-mpi-dev that brings in libopenmpi-dev
    # that brings in an incomplete gcc-N toolchain that may break clang's libstdc++ reliance.
    # See also: https://github.com/TheHPXProject/hpx/blob/v1.11.0/docs/sphinx/manual/prerequisites.rst#software-and-libraries
    apt-helpers install-packages --update --clean --packages libhwloc-dev hwloc libasio-dev libboost-dev

    cd /tmp/build/

    wget https://github.com/STEllAR-GROUP/hpx/archive/refs/tags/v${{HPX_REF}}.tar.gz

    tar -xvf v${{HPX_REF}}.tar.gz

    cd hpx-${{HPX_REF}}/

    cmake -S . -B build \\
        -DCMAKE_BUILD_TYPE=Release \\
        -DCMAKE_C_COMPILER=should-not-be-needed \\
        -DCMAKE_CXX_COMPILER={cmake_cxx_compiler} \\
        -DCMAKE_CXX_EXTENSIONS=OFF \\
        -DHPX_WITH_CXX_STANDARD={cxxstd} \\
        -DHPX_WITH_EXAMPLES=OFF \\
        -DHPX_WITH_MALLOC=system \\
        -DHPX_WITH_NETWORKING=OFF \\
        -DHPX_WITH_TESTS=OFF \\
        -DHPX_WITH_UNITY_BUILD=OFF

    cmake --build build -j4
    cmake --install build --prefix=/opt/hpx-${{HPX_REF}}
EOF

ENV HPX_ROOT=/opt/hpx-${{HPX_REF}}
"""

@typeguard.typechecked
def main(*, dependencies: pathlib.Path, cxxstd: int, cxxmodules: bool, kokkos_impl_async: bool, kokkos_backends: str, dockerfile: pathlib.Path, output: pathlib.Path, compiler_family: str) -> None:
    with open(dependencies, encoding='utf-8') as f:
        deps = json.load(f)

    content: list[str] = []

    kokkos_cmake_configure: list[str] = []

    if kokkos_impl_async:
        kokkos_cmake_configure.append('-DKokkos_ENABLE_IMPL_ASYNC=ON')

    if cxxmodules:
        kokkos_cmake_configure.extend(('-GNinja', '-DKokkos_ENABLE_EXPERIMENTAL_CXX20_MODULES=ON'))

    for x in kokkos_backends.split(','):
        match x:
            case 'CUDA':
                content.append(install_cuda_requirements())
            case 'HPX':
                content.append(install_hpx_requirements(compiler_family=compiler_family, dependencies=deps, cxxstd=cxxstd))
            case _:
                logging.info(f'There is no requirement yet for Kokkos backend {x}.')

    output.write_text(dockerfile.read_text(encoding='utf-8').replace(
        'REPLACE_REQUIREMENTS_BACKEND', '\n'.join(content)).replace(
        'REPLACE_KOKKOS_CMAKE_CONFIGURE', ' '.join(kokkos_cmake_configure)), encoding='utf-8')

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main(**vars(parse_args()))
