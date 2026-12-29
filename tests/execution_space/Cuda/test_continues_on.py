import logging
import pathlib
import sys

import pytest
from reprospect.testing import CMakeAwareTestCase
from reprospect.tools import nsys
from reprospect.utils import environment

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

class TestNSYS(CMakeAwareTestCase):
    @pytest.fixture
    def report(self) -> nsys.Report:
        with nsys.Cacher() as cacher:
            command = nsys.Command(
                executable=self.executable,
                output=self.cwd / self.executable.name,
                nvtx_capture='continues_on',
                args=(
                    f'--kokkos-tools-libs={self.KOKKOS_TOOLS_NVTX_CONNECTOR_LIB}',
                ),
            )
            entry = cacher.run(command=command, cwd=self.cwd)

            return nsys.Report(db=cacher.export_to_sqlite(command=command, entry=entry))

    @classmethod
    @override
    def get_target_name(cls) -> str:
        return 'tests_execution_space_Cuda_continues_on'

    KOKKOS_TOOLS_NVTX_CONNECTOR_LIB = environment.EnvironmentField(converter=pathlib.Path)

    def test(self, report: nsys.Report) -> None:
        with report:
            api = report.get_events(table='CUPTI_ACTIVITY_KIND_RUNTIME', accessors=('continues_on',))
            logging.info(f'The sequence of CUDA runtime API calls is:\n{api["name"]}')
            assert api['name'].apply(nsys.strip_cuda_api_suffix).tolist() == [
                # Allocation of the view, copy of the header, memory initialization.
                'cudaMalloc',
                'cudaMemcpyAsync',
                'cudaMemsetAsync',
                # Copy of the desul lock arrays, see also
                # https://github.com/kokkos/kokkos/blob/353dc1aa2f172af2143abcea26a48fefd2426403/tpls/desul/include/desul/atomics/Lock_Array_CUDA.hpp#L119-L124.
                'cudaMemcpyToSymbol',
                'cudaMemcpyToSymbol',
                # Launch of the first operation, followed by event creation and recording.
                'cudaLaunchKernel',
                'cudaEventCreateWithFlags',
                'cudaEventRecord',
                # Transition.
                'cudaStreamWaitEvent',
                # Second operation and fencing.
                'cudaLaunchKernel',
                'cudaStreamSynchronize',
                # Event destruction.
                'cudaEventDestroy',
            ]
