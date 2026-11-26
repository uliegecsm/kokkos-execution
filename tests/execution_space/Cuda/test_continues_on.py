import logging
import pathlib
import typing

import pytest
from reprospect.testing import CMakeAwareTestCase
from reprospect.tools import nsys
from reprospect.utils import environment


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
    @typing.override
    def get_target_name(cls) -> str:
        return 'tests_execution_space_Cuda_continues_on'

    KOKKOS_TOOLS_NVTX_CONNECTOR_LIB = environment.EnvironmentField(converter=pathlib.Path)

    def test(self, report: nsys.Report) -> None:
        with report:
            CUDA_EVENT_TABLE: typing.Final = report.table(name='CUPTI_ACTIVITY_KIND_CUDA_EVENT')
            ENUM_EVENT_CLASS: typing.Final = report.table(name='ENUM_NSYS_EVENT_CLASS')
            KERNEL_TABLE: typing.Final = report.table(name='CUPTI_ACTIVITY_KIND_KERNEL')
            RUNTIME_EVENT_CLASS_ID: typing.Final = report.single_row(data=ENUM_EVENT_CLASS[ENUM_EVENT_CLASS['label'] == 'CUDA runtime'])['id']
            RUNTIME_TABLE: typing.Final = report.get_events(table='CUPTI_ACTIVITY_KIND_RUNTIME', accessors=('continues_on',))
            SYNCHRONIZATION_TABLE: typing.Final = report.table(name='CUPTI_ACTIVITY_KIND_SYNCHRONIZATION')

            # Update with https://github.com/uliegecsm/reprospect/issues/787.
            runtime: typing.Final = (
                RUNTIME_TABLE.loc[RUNTIME_TABLE['eventClass'] == RUNTIME_EVENT_CLASS_ID]
                .assign(api=lambda df: df['name'].map(nsys.strip_cuda_api_suffix))
            )
            logging.info(f'The sequence of CUDA runtime API calls is:\n{runtime["api"]}')

            assert runtime['api'].tolist() == [
                # Allocation of the view, copy of the header, memory initialization.
                'cudaMallocAsync',
                'cudaStreamSynchronize',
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
                # Deallocation.
                'cudaDeviceSynchronize',
                'cudaFreeAsync',
                'cudaDeviceSynchronize',
            ]

            # Retrieve the streams on which the operations were launched.
            launches = runtime[runtime['api'] == 'cudaLaunchKernel']
            kernel_A: typing.Final = report.get_correlated_row(src=launches.iloc[0], dst=KERNEL_TABLE)
            kernel_B: typing.Final = report.get_correlated_row(src=launches.iloc[1], dst=KERNEL_TABLE)

            logging.info(f'First operation:\n{kernel_A}')
            logging.info(f'Second operation:\n{kernel_B}')

            stream_A: typing.Final = kernel_A['streamId']
            stream_B: typing.Final = kernel_B['streamId']

            assert stream_A != stream_B

            # Check that the event was recorded on stream A and waited for on stream B.
            event_records: typing.Final = runtime[runtime['api'] == 'cudaEventRecord']
            stream_wait_events: typing.Final = runtime[runtime['api'] == 'cudaStreamWaitEvent']

            assert len(event_records) == len(stream_wait_events) == 1

            event_record: typing.Final = report.get_correlated_row(src=event_records.iloc[0], dst=CUDA_EVENT_TABLE)
            stream_wait_event: typing.Final = report.get_correlated_row(src=stream_wait_events.iloc[0], dst=SYNCHRONIZATION_TABLE)

            logging.info(f'Event record:\n{event_record}')
            logging.info(f'Stream wait event:\n{stream_wait_event}')

            assert event_record['streamId'] == stream_A
            assert stream_wait_event['streamId'] == stream_B
            assert stream_wait_event['eventId'] == event_record['eventId']
