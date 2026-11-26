import pytest
from reprospect.testing import CMakeAwareTestCase
from reprospect.tools import nsys


class TestNSYS(CMakeAwareTestCase):
    @pytest.fixture(scope='class')
    def report(self) -> nsys.Report:
        with nsys.Cacher() as cacher:
            command = nsys.Command(
                executable=self.executable,
                output=self.cwd / self.executable.name,
                args=(
                    f'--kokkos-tools-libs={self.KOKKOS_TOOLS_NVTX_CONNECTOR_LIB}',
                ),
            )
            entry = cacher.run(command=command, cwd=self.cwd)

            return nsys.Report(db=cacher.export_to_sqlite(command=command, entry=entry))

    def test(self) -> None:
        # report.get_events
        # check what events we get
        assert False
