"""Require real PostgreSQL coverage in every file of a serial CI batch."""

from pathlib import Path

import pytest


class _Batch:
    def __init__(self, config: pytest.Config) -> None:
        self.missing = {
            Path(arg).resolve().relative_to(config.rootpath).as_posix()
            for arg in config.args
        }
        self.skipped: list[str] = []

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.skipped:
            self.skipped.append(report.nodeid)
        if report.when == "call" and report.passed:
            self.missing.discard(report.nodeid.split("::", 1)[0])

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        if exitstatus != pytest.ExitCode.OK:
            return
        for path in sorted(self.missing):
            print(f"::error file={path}::No PostgreSQL test passed in this file")
        for nodeid in self.skipped:
            print(f"::error::Skipped PostgreSQL test {nodeid}")
        if self.missing or self.skipped:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_configure(config: pytest.Config) -> None:
    config.pluginmanager.register(_Batch(config))
