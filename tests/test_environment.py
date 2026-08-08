import platform

from deadlineai.environment import collect_environment


def test_environment_reports_observed_architecture_and_versions(tmp_path):
    report = collect_environment(repository=tmp_path, backend="mock", cpu_threads=2)

    assert report["machine"]["architecture"] == platform.machine()
    assert report["python"]["version"] == platform.python_version()
    assert report["benchmark_runtime"]["backend"] == "mock"
    assert report["benchmark_runtime"]["cpu_threads"] == 2
    assert "torch" in report["dependencies"]
    assert report["git"]["commit"] is None
