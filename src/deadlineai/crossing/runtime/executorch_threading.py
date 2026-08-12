"""Fail-closed process-global thread control for the ExecuTorch Python runtime."""

from __future__ import annotations

from typing import Any

EXECUTORCH_THREAD_COUNT_SOURCE = "executorch_preload_reset_getter_verified"
EXECUTORCH_THREAD_COUNT_API = (
    "executorch.extension.pybindings.portable_lib._unsafe_reset_threadpool"
)
EXECUTORCH_THREAD_COUNT_API_STATUS = "experimental_private_deprecated_cpp_api"
EXECUTORCH_THREADING_DOCUMENTATION = (
    "https://docs.pytorch.org/executorch/stable/using-executorch-faqs.html"
)


def validate_executorch_cpu_threads(cpu_threads: int) -> None:
    """Reject an invalid requested pool size before artifact or runtime work begins."""
    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1:
        raise ValueError("ExecuTorch cpu_threads must be a positive integer")


def configure_executorch_threadpool(
    *,
    cpu_threads: int,
    reset_threadpool: Any,
    get_thread_count: Any,
) -> int:
    """Set and verify the process-global pool before any PTE is loaded.

    ExecuTorch 1.3's stable performance-troubleshooting documentation instructs callers to
    invoke its experimental ``_unsafe_reset_threadpool`` API before loading or running a
    model. Guardian Angel invokes it only from a fresh benchmark process, then verifies the
    effective count through the wheel's paired getter. A missing or ineffective binding is
    an error; silently retaining the runtime default would invalidate thread comparability.
    """
    validate_executorch_cpu_threads(cpu_threads)
    if not callable(reset_threadpool) or not callable(get_thread_count):
        raise RuntimeError(
            "ExecuTorch wheel lacks the required reset/get threadpool bindings; refusing an "
            "unverified thread-count claim"
        )

    try:
        reset_threadpool(cpu_threads)
        effective_threads = get_thread_count()
    except (OSError, OverflowError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "ExecuTorch threadpool could not be configured and verified before PTE loading"
        ) from exc
    if (
        isinstance(effective_threads, bool)
        or not isinstance(effective_threads, int)
        or effective_threads != cpu_threads
    ):
        raise RuntimeError(
            "ExecuTorch threadpool verification failed: "
            f"requested {cpu_threads}, reported {effective_threads!r}"
        )
    return effective_threads
