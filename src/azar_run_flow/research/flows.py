"""Optional Prefect orchestration of research studies.

``research_study_flow`` runs the whole loop as a Prefect flow. Every
experiment is a Prefect task (state, timeout, logs in the Prefect UI) that
calls the same ``execute_run`` as the local executor. Experiments carry
the ``azar-experiment`` tag, so a server-wide cap can be set with
``prefect concurrency-limit create azar-experiment <n>``.
"""

from __future__ import annotations

from typing import Any

from prefect import flow, get_run_logger, task

from .executor import RunResult, RunSpec, crashed, execute_run, init_tracking_store

EXPERIMENT_TAG = "azar-experiment"


@task(name="execute-experiment", tags=[EXPERIMENT_TAG], persist_result=False)
def execute_experiment_task(spec: RunSpec) -> RunResult:
    result = execute_run(spec)
    get_run_logger().info("%s -> %s in %.1fs (mlflow %s)", spec.proposal_id, result.status,
                          result.wall_seconds, result.mlflow_run_id)
    return result


def prefect_batch_executor(specs: list[RunSpec], max_concurrent: int) -> list[RunResult]:
    """Submit a batch as Prefect tasks, ``max_concurrent`` at a time.

    The task timeout is a backstop above the executor's own process-group
    timeout. A crashed or timed-out task becomes a ``crashed`` result instead
    of failing the study.
    """
    for uri in {s.tracking_uri for s in specs}:
        init_tracking_store(uri)
    results: list[RunResult] = []
    for start in range(0, len(specs), max(1, max_concurrent)):
        chunk = specs[start:start + max(1, max_concurrent)]
        futures = [
            execute_experiment_task.with_options(
                task_run_name=f"{s.proposal_id}-{s.phase}",
                timeout_seconds=s.timeout_seconds * (s.retries + 1) + 120,
            ).submit(s)
            for s in chunk
        ]
        for spec, fut in zip(chunk, futures):
            try:
                results.append(fut.result())
            except BaseException as exc:  # noqa: BLE001 - task crash/timeout must not kill the study
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                results.append(crashed(spec, f"prefect task failed: {exc!r}"))
    return results


@flow(name="azar-research-study", log_prints=True, persist_result=False)
def research_study_flow(
    protocol_path: str,
    study_dir: str | None = None,
    agent: str = "claude",
    model: str | None = None,
    tracking_uri: str | None = None,
    accept_protocol_change: bool = False,
) -> dict[str, Any]:
    """One study. Re-running with the same ``study_dir`` resumes it."""
    from .cli import make_agent, open_study
    from .loop import ResearchLoop

    study = open_study(protocol_path, study_dir, accept_protocol_change=accept_protocol_change)
    loop = ResearchLoop(study, make_agent(agent, study.protocol(), model=model), executor=prefect_batch_executor,
                        tracking_uri=tracking_uri, log=print)
    return loop.run()
