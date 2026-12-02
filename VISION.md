# AzarRunFlow — Long-term vision

## Mission

Build an open-source, local-first, agent-independent infrastructure for
reproducible and autonomous computational science.

AzarRunFlow should eventually enable a researcher to specify a scientific
hypothesis, experimental constraints and a computational budget, and have an AI
agent systematically design, execute, evaluate and refine experiments under
human supervision.

The fundamental unit of the system is a **scientific investigation**, rather
than an individual experimental run.

## Long-term capabilities

- Support arbitrary computational research, including machine learning, applied
  mathematics, numerical optimisation, physics simulations and inverse problems.
- Integrate with independent GitHub research repositories without requiring
  major changes to their scientific code.
- Coordinate experiments across multiple local CUDA workstations, HPC clusters
  and cloud computing resources.
- Support persistent autonomous agents that continue investigations
  independently of interactive terminal sessions.
- Enable researchers to initiate, monitor, interrupt and redirect investigations
  from mobile devices.
- Maintain complete provenance connecting hypotheses, experimental decisions,
  configurations, code, datasets, results and scientific conclusions.
- Automatically produce reproducible scientific reports, figures and
  statistical comparisons.
- Enforce computational budgets, stopping criteria and human approval
  boundaries.
- Support multiple AI agents and providers without vendor lock-in.

## Architectural principles

Use established software rather than reinventing infrastructure:

- Hydra for configuration.
- MLflow for experiment tracking.
- Prefect for workflow orchestration.
- Claude Code initially for scientific reasoning and implementation.
- Git for source control and provenance.
- Tailscale for private remote connectivity.

AzarRunFlow owns the scientific experimental protocol, the evidence and the
feedback loop connecting these components.

Keep the **control plane** (agents, scheduling and monitoring) separate from the
**compute plane** (GPU workers and scientific computation). Initially both run
on the same workstation, but they must eventually be independently deployable.

## Immediate objective

The smallest working autonomous experimental loop:

1. Accept a scientific hypothesis and experimental protocol.
2. Generate structured experiment proposals.
3. Validate proposals against predefined constraints.
4. Execute experiments through Prefect.
5. Retrieve experimental evidence from MLflow.
6. Evaluate results and propose subsequent experiments.
7. Iterate within an enforced computational budget.
8. Produce an auditable scientific report.

Validated on a small synthetic experiment before any expensive scientific
workload.

## Development constraints

- Preserve existing working functionality and backward compatibility.
- Do not modify the system Python, base environment or global packages.
- Use an isolated uv-managed Python environment.
- Avoid unnecessary dependencies and infrastructure.
- Do not require additional hardware.
- Keep integrations modular and replaceable.
- Do not implement every long-term capability immediately.
- Require explicit approval for changes outside the authorised project scope.
