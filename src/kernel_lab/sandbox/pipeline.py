"""End-to-end kernel sandbox pipeline: design -> graph -> bounds -> pack -> audit -> verify."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from kernel_lab.audit import AuditPolicy, audit_static_validated
from kernel_lab.bounds import compute_all_bounds
from kernel_lab.graph import OpGraph
from kernel_lab.isa import Engine, MachineConfig
from kernel_lab.pack import PriorityPolicy, pack_best
from kernel_lab.sandbox.report import PipelineReport
from kernel_lab.verify import WorkloadSpec, fresh_seed, generate_suite, verify_program

DEFAULT_AUDIT_POLICY = AuditPolicy(allow_unwritten_scratch=False)


class KernelDesign(Protocol):
    """Typed interface implemented by any kernel design plugged into the sandbox pipeline."""

    name: str

    def build_graph(self, config: MachineConfig) -> OpGraph: ...

    def workload(self, config: MachineConfig) -> WorkloadSpec: ...


def run_pipeline(
    design: KernelDesign,
    config: MachineConfig,
    *,
    policies: Sequence[str | PriorityPolicy] | None = None,
    allow_read_old: bool = True,
    allow_scalarize: bool = False,
    include_mincut: bool = True,
    num_random: int = 8,
    base_seed: int | None = None,
    include_edges: bool = True,
    isolated: bool = True,
    workers: int = 1,
    audit_policy: AuditPolicy | None = DEFAULT_AUDIT_POLICY,
) -> PipelineReport:
    """Run a KernelDesign end-to-end through graph, bounds, packing, audit, and verification.

    Defaults to ``DEFAULT_AUDIT_POLICY`` (rejecting reads of unwritten scratch). Pass
    ``audit_policy=None`` explicitly to disable policy enforcement.

    ``base_seed=None`` (the default) draws a fresh seed from OS entropy so random cases
    cannot be predicted in advance. The seed used is recorded in ``PipelineReport.base_seed``;
    pass it back explicitly to replay the same suite.
    """
    seed = fresh_seed() if base_seed is None else base_seed
    graph = design.build_graph(config)
    can_scalarize = (
        allow_scalarize
        and config.limit(Engine.ALU) >= config.vlen
        and config.latency(Engine.ALU) == config.latency(Engine.VALU)
    )
    bounds = compute_all_bounds(
        graph,
        config,
        include_mincut=include_mincut,
        respect_flexibility=can_scalarize,
    )
    pack = pack_best(
        graph,
        config,
        policies=policies,
        allow_read_old=allow_read_old,
        allow_scalarize=allow_scalarize,
    )
    cases = generate_suite(
        design.workload(config),
        num_random=num_random,
        base_seed=seed,
        include_edges=include_edges,
    )
    verification = verify_program(
        pack.program,
        config,
        cases,
        isolated=isolated,
        workers=workers,
        audit_policy=audit_policy,
    )
    # Reuse the static audit computed inside verify_program when audit_policy was set.
    static_audit = (
        verification.static_audit
        if verification.static_audit is not None
        else audit_static_validated(pack.validated, policy=None)
    )
    return PipelineReport(
        design_name=design.name,
        config_name=config.name,
        node_count=len(graph),
        engine_counts=graph.engine_counts(),
        bounds=bounds,
        pack=pack,
        static_audit=static_audit,
        verification=verification,
        base_seed=seed,
    )
