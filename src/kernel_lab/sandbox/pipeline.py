"""End-to-end kernel sandbox pipeline: design -> graph -> bounds -> pack -> audit -> verify."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from kernel_lab.audit import AuditPolicy, audit_static_validated
from kernel_lab.bounds import compute_all_bounds
from kernel_lab.graph import OpGraph
from kernel_lab.isa import MachineConfig
from kernel_lab.pack import PriorityPolicy, pack_best
from kernel_lab.sandbox.report import PipelineReport
from kernel_lab.verify import WorkloadSpec, generate_suite, verify_program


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
    base_seed: int = 0,
    include_edges: bool = True,
    isolated: bool = True,
    workers: int = 1,
    audit_policy: AuditPolicy | None = None,
) -> PipelineReport:
    """Run a KernelDesign end-to-end through graph, bounds, packing, audit, and verification."""
    graph = design.build_graph(config)
    bounds = compute_all_bounds(
        graph,
        config,
        include_mincut=include_mincut,
        respect_flexibility=allow_scalarize,
    )
    pack = pack_best(
        graph,
        config,
        policies=policies,
        allow_read_old=allow_read_old,
        allow_scalarize=allow_scalarize,
    )
    static_audit = audit_static_validated(pack.validated, policy=audit_policy)
    cases = generate_suite(
        design.workload(config),
        num_random=num_random,
        base_seed=base_seed,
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
    return PipelineReport(
        design_name=design.name,
        config_name=config.name,
        node_count=len(graph),
        engine_counts=graph.engine_counts(),
        bounds=bounds,
        pack=pack,
        static_audit=static_audit,
        verification=verification,
    )
