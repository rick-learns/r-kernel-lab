"""Sandbox orchestration pipeline connecting design, graph, bounds, pack, audit, and verify."""

from kernel_lab.sandbox.pipeline import KernelDesign, run_pipeline
from kernel_lab.sandbox.report import PipelineReport, format_report, report_to_dict

__all__ = [
    "KernelDesign",
    "PipelineReport",
    "format_report",
    "report_to_dict",
    "run_pipeline",
]
