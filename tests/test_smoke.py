"""Basic package import smoke tests."""

from __future__ import annotations

import kernel_lab
import kernel_lab.audit
import kernel_lab.bounds
import kernel_lab.designs
import kernel_lab.graph
import kernel_lab.isa
import kernel_lab.pack
import kernel_lab.sandbox
import kernel_lab.verify


def test_package_imports_and_version() -> None:
    assert isinstance(kernel_lab.__version__, str)
    assert kernel_lab.__version__
    for subpkg in (
        kernel_lab.isa,
        kernel_lab.verify,
        kernel_lab.audit,
        kernel_lab.graph,
        kernel_lab.bounds,
        kernel_lab.pack,
        kernel_lab.sandbox,
        kernel_lab.designs,
    ):
        assert subpkg.__doc__
