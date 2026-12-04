"""Generic toy kernel designs for testing and demonstrating the kernel_lab pipeline."""

from kernel_lab.designs.bst_descent import BstDescentDesign, BstDescentWorkload
from kernel_lab.designs.dot_product import DotProductDesign, DotProductWorkload
from kernel_lab.designs.prefix_sum import PrefixSumDesign, PrefixSumWorkload
from kernel_lab.designs.vec_add import VectorAddDesign, VectorAddWorkload

__all__ = [
    "BstDescentDesign",
    "BstDescentWorkload",
    "DotProductDesign",
    "DotProductWorkload",
    "PrefixSumDesign",
    "PrefixSumWorkload",
    "VectorAddDesign",
    "VectorAddWorkload",
]
