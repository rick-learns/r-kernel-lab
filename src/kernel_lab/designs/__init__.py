"""Generic toy kernel designs for testing and demonstrating the kernel_lab pipeline."""

from kernel_lab.designs.dot_product import DotProductDesign, DotProductWorkload
from kernel_lab.designs.prefix_sum import PrefixSumDesign, PrefixSumWorkload
from kernel_lab.designs.tree_walk import TinyTreeWalkDesign, TinyTreeWalkWorkload
from kernel_lab.designs.vec_add import VectorAddDesign, VectorAddWorkload

__all__ = [
    "DotProductDesign",
    "DotProductWorkload",
    "PrefixSumDesign",
    "PrefixSumWorkload",
    "TinyTreeWalkDesign",
    "TinyTreeWalkWorkload",
    "VectorAddDesign",
    "VectorAddWorkload",
]
