"""Shim: ActionCLIP imports `RandAugment`; the pip package installs `randaugment`."""
from randaugment import RandAugment  # noqa: F401
