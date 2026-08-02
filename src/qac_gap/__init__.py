"""QAC Gap Predictor package.

Public workflows live in explicit submodules such as ``qac_gap.data`` and
``qac_gap.training``.  The package root intentionally avoids eager imports so
data-only commands do not load PyTorch, plotting, and network clients.
"""

__version__ = "5.0.1"

__all__ = ["__version__"]
