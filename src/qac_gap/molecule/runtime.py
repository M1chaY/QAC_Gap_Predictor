"""Pinned RDKit runtime contract for reproducible molecular processing."""

from __future__ import annotations

from functools import lru_cache

from rdkit import rdBase


# PyPI/conda package versions omit the zero padding used by rdBase.rdkitVersion.
REQUIRED_RDKIT_VERSION = "2026.3.4"


def _numeric_version(version: str) -> tuple[int, ...]:
    """Normalize stable RDKit versions such as 2026.3.4 and 2026.03.4."""
    try:
        return tuple(int(component) for component in version.split("."))
    except ValueError as error:
        raise RuntimeError(f"Unsupported RDKit version string: {version!r}") from error


@lru_cache(maxsize=1)
def require_pinned_rdkit() -> str:
    """Return the active version or fail before chemistry-dependent work."""
    actual_version = str(rdBase.rdkitVersion)
    if _numeric_version(actual_version) != _numeric_version(REQUIRED_RDKIT_VERSION):
        raise RuntimeError(
            "RDKit version mismatch: this project requires "
            f"{REQUIRED_RDKIT_VERSION}, but the active runtime is "
            f"{actual_version}. Install the pinned requirements before "
            "regenerating descriptors, conformers, or molecular graphs."
        )
    return actual_version


def rdkit_provenance() -> dict[str, str]:
    """Return serializable software provenance for generated artifacts."""
    return {
        "chemistry_backend": "RDKit",
        "rdkit_version": require_pinned_rdkit(),
        "required_rdkit_version": REQUIRED_RDKIT_VERSION,
    }
