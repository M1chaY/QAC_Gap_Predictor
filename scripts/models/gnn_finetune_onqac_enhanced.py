"""Deprecated compatibility entrypoint for the unified QAC fine-tuning script."""

import sys
import warnings
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.models.gnn_finetune_onqac import *  # noqa: F401,F403
from scripts.models.gnn_finetune_onqac import main


if __name__ == "__main__":
    warnings.warn(
        "gnn_finetune_onqac_enhanced.py has been merged into "
        "gnn_finetune_onqac.py; use the unified script instead.",
        DeprecationWarning,
        stacklevel=1,
    )
    main()
