"""Shared font and output configuration for publication figures."""
from pathlib import Path
import os
import tempfile
import warnings

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'cell-state-figure-cache'))


def publication_font():
    """Prefer Liberation Sans, with an explicit portable fallback warning."""
    from matplotlib.font_manager import FontProperties, findfont
    try:
        findfont(FontProperties(family='Liberation Sans'), fallback_to_default=False)
    except ValueError:
        warnings.warn(
            'Liberation Sans is not installed; using DejaVu Sans. Install Liberation Sans '
            'to reproduce the publication typography (Ubuntu: fonts-liberation).',
            RuntimeWarning, stacklevel=2)
        return 'DejaVu Sans'
    return 'Liberation Sans'
