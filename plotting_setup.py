"""Resolve Matplotlib toolkit conflicts in mixed system/virtual environments."""
from pathlib import Path


def configure_matplotlib():
    """Prefer the toolkit installed alongside Matplotlib, before importing pyplot.

    Some system namespace-package startup hooks expose only the system copy of
    mpl_toolkits even when Matplotlib itself is installed in a virtualenv.
    Keep fallback namespace paths and leave all installed packages untouched.
    """
    import matplotlib
    import mpl_toolkits

    toolkit_path = Path(matplotlib.__file__).resolve().parent.parent / 'mpl_toolkits'
    if (toolkit_path / 'mplot3d' / '__init__.py').is_file():
        preferred = str(toolkit_path)
        mpl_toolkits.__path__ = [
            preferred, *(path for path in mpl_toolkits.__path__ if path != preferred)
        ]
