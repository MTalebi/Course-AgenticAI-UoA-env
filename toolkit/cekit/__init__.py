"""cekit: the course toolkit of CIV E 789 B3, Civil Engineering Applications of Agentic AI.

Teaching functions with a stated scope. They are not complete design checks
and must not be used for design. The model decides; this code computes.
"""

__version__ = "0.1.0"


def start(*args, **kwargs):
    """First cell of every notebook: print versions, model, mode; return the client."""
    from .notebook import start as _start
    return _start(*args, **kwargs)


def data_path(relative: str = ""):
    """The path of a file in the toolkit's data folder, for example data_path("sheets/sheet_01.png")."""
    from pathlib import Path
    return Path(__file__).parent / "data" / relative
