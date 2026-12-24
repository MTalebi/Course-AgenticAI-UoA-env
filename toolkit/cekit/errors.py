"""Exception classes shared by the cekit modules.

Each message is written so that it can be handed to a language model as a tool
error: it says what failed and, where possible, what to do next.
"""

from __future__ import annotations


class CekitError(Exception):
    """Base class of every error that cekit raises on purpose."""


class ScopeError(CekitError, ValueError):
    """The input is outside the stated scope of a teaching function."""


class NoSectionError(CekitError):
    """No section in the candidate list passes the checks."""

    def __init__(self, message: str, skipped: list[str] | None = None) -> None:
        super().__init__(message)
        self.skipped: list[str] = list(skipped or [])


class NoBarChoiceError(CekitError):
    """No bar arrangement within the rule of pick_bars fits the section."""


# Other modules add their own classes below this line.


class UnstableModelError(CekitError):
    """The free stiffness matrix of a frame model is singular: the model can move.

    Raised by cekit.frame2d.solve before any number is returned. The attribute
    `diagnosis` (a cekit.frame2d.Diagnosis) says which nodes move and how.
    """

    def __init__(self, message: str, diagnosis: object | None = None) -> None:
        super().__init__(message)
        self.diagnosis = diagnosis


class LoadPathError(CekitError, ValueError):
    """A load-path graph (cekit.graphs) breaks a rule, so no takedown is computed.

    The message lists every problem found, one per line, each with what to
    change. The same lines are in the attribute `problems`.
    """

    def __init__(self, message: str, problems: list[str] | None = None) -> None:
        super().__init__(message)
        self.problems: list[str] = list(problems or [])


# Session 9, cekit.server: errors of the adapter. Each carries `recovery`, one
# sentence that says what to do next; the tool server returns it to the model.


class WorkspaceError(CekitError):
    """A request to cekit.server.workspace.FrameWorkspace could not be carried out."""

    def __init__(self, message: str, recovery: str = "") -> None:
        super().__init__(message)
        self.recovery = recovery


class UnknownNameError(WorkspaceError):
    """A model, node, member, or section of that name does not exist."""


class InvalidChangeError(WorkspaceError, ValueError):
    """The requested change is not possible (a name used twice, a missing value, ...)."""


class StaleRevisionError(WorkspaceError):
    """The caller's `expected_revision` is not the model's current revision. Nothing was changed."""

    def __init__(self, message: str, recovery: str = "", current_revision: int | None = None) -> None:
        super().__init__(message, recovery)
        self.current_revision = current_revision


class StaleResultsError(WorkspaceError):
    """The stored results (if any) were computed for another revision of the model."""

    def __init__(self, message: str, recovery: str = "", current_revision: int | None = None) -> None:
        super().__init__(message, recovery)
        self.current_revision = current_revision
