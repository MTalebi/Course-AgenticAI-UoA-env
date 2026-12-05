"""Session 9: a frame solver behind a tool server.

workspace.py        the adapter: FrameWorkspace, with PyNite or the course solver behind it
frame_server.py     its methods offered as tools over the Model Context Protocol
protocol_check.py   starts the server as a process and calls every tool, with no model involved
bridge.py           the lines that let an agent loop use the server's tools
exchange.py         counts calls and result characters: one coarse call against many fine ones

Run the server:  python -m cekit.server.frame_server [--backend course]
Test it:         python -m cekit.server.protocol_check [--backend course]
"""

from cekit.server.workspace import ENVELOPE_KEYS, FrameWorkspace, ReadBack

__all__ = ["FrameWorkspace", "ReadBack", "ENVELOPE_KEYS"]
