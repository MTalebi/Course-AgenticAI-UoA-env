# beam_server.py
from mcp.server import MCPServer
from cekit.steel import check_beam

mcp = MCPServer("Beam check")

@mcp.tool()
def check_floor_beam(section: str, span_m: float, wf_kN_m: float,
                     w_live_kN_m: float) -> dict:
    """Teaching check of a W shape as a simply supported floor beam.
    Span in m, loads in kN/m."""
    return check_beam(section, span_m, wf_kN_m, w_live_kN_m).as_dict()

if __name__ == "__main__":
    mcp.run(transport="stdio")
