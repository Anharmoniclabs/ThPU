"""Execute the compiled SystemVerilog tile through its host pin API."""
from host.driver import TgpuTile, WireInputs
from host.fabric import Topology
from tgpu_reference import OPS, encode

with TgpuTile() as tile:
    print("QADD:", tile.step(WireInputs(instruction=encode(OPS["QADD"]), a=8192, b=4096)))
    print("GRAPH:", tile.graph_step([8192, 0, 0, 0, 0, 8192, 8192, 8192, 8192]))
    print("IDLE:", tile.step(WireInputs(valid=0)))
print("Functional torus route:", Topology(8, 8).route(0, 63))
print("Inter-tile physical network cycles are NOT modeled by this example.")
