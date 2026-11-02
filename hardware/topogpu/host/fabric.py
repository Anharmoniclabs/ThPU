"""Deterministic collection of native Verilated tiles with a topology descriptor.

Tile clock/registered arithmetic is based on RTL. Paths are host-defined
*functional* graph routes, NOT cycle-accurate NoC routers or physical wires.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .driver import TgpuTile, TileOutput, WireInputs
from .rtl_jit import build_native


@dataclass(frozen=True)
class Topology:
    width: int
    height: int
    torus: bool = True

    def __post_init__(self):
        if not 1 <= self.width <= 32 or not 1 <= self.height <= 32:
            raise ValueError("fabric dimensions must be in [1, 32]")

    @property
    def nodes(self):
        return self.width * self.height

    def neighbors(self, node: int) -> dict[str, int]:
        if not 0 <= node < self.nodes:
            raise ValueError("invalid node")
        x, y = node % self.width, node // self.width
        result = {}
        for name, nx, ny in (
            ("east", x + 1, y), ("west", x - 1, y),
            ("south", x, y + 1), ("north", x, y - 1)
        ):
            if self.torus:
                result[name] = (ny % self.height) * self.width + (nx % self.width)
            elif 0 <= nx < self.width and 0 <= ny < self.height:
                result[name] = ny * self.width + nx
        return result

    def route(self, start: int, target: int) -> list[int]:
        if not 0 <= start < self.nodes or not 0 <= target < self.nodes:
            raise ValueError("invalid routing endpoint")
        x, y = start % self.width, start // self.width
        dx, dy = target % self.width, target // self.width
        path = [start]
        for axis, goal, length in (
            ("x", dx, self.width), ("y", dy, self.height)
        ):
            cur = x if axis == "x" else y
            if self.torus:
                fwd, reverse = (goal - cur) % length, (cur - goal) % length
                steps, direction = (fwd, 1) if fwd <= reverse else (reverse, -1)
            else:
                steps, direction = abs(goal - cur), (1 if goal >= cur else -1)
            for _ in range(steps):
                if axis == "x":
                    x = (x + direction) % length
                else:
                    y = (y + direction) % length
                path.append(y * self.width + x)
        return path


class TgpuFabric:
    def __init__(self, topology: Topology, *, library: str | Path | None = None):
        self.topology = topology
        self.native_library = library if library is not None else build_native()
        self.tiles = [TgpuTile(library=self.native_library)
                      for _ in range(topology.nodes)]
        self.cycle = 0

    def tick(self, commands: Mapping[int, WireInputs] | None = None) -> list[TileOutput]:
        """Exactly one clock edge per *independent* tile, in index order.

        The topological links are descriptive only in this version.
        No host NoC packet transfer or contention timing is implied.
        """
        commands = commands or {}
        if any(not 0 <= k < self.topology.nodes for k in commands):
            raise ValueError("command refers to nonexistent tile")
        idle = WireInputs(valid=0)
        result = [tile.step(commands.get(i, idle))
                  for i, tile in enumerate(self.tiles)]
        self.cycle += 1
        assert all(v.cycle == self.cycle for v in result)
        return result

    def reset(self):
        for tile in self.tiles:
            tile.reset()
        self.cycle = 0

    def close(self):
        for tile in self.tiles:
            tile.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
