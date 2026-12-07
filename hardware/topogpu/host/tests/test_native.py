"""Native RTL-on-demand compiler + ctypes wire mapping regression."""
import ctypes
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from host.rtl_jit import build_native
from host.driver import TgpuTile, WireInputs, _Input, _Output
from host.fabric import Topology, TgpuFabric
from tgpu_reference import alu, graph_accum, encode, OPS


class NativeTgpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = build_native()
        print("Native RTL shared library:", cls.library, flush=True)

    def setUp(self):
        self.tile = TgpuTile(library=self.library)

    def tearDown(self):
        self.tile.close()

    def test_abi_layout_and_code_cache(self):
        self.assertEqual(ctypes.sizeof(_Input), 28)
        self.assertEqual(ctypes.sizeof(_Output), 16)
        self.assertEqual(build_native(), self.library)

    def test_scalar_rtl_equivalence(self):
        rng = random.Random(8001)
        boundaries = (-32768, -32767, -1, 0, 1, 32766, 32767)
        cases = [(a, b, 100) for a in boundaries for b in boundaries]
        cases += [(rng.randrange(-32768, 32768),
                   rng.randrange(-32768, 32768),
                   rng.randrange(-32768, 32768)) for _ in range(500)]
        cycle = 0
        for op in (OPS["QADD"], OPS["QSUB"], OPS["QMUL"],
                   OPS["GDIFF"], OPS["GACC"], OPS["QSHL7"]):
            for a, b, acc in cases:
                cycle += 1
                out = self.tile.step(
                    WireInputs(instruction=encode(op), a=a, b=b, acc=acc)
                )
                result, saturated = alu(op, a, b, acc)
                self.assertEqual((out.result, out.saturation,
                                  out.illegal, out.out_valid, out.cycle),
                                 (result, saturated, False, True, cycle))

    def test_graph_rtl_equivalence(self):
        rng = random.Random(8012)
        edge = [
            [32767, -32768, -32768, -32768, -32768,
             32767, 32767, 32767, 32767],
            [-32768, 32767, 32767, 32767, 32767,
             -32768, -32768, -32768, -32768],
            [0, -32768, 32767, -32768, 32767,
             -32768, 32767, 32767, -32768],
        ]
        edge += [[rng.randrange(-32768, 32768) for _ in range(9)]
                 for _ in range(600)]
        for count, values in enumerate(edge, 1):
            out = self.tile.graph_step(values)
            result, saturated = graph_accum(values[0], values[1:5], values[5:])
            self.assertEqual((out.result, out.saturation,
                              out.out_valid, out.illegal, out.cycle),
                             (result, saturated, True, False, count))

    def test_instruction_fetch_register_file_and_program_writeback(self):
        # Encoding: opcode[31:26], rd[25:22], rs1[21:18], rs2[17:14], imm[13:0].
        def rr(op, rd, rs1, rs2):
            return (op << 26) | (rd << 22) | (rs1 << 18) | (rs2 << 14)

        program = [
            rr(0x03, 3, 1, 2),  # r3 = Q15_MUL(r1, r2)
            rr(0x01, 4, 3, 3),  # r4 = Q15_ADD(r3, r3)
            (0x0B << 26) | (5 << 22) | (4 << 18),  # r5 = QSHL7(r4), saturating
            (0x3F << 26),       # HALT
        ]
        result = self.tile.run_program(
            program, initial_registers=[0, 16384, 16384] + [0] * 13
        )
        self.assertEqual(result.status, 1)
        self.assertEqual(result.steps, 4)
        self.assertEqual(result.registers[3], 8192)
        self.assertEqual(result.registers[4], 16384)
        self.assertEqual(result.registers[5], 32767)

    def test_program_immediate_and_illegal_trap(self):
        # LDI14 r2, -123; HALT
        ldi_negative_123 = (0x0A << 26) | (2 << 22) | ((-123) & 0x3FFF)
        loaded = self.tile.run_program([ldi_negative_123, 0x3F << 26])
        self.assertEqual((loaded.registers[2], loaded.status), (-123, 1))

        illegal = self.tile.run_program([0x20 << 26])
        self.assertEqual(illegal.status, 2)
        self.assertEqual(illegal.steps, 1)

    def test_invalid_hold_reset_and_illegal(self):
        first = self.tile.step(WireInputs(instruction=encode(OPS["QADD"]),
                                          a=2000, b=4000))
        self.assertEqual((first.result, first.cycle), (6000, 1))
        idle = self.tile.step(WireInputs(valid=0))
        self.assertEqual((idle.result, idle.out_valid, idle.cycle),
                         (6000, False, 2))
        illegal = self.tile.step(WireInputs(instruction=encode(OPS["BRAID1"])))
        self.assertTrue(illegal.illegal)
        self.assertEqual((illegal.result, illegal.cycle), (0, 3))
        self.tile.reset()
        reset_result = self.tile.step(WireInputs(valid=0))
        self.assertEqual((reset_result.result, reset_result.out_valid,
                          reset_result.illegal, reset_result.cycle),
                         (0, False, False, 1))

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            self.tile.step(WireInputs(a=40000))
        with self.assertRaises(ValueError):
            self.tile.step(WireInputs(instruction=2**32))
        with self.assertRaises(ValueError):
            self.tile.graph_step([0] * 8)

    def test_batch_native_matches_individual_clock_edges(self):
        rng = random.Random(1708)
        cases = [
            WireInputs(instruction=encode(OPS["QADD"]),
                       a=rng.randrange(-32768, 32768),
                       b=rng.randrange(-32768, 32768))
            for _ in range(700)
        ]
        cases += [WireInputs(valid=0),
                  WireInputs(instruction=encode(OPS["BRAID1"])),
                  WireInputs(instruction=encode(OPS["QMUL"]),
                             a=-32768, b=-32768)]
        with TgpuTile(library=self.library) as serial:
            expected = [serial.step(item) for item in cases]
        actual = self.tile.step_many(cases)
        self.assertEqual(actual, expected)
        self.assertEqual(self.tile.step_many([]), [])
        self.assertEqual(self.tile.step(WireInputs(valid=0)).cycle, len(cases) + 1)
        with self.assertRaises(ValueError):
            self.tile.step_many([WireInputs(a=50000)])
        self.assertEqual(self.tile.step(WireInputs(valid=0)).cycle, len(cases) + 2)

    def test_multiple_tile_independence_and_routes(self):
        for torus in (True, False):
            top = Topology(4, 4, torus)
            for start, finish in ((0, 15), (5, 7), (3, 12)):
                path = top.route(start, finish)
                self.assertEqual((path[0], path[-1]), (start, finish))
                for u, v in zip(path, path[1:]):
                    self.assertIn(v, top.neighbors(u).values())
        with TgpuFabric(Topology(2, 2), library=self.library) as fabric:
            out = fabric.tick({
                0: WireInputs(instruction=encode(OPS["QADD"]), a=100, b=200),
                3: WireInputs(instruction=encode(OPS["QMUL"]),
                              a=16384, b=16384),
            })
            self.assertEqual([x.result for x in out], [300, 0, 0, 8192])
            self.assertEqual([x.out_valid for x in out], [True, False, False, True])
            self.assertEqual([x.cycle for x in out], [1, 1, 1, 1])
            out = fabric.tick()
            self.assertEqual([x.cycle for x in out], [2, 2, 2, 2])
            self.assertTrue(all(not x.out_valid for x in out))


if __name__ == "__main__":
    unittest.main(verbosity=2)
