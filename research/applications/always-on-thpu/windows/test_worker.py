"""Run with python -B -m unittest discover -s windows from the always_on_thpu folder."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import thpu_service as host


class DispatcherTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.home = Path(root.name)
        self.db = host.connect(self.home)
        self.addCleanup(self.db.close)
        with self.db:
            host.put(self.db, "config", {"runtime": str(self.home), "blender": "unused"})

    def test_submission_and_restart_preserve_project(self):
        scene = self.home / "scene & transform.blend"
        scene.touch()
        result = host.enqueue(self.db, self.home, SimpleNamespace(command="render", scene=scene))
        reopened = host.connect(self.home)
        try:
            job = host.status(reopened, self.home, result["job"])["jobs"][0]
            self.assertEqual(job["state"], "queued")
            self.assertEqual(job["scene"], str(scene.resolve()))
            self.assertFalse(Path(job["directory"]).exists())
        finally:
            reopened.close()

    def test_single_worker(self):
        lock = self.home / "worker.lock"
        with host.exclusive(lock):
            with self.assertRaisesRegex(RuntimeError, "already running"):
                with host.exclusive(lock):
                    self.fail("second worker entered")

    def test_viewport_pass_requires_native_visible_work_after_project_load(self):
        job = {"kind": "viewport"}
        frame = {"kind": "viewport", "rgba_sha256": "0" * 64, "native": {
            "mode": "four_tile_isa", "tiles": [{"completed": 1, "color_writes": 1}] * 4}}
        report = {"file": "test.blend", "file_generation": 2, "last_native_frame": frame,
                  "routing_enabled": True, "selected_engine": "THPU_RASTER"}
        path = self.home / "view.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        self.assertIn("test.blend", host.finish_job({}, self.home, job, 0))
        for change in ({"routing_enabled": False}, {"file_generation": 1},
                       {"last_native_frame": None}, {"selected_engine": "CYCLES"}):
            with self.subTest(change=change):
                path.write_text(json.dumps({**report, **change}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    host.finish_job({}, self.home, job, 0)


if __name__ == "__main__":
    unittest.main()
