import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import wave

import thpu_service as host


class AudioDispatcherTests(unittest.TestCase):
    def test_audio_submission_execution_validation_and_corruption(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = root / 'a sound.wav'
            with wave.open(str(source), 'wb') as wav:
                wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(8000)
                wav.writeframes(b'\x00\x20' + b'\0\0'*1499)
            coefficients = root / 'filter.json'
            coefficients.write_text(json.dumps({'sample_rate': 8000, 'coefficients': [1, -.5, .25]}))
            db = host.connect(root)
            try:
                with db: host.put(db, 'config', {'runtime': str(root), 'blender': 'unused'})
                args = SimpleNamespace(command='toeplitz-filter', input=source, block_samples=256, threads=1, filter=coefficients)
                submitted = host.enqueue(db, root, args)
                job = host.status(db, root, submitted['job'])['jobs'][0]
                self.assertIsNone(job['scene'])
                self.assertEqual(json.loads(job['parameters'])['filter_coefficients'], [1, -.5, .25])
                folder = Path(job['directory'])
                process = host.start_job({}, folder, job)
                self.assertEqual(process.wait(timeout=60), 0, (folder/'audio.log').read_text())
                self.assertIn('CPU Toeplitz FFT', host.finish_job({}, folder, job, 0))
                self.assertFalse((folder/'frame.png').exists())
                (folder/'filtered.wav').write_bytes(b'not an audio file')
                with self.assertRaises(ValueError): host.finish_job({}, folder, job, 0)
                with self.assertRaises(RuntimeError): host.finish_job({}, folder, job, 1)
            finally: db.close()

    def test_audio_rejects_non_audio_input(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/'fake.wav'; path.write_text('not audio')
            with self.assertRaises(RuntimeError): host.audio_media().prepare(path)
        with self.assertRaises(ValueError): host.audio_media().audio_info({'streams': [{'codec_type': 'video'}]})


if __name__ == '__main__': unittest.main()
