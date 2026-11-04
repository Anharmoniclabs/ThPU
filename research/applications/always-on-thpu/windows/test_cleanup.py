import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

path=Path(__file__).resolve().parents[2]/'thpu-runtime/thpu.py'
spec=importlib.util.spec_from_file_location('runtime_launcher',path)
launcher=importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)

class CleanupTests(unittest.TestCase):
    @unittest.skipUnless(launcher.os.name=='nt','Windows executable-lock recovery')
    def test_transient_lock_does_not_turn_successful_work_into_failure(self):
        original=tempfile.TemporaryDirectory.cleanup
        calls=[]
        def locked_then_clean(instance):
            calls.append(instance.name)
            if len(calls)<3: raise PermissionError('simulated antivirus executable lock')
            original(instance)
        with patch.object(tempfile.TemporaryDirectory,'cleanup',locked_then_clean), patch.object(launcher.time,'sleep'):
            with launcher.session_directory() as folder:
                Path(folder,'completed.txt').write_text('render completed')
            self.assertFalse(Path(folder).exists())
        self.assertEqual(len(calls),3)

    def test_unrelated_cleanup_errors_are_not_hidden(self):
        with patch.object(tempfile.TemporaryDirectory,'cleanup',side_effect=OSError('unexpected')):
            with self.assertRaisesRegex(OSError,'unexpected'):
                with launcher.session_directory(): pass

if __name__=='__main__': unittest.main()
