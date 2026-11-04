"""Exercise the installed PowerShell command, including paths with spaces."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

HERE=Path(__file__).resolve().parent

@unittest.skipUnless(os.name=='nt','Windows installed-entry-point check')
class InstalledClientTests(unittest.TestCase):
    def test_real_result_and_reject_bad_input_or_existing_output(self):
        with tempfile.TemporaryDirectory(prefix='ThPU-rft-test-') as name:
            folder=Path(name).resolve()
            self.assertEqual(folder.parent,Path(tempfile.gettempdir()).resolve())
            source=folder/'signal with spaces.json';output=folder/'result with spaces'
            source.write_text(json.dumps([.125,-.25,.5,0]*4))
            command=['powershell.exe','-NoProfile','-File',str(HERE/'Run-RFT.ps1'),'Forward','-InputPath',str(source),'-OutputDirectory',str(output)]
            first=subprocess.run(command,capture_output=True)
            self.assertEqual(first.returncode,0,first.stderr.decode(errors='replace'))
            result=json.loads((output/'result.json').read_text());coefficients=json.loads((output/'coefficients.json').read_text())
            self.assertEqual(len(coefficients),16);self.assertGreater(result['gram_calls_this_request'],0)
            self.assertEqual(result['backend'],'thpu_cpu_toeplitz_fftw')
            expected=hashlib.sha256((output/'coefficients.json').read_bytes()).hexdigest()
            self.assertNotEqual(subprocess.run(command,capture_output=True).returncode,0)
            self.assertEqual(hashlib.sha256((output/'coefficients.json').read_bytes()).hexdigest(),expected)
            source.write_text('[NaN]')
            command[-1]=str(folder/'bad-result')
            self.assertNotEqual(subprocess.run(command,capture_output=True).returncode,0)
            self.assertFalse((folder/'bad-result').exists())

if __name__=='__main__':unittest.main()
