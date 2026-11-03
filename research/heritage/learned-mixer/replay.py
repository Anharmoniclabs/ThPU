"""Run the archived WARP-004 and WARP-005 CPU benchmarks in a fresh directory."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path, help='directory for new timings')
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    common = here.parents[1] / 'source/vram_probe/assets'
    with tempfile.TemporaryDirectory(prefix='warp_replay_') as tmp:
        run = Path(tmp)
        fixtures = run / 'live_run'
        fixtures.mkdir()
        shutil.copyfile(here / 'baseline.pt', fixtures / 'baseline.pt')
        shutil.copyfile(common / 'warp.pt', fixtures / 'warp.pt')
        shutil.copyfile(common / 'warp_topological_lm.py', run / 'warp_topological_lm.py')
        for experiment in ('warp004_benchmark', 'warp005_fair_benchmark'):
            script = run / (experiment + '.py')
            original = (here / script.name).read_text()
            assert '/mnt/data/warp_lm' in original
            script.write_text(original.replace('/mnt/data/warp_lm', run.as_posix()))
            subprocess.run([sys.executable, str(script)], cwd=run, check=True)
            result = experiment.split('_')[0] + '_results.json'
            shutil.copyfile(run / result, out / result)


if __name__ == '__main__':
    main()
