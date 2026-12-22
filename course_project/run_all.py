"""Reproduce three experiments, saving both unmodified driver outputs."""
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
ENV = dict(os.environ, MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1',
           PYTHONHASHSEED='42', OMP_NUM_THREADS='2',
           VECLIB_MAXIMUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
if platform.system() == 'Darwin':
    libdir = Path(importlib.util.find_spec('sklearn').origin).parent / '.dylibs'
    if (libdir / 'libomp.dylib').is_file():
        ENV['DYLD_FALLBACK_LIBRARY_PATH'] = str(libdir) + ':' + ENV.get(
            'DYLD_FALLBACK_LIBRARY_PATH', '/usr/local/lib:/usr/lib')


def run(script, transcript=None):
    path = ROOT / script
    print('Running', path.name if path.parent != ROOT / 'task3' else script, flush=True)
    output = subprocess.run([sys.executable, str(path)], cwd=path.parent, env=ENV,
                            stdout=subprocess.PIPE if transcript else None, check=True)
    if transcript:
        (RESULTS / transcript).write_bytes(output.stdout)
        print(output.stdout.decode().rstrip(), flush=True)


def main():
    RESULTS.mkdir(exist_ok=True)
    if not (ROOT / 'task3/train.csv').is_file():
        raise FileNotFoundError('Copy train.csv from the course archive to task3/ first.')
    for script in ('task1/run_pvod.py', 'task2/compare.py', 'task2/scenarios.py'):
        run(script)
    # Put a pristine baseline in an isolated folder, leaving solution.py alone.
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        for name in ('run.py', 'train.csv'):
            shutil.copyfile(ROOT / 'task3' / name, tmp / name)
        shutil.copyfile(ROOT / 'task3/original.py', tmp / 'solution.py')
        print('Original course baseline', flush=True)
        run(tmp / 'run.py', 'original.txt')
    for script in ('task3/bandwidth.py', 'task3/evaluate.py', 'task3/trees.py', 'task3/diagnose.py'):
        run(script)
    run('task3/run.py', 'current.txt')
    run('task3/checks.py', 'interface.txt')
    run('plot_results.py')


if __name__ == '__main__':
    main()
