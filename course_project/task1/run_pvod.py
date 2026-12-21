"""Invoke the upstream example directly, without changing its code."""
from pathlib import Path
import os, sys, subprocess
ROOT = Path(__file__).resolve().parents[1]
def package():
    choices = [ROOT.parent, ROOT.parent / 'Wanxiang', ROOT / 'Wanxiang']
    if 'WANXIANG_ROOT' in os.environ:
        choices.insert(0, Path(os.environ['WANXIANG_ROOT']))
    for base in choices:
        folder = base.resolve() / 'packages' / 'energy-expert'
        if (folder / 'examples/pvod_models_pipeline.py').is_file():
            return folder
    raise FileNotFoundError('Set WANXIANG_ROOT to the root of the Wanxiang checkout.')
if __name__ == '__main__':
    path = package()
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONPATH=str(path))
    args = ['examples/pvod_models_pipeline.py','dataset/PVOD/station00.csv',
            '--models','SeasonalNaive','AutoRidge','--h','96','--step','96',
            '--season-length','96','--num-samples','3','--top-k','2','--plot',
            '--output',str(ROOT / 'results/q1')]
    subprocess.run([sys.executable] + args, env=env,cwd=path,check=True)
