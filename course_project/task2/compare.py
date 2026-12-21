"""PVOD four-way evaluation. Same splits, lead times and tuning budget as Q1."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'task1'))
from run_pvod import ROOT, package
base = package()
sys.path[:0] = [str(base),str(base / 'examples')]
from pvod_split_pipeline import load_station
from eneygyexpert.data import ForecastData
from eneygyexpert.pipeline import train_validation_test
from eneygyexpert.rolling_models import create_model
from eneygyexpert.rolling_models.report import save_pipeline_result

def forest(t):
    return dict(n_estimators=t.suggest_categorical('n_estimators',[32,48,64]),
                max_depth=t.suggest_int('max_depth',4,9),
                min_samples_leaf=t.suggest_int('min_samples_leaf',5,25),
                max_features=0.85,n_jobs=1,random_state=42)
def boosted(t):
    return dict(n_estimators=t.suggest_categorical('n_estimators',[40,70,100]),
                num_leaves=t.suggest_int('num_leaves',5,22),
                learning_rate=0.06,objective='l1',verbosity=-1,
                deterministic=True,force_col_wise=True,n_jobs=1,random_state=42)
def main():
    np.random.seed(42)
    d = load_station(base / 'dataset/PVOD/station00.csv')
    d['unique_id']='PVOD'
    h = tuple(c for c in d if c.startswith('lmd_'))
    f = tuple(c for c in d if c.startswith('nwp_'))
    data=ForecastData(d,'15min',historical_covariate_cols=h+f,
                      future_covariate_cols=f,future_covariates=d[['unique_id','ds',*f]])
    models=[create_model('SeasonalNaive',h=96,season_length=96)]
    for name,space in [('AutoRidge',None),('AutoRandomForest',forest),('AutoLGBM',boosted)]:
        model=create_model(name,h=96,season_length=96,context_length=672,num_samples=3)
        if space is not None:
            model.auto_model.config=space
        models.append(model)
    result=train_validation_test(data,models,h=96,step_size=96,seasonality=96,top_k=4)
    print(result.leaderboard.sort_values('mae'))
    save_pipeline_result(result,ROOT/'results/q2')
    for name, test in result.test_results.items():
        print(name, test.summary.to_string(index=False))
if __name__=='__main__':
    main()
