"""
Reproduction table (Table Y of the paper), computed from the raw validation results.

What it does
------------
At the end of training, the original code tests every agent on 500 simulated days
(validation workers 6000-6499) and writes one small file per day:
    results/<run>/testing/data/testing_episode_summary_<worker>.csv
with columns: epi, t, reward, normo, hypo, sev_hypo, hyper, lgbi, hgbi, ri, sev_hyper, ...
  t      = number of 5-min steps the day lasted (288 = complete day)
  reward = total reward of the day
This script:
  1. collects those 500 files for every trained run (folders with args.json);
  2. saves them all in one file: results/raw/reproduction_validation.csv;
  3. prints and saves Table Y: mean +/- SD of the total reward, % of failed days
     (days shorter than 288 steps), % time in hypoglycaemia and mean RI,
     pooled over the 3 training seeds of each algorithm setting and patient;
  4. compares PPO with each G2P2C setting with a Mann-Whitney U test (as in the original
     paper), with effect size r = Z / sqrt(N).

Usage (from the repository root, with the g2p2c environment active)
-----
  python analysis/reproduction_table.py
"""
import os
import glob
import json

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm

RESULTS = 'results'
FIRST_WORKER, N_DAYS, FULL_DAY = 6000, 500, 288
PATIENTS = {0: 'Adolescent0', 6: 'Adolescent6'}


def setting_of(args):
    """Label of the algorithm setting, read from the run's own args.json."""
    if args['agent'] == 'ppo':
        return 'PPO'
    if args.get('aux_mode') == 'off': 
        return 'G2P2C no planning, no model'
    if args.get('use_planning') == 'no':  # ablation: G2P2C trained without planning
        return 'G2P2C no planning'
    return 'G2P2C {:.0e}'.format(float(args['planning_lr'])).replace('e-0', 'e-')


def collect():
    rows = []
    for run_dir in sorted(glob.glob(os.path.join(RESULTS, '*'))):
        args_file = os.path.join(run_dir, 'args.json')
        if not os.path.isfile(args_file):
            continue  # e.g. the sensor_eval_* folders
        with open(args_file) as f:
            args = json.load(f)
        files = [os.path.join(run_dir, 'testing', 'data',
                              'testing_episode_summary_{}.csv'.format(FIRST_WORKER + i))
                 for i in range(N_DAYS)]
        missing = [p for p in files if not os.path.isfile(p)]
        if missing:
            print('skipped {}: {} validation files missing'.format(os.path.basename(run_dir), len(missing)))
            continue
        for i, p in enumerate(files):
            day = pd.read_csv(p).iloc[-1]  # one row per file (the last one, if more)
            rows.append(dict(run=os.path.basename(run_dir), setting=setting_of(args),
                             patient=PATIENTS.get(args['patient_id'], args['patient_id']),
                             train_seed=args['seed'], worker=FIRST_WORKER + i,
                             steps=int(day['t']), reward=float(day['reward']),
                             hypo=float(day['hypo']), ri=float(day['ri'])))
    df = pd.DataFrame(rows)
    df['failed'] = (df['steps'] < FULL_DAY).astype(int)
    return df


def mann_whitney(a, b):
    """Two-sided Mann-Whitney U test; effect size r = |Z| / sqrt(N)."""
    p = mannwhitneyu(a, b, alternative='two-sided', method='asymptotic').pvalue
    z = norm.isf(p / 2)
    return p, z / np.sqrt(len(a) + len(b))


def main():
    df = collect()
    os.makedirs(os.path.join(RESULTS, 'raw'), exist_ok=True)
    df.to_csv(os.path.join(RESULTS, 'raw', 'reproduction_validation.csv'), index=False)
    print('runs:', df['run'].nunique(), '| days:', len(df))

    table = (df.groupby(['patient', 'setting'])
               .agg(days=('reward', 'size'), reward_mean=('reward', 'mean'),
                    reward_sd=('reward', 'std'), failed_pct=('failed', 'mean'),
                    hypo_pct=('hypo', 'mean'), ri_mean=('ri', 'mean'))
               .reset_index())
    table['failed_pct'] *= 100
    os.makedirs(os.path.join(RESULTS, 'tables'), exist_ok=True)
    table.to_csv(os.path.join(RESULTS, 'tables', 'table_Y_reproduction.csv'), index=False)
    print('\nTable Y (pooled over 3 seeds; SD with ddof=1)')
    print(table.round(2).to_string(index=False))

    print('\nMean reward and failed days per seed')
    per_seed = df.groupby(['patient', 'setting', 'train_seed']).agg(
        reward_mean=('reward', 'mean'), failed_pct=('failed', 'mean'))
    per_seed['failed_pct'] *= 100
    print(per_seed.round(2).to_string())

    print('\nMann-Whitney U, PPO against each G2P2C setting (total reward)')
    for patient, g in df.groupby('patient'):
        ppo = g.loc[g['setting'] == 'PPO', 'reward']
        for setting in sorted(s for s in g['setting'].unique() if s != 'PPO'):
            other = g.loc[g['setting'] == setting, 'reward']
            p, r = mann_whitney(ppo, other)
            print('  {:<12} PPO vs {:<11} p = {:.3g}, r = {:.2f}'.format(patient, setting, p, r))


if __name__ == '__main__':
    main()
