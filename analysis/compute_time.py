"""Training compute time of every agent, read from the files saved by the authors' training code.

Source: results/<run>/experiment_summary.csv, written by the training code once per rollout, with the
seconds spent on collecting the rollout (t_rollout), on the network update (t_update) and on the periodic
test during training (t_test). Training time of a run = sum of these three columns over all rollouts.
The final 500-day validation at the end of training is not included (it is not written to this file).

Run from the repository root:  python analysis/compute_time.py
Output: results/tables/compute_time.csv (one row per run) and a summary per setting printed on screen.
"""
import os
import re
import pandas as pd

RESULTS = 'results'
RUN_PATTERN = re.compile(r'^(ppo|g2p2c)_adol\d+_.*s\d$')
LAST_ROLLOUT = 195  # 196 rollouts, numbered 0-195


def setting_of(run):
    if run.startswith('ppo'):
        return 'PPO'
    if '_nomodel_' in run:
        return 'G2P2C no planning, no model'
    if '_noplan_' in run:
        return 'G2P2C no planning'
    if '_plr3e4_' in run:
        return 'G2P2C 3e-4'
    return 'G2P2C 1e-4'


rows = []
for run in sorted(os.listdir(RESULTS)):
    path = os.path.join(RESULTS, run, 'experiment_summary.csv')
    if not RUN_PATTERN.match(run) or not os.path.exists(path):
        continue
    s = pd.read_csv(path)
    seconds = (s['t_rollout'] + s['t_update'] + s['t_test']).sum()
    rows.append({'run': run,
                 'setting': setting_of(run),
                 'last_rollout': int(s['rollout'].max()),
                 'complete': int(s['rollout'].max()) == LAST_ROLLOUT,
                 'hours': round(seconds / 3600, 2)})

table = pd.DataFrame(rows)
os.makedirs(os.path.join(RESULTS, 'tables'), exist_ok=True)
table.to_csv(os.path.join(RESULTS, 'tables', 'compute_time.csv'), index=False)
print(table.to_string(index=False))

done = table[table['complete']]
print('\nComplete runs only, hours per run:')
print(done.groupby('setting')['hours'].agg(['count', 'min', 'max', 'mean']).round(1).to_string())
print('\nTotal training time of complete runs: {:.1f} h'.format(done['hours'].sum()))
if (~table['complete']).any():
    print('Not complete yet (excluded above):', ', '.join(table.loc[~table['complete'], 'run']))