"""
Copy the configuration (args.json) of every trained agent reported in the paper into configs/.

Why: the brief asks for "a configuration file for every experiment reported in the paper".
Each run folder in results/ already holds the args.json written at the start of training.
This script copies it to configs/<run>.json, removing only the two fields that contain the
absolute path of the computer used for training (main_dir, experiment_dir). All other values
are copied unchanged.

Usage (from the G2P2C folder):
    python analysis/export_configs.py
"""
import os
import re
import json
import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_NAME = re.compile(r'^(ppo|g2p2c)_adol\d+_.*s\d$')   # e.g. ppo_adol7_s1, g2p2c_adol7_plr3e4_s3
LOCAL_PATH_FIELDS = ['main_dir', 'experiment_dir']

out_dir = os.path.join(ROOT, 'configs')
os.makedirs(out_dir, exist_ok=True)

n = 0
for path in sorted(glob.glob(os.path.join(ROOT, 'results', '*', 'args.json'))):
    run = os.path.basename(os.path.dirname(path))
    if not RUN_NAME.match(run):          # skips smoke tests, evaluation and baseline folders
        continue
    with open(path) as f:
        args = json.load(f)
    for k in LOCAL_PATH_FIELDS:
        args.pop(k, None)
    with open(os.path.join(out_dir, run + '.json'), 'w') as f:
        json.dump(args, f, indent=2)
    print('configs/' + run + '.json')
    n += 1
print(n, 'configuration files written')