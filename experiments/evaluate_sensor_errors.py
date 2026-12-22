"""
Evaluate already-trained policies under realistic CGM sensor errors (own contribution).

What it does
------------
For every trained run (a folder in results/ with args.json + checkpoints/) and for every
sensor condition below, it runs the SAME validation protocol used by the original code
(G2P2C / PPO `run()`): fixed meal scenario, one-day episodes (288 steps), one fresh
simulator per trial with seed 6000 + i. Trial i uses the same patient start, meals and
policy random numbers in every condition (paired design), so the only thing that changes
between conditions is the sensor.

Nothing is trained and the reward is not changed.

Usage (from the experiments/ folder, with the g2p2c env active)
-----
  # 1) see which trained runs exist
  python evaluate_sensor_errors.py --list

  # 2) quick smoke test: 1 run, 2 conditions, 2 trials
  python evaluate_sensor_errors.py --runs RUN_FOLDER --conditions none lag6 --n_trials 2 --out sensor_eval_test

  # 3) full evaluation of some runs
  python evaluate_sensor_errors.py --runs RUN1 RUN2 RUN3 --n_trials 100 --out sensor_eval

Output: results/<out>/results.csv  (one row per run x condition x trial)
        results/<out>/traces/...     (step-by-step logs of the first few trials, for figures)
"""
import os
import sys
import csv
import json
import glob
import time
import shutil
import random
import argparse
import warnings
from types import SimpleNamespace
from copy import deepcopy

import numpy as np
import torch
from decouple import config

MAIN_PATH = config('MAIN_PATH')
sys.path.insert(1, MAIN_PATH)
warnings.simplefilter('ignore', Warning)

from gym.envs.registration import registry  # noqa: E402
from utils.core import get_patient_env, time_in_range  # noqa: E402

# --------------------------------------------------------------------------------------
# Sensor conditions. Sources: Vettoretti et al. 2019 (Sensors 19:5320, Table 1) for lag,
# gain and offset; Vettoretti et al. 2023 (CMPB 240:107700) for gaps (paediatric cohort).
# Gap rate per 5-min sample: realistic ~1 gap / 4 days, stress ~1 gap / day.
# --------------------------------------------------------------------------------------
NO_ERROR = dict(cgm_lag_tau=0.0, cgm_gain=1.0, cgm_gain_drift=0.0, cgm_offset=0.0,
                cgm_dropout_prob=0.0, cgm_dropout_len=0.0)

CONDITIONS = {
    'none':           {},
    'lag6':           dict(cgm_lag_tau=6.0),
    'gain087':        dict(cgm_gain=0.87),
    'offset107':      dict(cgm_offset=10.7),
    'gap_realistic':  dict(cgm_dropout_prob=0.0008, cgm_dropout_len=30.0),
    'gap_stress':     dict(cgm_dropout_prob=0.0035, cgm_dropout_len=30.0),
    'combined':       dict(cgm_lag_tau=6.0, cgm_gain=0.87, cgm_dropout_prob=0.0008, cgm_dropout_len=30.0),
}

RESULT_COLUMNS = ['run', 'agent', 'patient_id', 'train_seed', 'checkpoint', 'condition', 'trial',
                  'sim_seed', 'steps_alive', 'failure', 'failure_type', 'sensor_failure', 'min_bg', 'max_bg',
                  'ri', 'normo', 'hypo', 'sev_hypo', 'hyper', 'sev_hyper', 'lgbi', 'hgbi']
# All outcome columns (failure, ri, normo, hypo, ...) are computed on TRUE glucose.
# sensor_failure = whether the authors' sensor-based rule (CGM <= 40 or >= 600) would have
# declared a failure during the same day; kept only to measure how much that rule misleads.
TRACES_KEPT = 5  # keep step-by-step logs of the first N trials per run x condition


class _FastParams:
    """Same patient parameters as the pandas Series simglucose uses, but read as plain attributes.
    simglucose reads them ~25 times per ODE call through pandas, which is very slow.
    Values are identical, so results do not change (checked: same output with --slow_sim)."""
    def __init__(self, series):
        self.__dict__.update({k: series[k] for k in series.index})
        self.iloc = series.iloc  # simglucose uses params.iloc[2:15] for the initial state


def speed_up_simglucose():
    import pandas as pd
    from simglucose.patient.t1dpatient import T1DPatient
    original_init = T1DPatient.__init__

    def fast_init(self, params, *a, **k):
        original_init(self, params, *a, **k)
        if isinstance(self._params, pd.Series):
            self._params = _FastParams(self._params)
    T1DPatient.__init__ = fast_init


def load_run_args(run_dir):
    with open(os.path.join(run_dir, 'args.json')) as f:
        return SimpleNamespace(**json.load(f))


def last_checkpoint(run_dir):
    files = glob.glob(os.path.join(run_dir, 'checkpoints', 'episode_*_Actor.pth'))
    if not files:
        return None
    return max(int(os.path.basename(f).split('_')[1]) for f in files)


def torch_load(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:  # older torch without weights_only
        return torch.load(path, map_location='cpu')


def load_policy(args, run_dir, episode):
    if args.agent == 'g2p2c':
        from agents.g2p2c.models import ActorCritic
    elif args.agent == 'ppo':
        from agents.ppo.models import ActorCritic
    else:
        raise ValueError('only g2p2c and ppo are supported, got ' + args.agent)
    policy = ActorCritic(args, False, '', '', 'cpu')
    ck = os.path.join(run_dir, 'checkpoints', 'episode_{}_'.format(episode))
    policy.Actor = torch_load(ck + 'Actor.pth')
    policy.Critic = torch_load(ck + 'Critic.pth')
    policy.eval()
    return policy


def get_worker_class(agent):
    if agent == 'g2p2c':
        from agents.g2p2c.worker import Worker
    else:
        from agents.ppo.worker import Worker

    class EvalWorker(Worker):
        """Same as the authors' Worker, with two changes to the start-of-day check only:
        1. the 110-130 mg/dL check uses the error-free reading (clean_CGM_avg), so every sensor
           condition accepts exactly the same patient starts (paired design);
        2. rejected starts are retried in a loop instead of recursively (no RecursionError).
        Everything else (warm-up hour, meal check, test day) is the original code."""

        def init_env(self):
            if not self.reinit_flag:
                self.episode += 1
            while True:
                self.counter = 0
                self.init_state = self.env.reset()
                self.cur_state, self.feat = self.state_space.update(cgm=self.init_state.CGM, ins=0, meal=0)
                self.pump.calibrate(self.init_state)
                if self.warm_up_ok():
                    return

        def warm_up_ok(self):
            """Original calibration_process, returning True if the start is accepted."""
            meal_in_warm_up, cur_cgm = False, 0
            sensor = self.env.unwrapped.env.sensor
            for t in range(0, self.calibration):  # open-loop warm-up (1 h)
                state, reward, is_done, info = self.env.step(self.std_basal)
                cur_cgm = getattr(sensor, 'clean_CGM_avg', state.CGM)  # error-free reading for the check
                self.cur_state, self.feat = self.state_space.update(cgm=state.CGM, ins=self.std_basal,
                                                                    meal=info['remaining_time'], hour=self.counter,
                                                                    meal_type=info['meal_type'])
                meal_in_warm_up = info['meal_type'] != 0
            self.reinit_flag = meal_in_warm_up or cur_cgm < 110 or cur_cgm > 130
            return not self.reinit_flag

        def rollout(self, policy):
            """Test day, step by step as in the authors' rollout (testing mode), with one change:
            the agent still sees the (faulty) CGM, but the day is judged on TRUE glucose:
            it stops when true glucose <= 40 or >= 600, and all metrics use true glucose."""
            if hasattr(self, 'CGPredHorizon'):  # G2P2C only; kept so the agent behaves exactly as in the original
                self.bgp_buffer.clear()
                self.CGPredHorizon.reset()
            self.init_env()
            sim = self.env.unwrapped.env  # simglucose simulator: holds the true glucose (BG)
            cgm_trace, bg_trace, ins_trace, meal_trace = [], [], [], []
            sensor_failure = 0
            for _ in range(self.max_test_epi_len):
                policy_step = policy.get_action(self.cur_state, self.feat)
                rl_action, pump_action = self.pump.action(agent_action=policy_step['action'][0],
                                                          prev_state=self.init_state, prev_info=None)
                state, _reward, _done, info = self.env.step(pump_action)
                if hasattr(self, 'CGPredHorizon'):
                    self.CGPredHorizon.update(self.cur_state, self.feat, policy_step['action'][0], state.CGM, policy)
                self.cur_state, self.feat = self.state_space.update(cgm=state.CGM, ins=pump_action,
                                                                    meal=info['remaining_time'], hour=(self.counter + 1),
                                                                    meal_type=info['meal_type'], carbs=info['future_carb'])
                true_bg = sim.BG_hist[-1]  # true glucose over the last 5 min (what the sensor tries to measure)
                cgm_trace.append(state.CGM)
                bg_trace.append(true_bg)
                ins_trace.append(pump_action)
                meal_trace.append(info['meal'] * info['sample_time'])
                if state.CGM <= 40 or state.CGM >= 600:
                    sensor_failure = 1
                self.counter += 1
                if true_bg <= 40 or true_bg >= 600:
                    break
            failure = int(bg_trace[-1] <= 40 or bg_trace[-1] >= 600)
            failure_type = ('low' if bg_trace[-1] <= 40 else 'high') if failure else ''
            normo, hypo, sev_hypo, hyper, lgbi, hgbi, ri, sev_hyper = time_in_range(
                list(bg_trace), meal_trace, ins_trace, self.episode, self.counter, display=False)
            with open(os.path.join(self.args.experiment_dir, 'testing', 'data',
                                   'trace_' + str(self.worker_id) + '.csv'), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['t', 'cgm', 'true_bg', 'insulin', 'meal'])
                for t in range(len(bg_trace)):
                    w.writerow([t, cgm_trace[t], bg_trace[t], ins_trace[t], meal_trace[t]])
            return dict(steps_alive=self.counter, failure=failure, failure_type=failure_type,
                        sensor_failure=sensor_failure, min_bg=min(bg_trace), max_bg=max(bg_trace),
                        ri=ri, normo=normo, hypo=hypo, sev_hypo=sev_hypo, hyper=hyper,
                        sev_hyper=sev_hyper, lgbi=lgbi, hgbi=hgbi)

    return EvalWorker


def validation_args(run_args, condition, out_dir):
    """Same testing scenario as in the original run(): fixed meals, no variance."""
    a = deepcopy(run_args)
    a.device = 'cpu'
    a.meal_amount = [40, 20, 80, 10, 60, 30]
    a.meal_variance = [1e-8] * 6
    a.time_variance = [1e-8] * 6
    a.meal_prob = [1, -1, 1, -1, 1, -1]
    for k, v in NO_ERROR.items():
        setattr(a, k, v)
    for k, v in CONDITIONS[condition].items():
        setattr(a, k, v)
    a.experiment_dir = out_dir
    os.makedirs(os.path.join(out_dir, 'testing', 'data'), exist_ok=True)
    return a


def list_runs():
    rows = []
    for run_dir in sorted(glob.glob(os.path.join(MAIN_PATH, 'results', '*'))):
        if not os.path.isfile(os.path.join(run_dir, 'args.json')):
            continue
        a = load_run_args(run_dir)
        rows.append((os.path.basename(run_dir), a.agent, a.patient_id, a.seed,
                     getattr(a, 'planning_lr', '-'), last_checkpoint(run_dir)))
    print('{:<28} {:<7} {:>7} {:>5} {:>12} {:>16}'.format('run', 'agent', 'patient', 'seed',
                                                         'planning_lr', 'last checkpoint'))
    for r in rows:
        print('{:<28} {:<7} {:>7} {:>5} {:>12} {:>16}'.format(*[str(x) for x in r]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--list', action='store_true', help='list trained runs and exit')
    p.add_argument('--runs', nargs='+', default=[], help='run folders inside results/')
    p.add_argument('--conditions', nargs='+', default=list(CONDITIONS), choices=list(CONDITIONS))
    p.add_argument('--n_trials', type=int, default=100)
    p.add_argument('--first_seed', type=int, default=6000, help='6000 = original validation seeds')
    p.add_argument('--checkpoint', type=int, default=-1, help='-1 = last saved checkpoint')
    p.add_argument('--out', type=str, default='sensor_eval')
    p.add_argument('--slow_sim', action='store_true', help='do not apply the simglucose speed-up')
    p.add_argument('--keep_traces', type=int, default=TRACES_KEPT,
                   help='keep the step-by-step traces of the first N trials (default 5). Results are not affected.')
    opt = p.parse_args()
    if not opt.slow_sim:
        speed_up_simglucose()

    if opt.list:
        list_runs()
        return
    if not opt.runs:
        p.error('give --runs (use --list to see them)')

    patients, env_ids = get_patient_env()
    out_root = os.path.join(MAIN_PATH, 'results', opt.out)
    os.makedirs(out_root, exist_ok=True)
    res_path = os.path.join(out_root, 'results.csv')
    done = set()
    if os.path.isfile(res_path):  # resume: skip what is already in results.csv
        with open(res_path) as f:
            for r in csv.DictReader(f):
                done.add((r['run'], r['condition'], int(r['trial'])))
    else:
        with open(res_path, 'w', newline='') as f:
            csv.writer(f).writerow(RESULT_COLUMNS)
    with open(os.path.join(out_root, 'conditions.json'), 'w') as f:
        json.dump({c: {**NO_ERROR, **CONDITIONS[c]} for c in opt.conditions}, f, indent=2)

    unique_id = 900000  # gym needs a new env id for every simulator we create
    for run in opt.runs:
        run_dir = os.path.join(MAIN_PATH, 'results', run)
        run_args = load_run_args(run_dir)
        episode = opt.checkpoint if opt.checkpoint >= 0 else last_checkpoint(run_dir)
        policy = load_policy(run_args, run_dir, episode)
        Worker = get_worker_class(run_args.agent)
        print('\n=== {} | {} | patient {} | seed {} | checkpoint {} ==='.format(
            run, run_args.agent, run_args.patient_id, run_args.seed, episode))

        for cond in opt.conditions:
            cond_dir = os.path.join(out_root, 'traces', run, cond)
            args = validation_args(run_args, cond, cond_dir)
            t0, n_fail, ris = time.time(), 0, []
            for i in range(opt.n_trials):
                if (run, cond, i) in done:
                    continue
                sim_seed = opt.first_seed + i
                torch.manual_seed(sim_seed)  # same policy noise in every condition (paired)
                np.random.seed(sim_seed)
                random.seed(sim_seed)
                unique_id += 1
                worker = Worker(args, 'testing', patients, env_ids, sim_seed, unique_id, 'cpu')
                with torch.no_grad():
                    out = worker.rollout(policy)
                n_fail += out['failure']
                ris.append(out['ri'])
                with open(res_path, 'a', newline='') as f:
                    csv.writer(f).writerow([run, run_args.agent, run_args.patient_id, run_args.seed, episode,
                                            cond, i, sim_seed] + [out[c] for c in RESULT_COLUMNS[8:]])
                registry.env_specs.pop(worker.env_id, None)
                if i >= opt.keep_traces:  # keep disk use small
                    for f in glob.glob(os.path.join(cond_dir, 'testing', 'data', '*_' + str(unique_id) + '.csv')):
                        os.remove(f)
                del worker
            if ris:
                print('  {:<14} trials {:>4}  failures {:>4} ({:5.1f}%)  mean RI {:7.2f}  [{:.0f} s]'.format(
                    cond, len(ris), n_fail, 100 * n_fail / len(ris), float(np.mean(ris)), time.time() - t0))
    print('\nDone. Results in', res_path)


if __name__ == '__main__':
    main()
