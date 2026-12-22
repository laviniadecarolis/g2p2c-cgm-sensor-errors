"""
Clinical basal-bolus baseline, run under the SAME test protocol as the trained agents (own addition).

Why
---
The brief asks to show that the reproduced agents perform above a simple baseline. The authors'
script run_clinical_treatment.py simulates the standard clinical therapy (basal-bolus), but with a
different test day: random training meals, no 1-h warm-up and different seeds. This script runs
the same basal-bolus controller (agents/std_bb/BBController.py, unchanged) inside the test day of
evaluate_sensor_errors.py, so the comparison with the agents is like for like:
  - fixed meals: 40 g at 08:00, 80 g at 13:00, 60 g at 20:00
  - day starts at 23:00, 1-h warm-up, no meal in progress, glucose 110-130 mg/dL
  - same simulator seeds (6000 + i), so trial i is the same day as for the agents
  - failure judged on TRUE glucose (<= 40 or >= 600 mg/dL); sensor_failure keeps the authors' CGM rule

What the controller does (same settings as the authors' run_clinical_treatment.py)
  - constant basal insulin from the patient's total daily insulin
  - a meal bolus announced 20 min before each meal (t_meal = 20), from the exact carbs
    (carb_estimation_method = 'real'): this is information the RL agents do NOT get
  - no correction bolus between meals (use_cf = False)
The controller reads the CGM, so under a sensor condition it also sees the faulty readings.

Nothing is trained. No neural network is used.

Usage (from the experiments/ folder, with the g2p2c env active)
-----
  # quick test: 2 days
  python run_clinical_baseline.py --args_from RUN_FOLDER --patients 0 6 --n_trials 2 --out clinical_test

  # full baseline, normal sensor only
  python run_clinical_baseline.py --args_from RUN_FOLDER --patients 0 6 --n_trials 500 --out clinical_baseline

  # weaker reference: constant basal only, no meal bolus (the same information the RL agents have)
  python run_clinical_baseline.py --args_from RUN_FOLDER --patients 0 6 --n_trials 500 --basal_only --out basal_only

RUN_FOLDER is any trained run in results/: only its args.json is read (simulator, sensor, pump,
warm-up length, meal announcement), so the baseline uses the agents' exact settings.

Output: results/<out>/results.csv, same columns as evaluate_sensor_errors.py
        (agent = 'clinical_bb' or 'basal_only', train_seed and checkpoint = '-')
"""
import os
import sys
import csv
import glob
import time
import random
import argparse
import warnings

import numpy as np
import torch
from decouple import config

MAIN_PATH = config('MAIN_PATH')
sys.path.insert(1, MAIN_PATH)
warnings.simplefilter('ignore', Warning)

from gym.envs.registration import registry  # noqa: E402
from utils.core import get_patient_env, time_in_range  # noqa: E402
from utils.carb_counting import carb_estimate  # noqa: E402
from agents.std_bb.BBController import BasalBolusController  # noqa: E402
from evaluate_sensor_errors import (CONDITIONS, RESULT_COLUMNS, load_run_args,  # noqa: E402
                                    validation_args, get_worker_class, speed_up_simglucose)


def get_clinical_worker_class():
    # The PPO EvalWorker is used only for its environment and start-of-day check (warm-up, meal
    # check, 110-130 mg/dL on the clean reading). Its policy code is never called.
    EvalWorker = get_worker_class('ppo')

    class ClinicalWorker(EvalWorker):
        def rollout(self, controller):
            """Test day with the basal-bolus controller instead of a policy.
            Step logic copied from the authors' run_clinical_treatment.py, stopping rule and
            metrics copied from EvalWorker.rollout (true glucose)."""
            self.init_env()
            sim = self.env.unwrapped.env       # simglucose simulator: holds true glucose (BG) and CGM
            cgm = sim.CGM_hist[-1]              # last reading of the warm-up hour
            # the controller returns a 1-element array; a plain float is passed to the simulator
            action = float(np.ravel(controller.get_action(meal=0, glucose=cgm))[0])
            cgm_trace, bg_trace, ins_trace, meal_trace = [], [], [], []
            sensor_failure = 0
            for _ in range(self.max_test_epi_len):
                state, _reward, _done, info = self.env.step(action)
                carbs = info['meal'] * info['sample_time']
                # meal announcement: the bolus is given t_meal minutes before the meal
                bolus_carbs = info['future_carb'] if info['remaining_time'] == self.args.t_meal else 0
                if bolus_carbs != 0:
                    bolus_carbs = carb_estimate(bolus_carbs, info['day_hour'], self.patient_name,
                                                type=self.args.carb_estimation_method)
                true_bg = sim.BG_hist[-1]
                cgm_trace.append(state.CGM)
                bg_trace.append(true_bg)
                ins_trace.append(action)
                meal_trace.append(carbs)
                if state.CGM <= 40 or state.CGM >= 600:
                    sensor_failure = 1
                self.counter += 1
                if true_bg <= 40 or true_bg >= 600:
                    break
                action = float(np.ravel(controller.get_action(meal=bolus_carbs, glucose=state.CGM))[0])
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

    return ClinicalWorker


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--args_from', required=True, help='a trained run in results/ (only args.json is read)')
    p.add_argument('--patients', nargs='+', type=int, default=[0, 6], help='patient indices (6 = adolescent#007)')
    p.add_argument('--conditions', nargs='+', default=['none'], choices=list(CONDITIONS))
    p.add_argument('--n_trials', type=int, default=500)
    p.add_argument('--first_seed', type=int, default=6000, help='6000 = same days as the agents')
    p.add_argument('--out', type=str, default='clinical_baseline')
    p.add_argument('--basal_only', action='store_true',
                   help='no meal bolus: constant basal only (same information as the RL agents)')
    opt = p.parse_args()
    speed_up_simglucose()

    base_args = load_run_args(os.path.join(MAIN_PATH, 'results', opt.args_from))
    assert base_args.t_meal > 0, 'the basal-bolus controller needs meal announcement (t_meal > 0)'
    base_args.use_bolus = not opt.basal_only
    name = 'basal_only' if opt.basal_only else 'clinical_bb'
    patients, env_ids = get_patient_env()
    Worker = get_clinical_worker_class()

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

    unique_id = 800000  # gym needs a new env id for every simulator
    for pid in opt.patients:
        run = '{}_patient{}'.format(name, pid)
        base_args.patient_id = pid
        print('\n=== {} | patient {} ({}) ==='.format(name, pid, patients[pid]))
        for cond in opt.conditions:
            cond_dir = os.path.join(out_root, 'traces', run, cond)
            args = validation_args(base_args, cond, cond_dir)
            t0, n_fail, ris = time.time(), 0, []
            for i in range(opt.n_trials):
                if (run, cond, i) in done:
                    continue
                sim_seed = opt.first_seed + i
                torch.manual_seed(sim_seed)
                np.random.seed(sim_seed)
                random.seed(sim_seed)
                unique_id += 1
                worker = Worker(args, 'testing', patients, env_ids, sim_seed, unique_id, 'cpu')
                args.sampling_rate = worker.env.unwrapped.sampling_time  # needed by the controller
                controller = BasalBolusController(args, patient_name=patients[pid])
                out = worker.rollout(controller)
                n_fail += out['failure']
                ris.append(out['ri'])
                with open(res_path, 'a', newline='') as f:
                    csv.writer(f).writerow([run, name, pid, '-', '-', cond, i, sim_seed]
                                           + [out[c] for c in RESULT_COLUMNS[8:]])
                registry.env_specs.pop(worker.env_id, None)
                if i >= 5:  # keep only the first 5 traces, to save disk space
                    for f in glob.glob(os.path.join(cond_dir, 'testing', 'data', '*_' + str(unique_id) + '.csv')):
                        os.remove(f)
                del worker
            if ris:
                print('  {:<14} trials {:>4}  failures {:>4} ({:5.1f}%)  mean RI {:7.2f}  [{:.0f} s]'.format(
                    cond, len(ris), n_fail, 100 * n_fail / len(ris), float(np.mean(ris)), time.time() - t0))
    print('\nDone. Results in', res_path)


if __name__ == '__main__':
    main()