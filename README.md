# Robustness of model-based and model-free RL glucose controllers to realistic CGM errors

BIOE70077 Reinforcement Learning for Bioengineers, Imperial College London (2026–27), coursework.
Author: Lavinia de Carolis. The paper is submitted separately on Canvas and is not in this repository until it has been marked.

> **Version for the paper:** tag `v1.0-submission`.

## Coursework task

Continuous glucose monitors (CGMs) are affected by delay, calibration errors and data gaps, but RL controllers
for the artificial pancreas are usually evaluated with an ideal or default sensor.
This work asks: **are already-trained RL glucose controllers robust to realistic CGM errors, and is the
model-based G2P2C more robust than the model-free PPO?**
Hypothesis (stated before the experiments): G2P2C would be less affected than PPO, because its learned glucose
model and planning could compensate for unreliable readings. The hypothesis is rejected if, under the same sensor
error, the failure rate of G2P2C changes at least as much as that of PPO.

## Source paper and repository

- **Paper:** C. Hettiarachchi, N. Malagutti, C. J. Nolan, H. Suominen, E. Daskalaki. *G2P2C — A modular
  reinforcement learning algorithm for glucose control by glucose prediction and planning in Type 1 Diabetes.*
  Biomed. Signal Process. Control 90:105839, 2024. doi:10.1016/j.bspc.2023.105839
- **Code:** https://github.com/RL4H/G2P2C, starting from commit **`37f7b7e`** (12 May 2025, "improve readme").
  The original README is kept as `README_original.md`.
- **Simulator:** simglucose v0.2.2 (J. Xie, https://github.com/jxx123/simglucose), UVA/Padova 2008 model.

## Your contribution

**Inherited, used unchanged:** the G2P2C and PPO implementations (`agents/`), the training script
(`experiments/run_RL_agent.py`, apart from the two options below), the simulation set-up (`utils/`, apart from the
hooks below), the authors' basal-bolus controller (`agents/std_bb/`) and their validation protocol.

**Entirely mine (new files):**

| File | What it does |
|---|---|
| `utils/cgm_errors.py` | A CGM sensor that can add realistic errors: extra lag, calibration gain and offset, data gaps |
| `experiments/evaluate_sensor_errors.py` | Tests trained agents under each sensor condition (paired days, failure judged on true glucose) |
| `experiments/run_clinical_baseline.py` | Runs the authors' basal-bolus controller (and a basal-only variant) with the same test protocol as the agents |
| `analysis/reproduction_table.py` | Builds Table Y (reproduction) from the authors' validation files |
| `analysis/sensor_analysis.ipynb` | All other tables, statistics and figures of the paper |
| `analysis/export_configs.py` | Copies each agent's `args.json` into `configs/` |
| `analysis/compute_time.py` | Training time of every agent, from the files saved by the training code |
| `scripts/pack_results.sh`, `scripts/unpack_results.sh` | Store the per-day raw files as two archives, and extract them again |

**Modified (small hooks in inherited files):**

| File | Change |
|---|---|
| `utils/options.py` | Six options for the sensor errors, plus `--ablation_no_planning` and `--ablation_no_model_learning` (both 0 by default) |
| `utils/extended_T1DSimEnv.py` | Selects the new sensor when any error is enabled. With all errors off, readings are identical to the original sensor |
| `experiments/run_RL_agent.py` | For `--agent g2p2c`, the two ablation options switch off planning (`use_planning`) and model learning (`aux_mode`). By default the behaviour is the original one |
| `.github/workflows/python-app.yml` | Removed. The authors' CI installs GPU PyTorch for Linux and fails on every push |

## Installation

Hardware and software used for every result: MacBook Pro 13-inch (2020), Apple M1, 16 GB RAM,
macOS Sonoma 14.3, **CPU only**, Python 3.10.12 (conda).

```bash
git clone https://github.com/laviniadecarolis/g2p2c-cgm-sensor-errors.git
cd g2p2c-cgm-sensor-errors
git checkout v1.0-submission
conda create -n g2p2c python=3.10.12
conda activate g2p2c
pip install -r requirements-mac.txt        # macOS / CPU versions
# exact versions of every package used: requirements-lock.txt
```

## Data and environment setup

No dataset is needed. All data come from the simglucose simulator, which is installed with the requirements above.

The code finds the repository through an environment variable. Create a file `.env` in the repository root with:

```
MAIN_PATH=/absolute/path/to/g2p2c-cgm-sensor-errors
```

**Quick check that everything works** (a few minutes). Evaluate one trained agent on 2 days:

```bash
cd experiments
python evaluate_sensor_errors.py --runs ppo_adol7_s1 --conditions none lag6 --n_trials 2 --out smoke_eval
```

**Trained models.** The final checkpoint of every agent (`results/<run>/checkpoints/episode_195_*`) is in the online
repository at the tag above. Following the brief, checkpoints are not included in the supplementary zip.

## Running the experiments

All commands are run from `experiments/`. Hyperparameters are the authors' defaults (`agents/*/parameters.py`).
The full set used by each agent is saved in `configs/<run>.json`. Patients: `--patient_id 0` = Adolescent0
(simglucose `adolescent#001`), `--patient_id 6` = Adolescent6 (`adolescent#007`). Run folders use the simglucose
numbering (`adol1`, `adol7`). Training seeds: 1, 2, 3.

### Training (18 main agents and 6 ablation agents)

```bash
# PPO, the model-free baseline (patient 0 or 6, seed 1-3)
python run_RL_agent.py --agent ppo --folder_id ppo_adol7_s1 --patient_id 6 --return_type average \
  --action_type exponential --device cpu --seed 1 --debug 0

# G2P2C with the planning learning rate of the released code (1e-4, default)
python run_RL_agent.py --agent g2p2c --folder_id g2p2c_adol7_s1 --patient_id 6 --return_type average \
  --action_type exponential --device cpu --seed 1 --debug 0

# G2P2C with the planning learning rate of the paper (3e-4)
python run_RL_agent.py --agent g2p2c --folder_id g2p2c_adol7_plr3e4_s1 --patient_id 6 --return_type average \
  --action_type exponential --device cpu --seed 1 --debug 0 --planning_lr 3e-4

# Ablation 1: G2P2C (3e-4) without planning (Adolescent6 only)
python run_RL_agent.py --agent g2p2c --folder_id g2p2c_adol7_noplan_s1 --patient_id 6 --return_type average \
  --action_type exponential --device cpu --seed 1 --debug 0 --ablation_no_planning 1 --planning_lr 3e-4

# Ablation 2: G2P2C (3e-4) without planning and without model learning (Adolescent6 only)
python run_RL_agent.py --agent g2p2c --folder_id g2p2c_adol7_nomodel_s1 --patient_id 6 --return_type average \
  --action_type exponential --device cpu --seed 1 --debug 0 --ablation_no_planning 1 \
  --ablation_no_model_learning 1 --planning_lr 3e-4
```

Each run trains for 196 rollouts of 4096 steps (about 800,000 steps). At the end, the authors' code validates the
agent on 500 days (seeds 6000–6499) and saves the final checkpoint.

### Sensor-error evaluation (main result)

Seven sensor conditions (`none`, `lag6`, `gain087`, `offset107`, `gap_realistic`, `gap_stress`, `combined`),
200 test days per agent and condition, test seeds 6000–6199 (the same days in every condition). Run in three processes:

```bash
python evaluate_sensor_errors.py --runs g2p2c_adol1_plr3e4_s1 g2p2c_adol1_plr3e4_s2 g2p2c_adol1_plr3e4_s3 \
  g2p2c_adol7_plr3e4_s1 g2p2c_adol7_plr3e4_s2 g2p2c_adol7_plr3e4_s3 --n_trials 200 --out sensor_eval_v3_A
python evaluate_sensor_errors.py --runs ppo_adol1_s1 ppo_adol1_s2 ppo_adol1_s3 \
  ppo_adol7_s1 ppo_adol7_s2 ppo_adol7_s3 --n_trials 200 --out sensor_eval_v3_B
python evaluate_sensor_errors.py --runs g2p2c_adol1_s1 g2p2c_adol1_s2 g2p2c_adol1_s3 \
  g2p2c_adol7_s1 g2p2c_adol7_s2 g2p2c_adol7_s3 --n_trials 200 --out sensor_eval_v3_C
```

### Insulin traces of all 200 days (G2P2C 3e-4, Adolescent6)

The same evaluation, keeping every trace (results identical to the main evaluation):

```bash
python evaluate_sensor_errors.py --runs g2p2c_adol7_plr3e4_s1 --conditions none offset107 gain087 \
  --n_trials 200 --keep_traces 200 --out traces_full_s1        # same for s2, s3
```

### Ablation evaluation

```bash
python evaluate_sensor_errors.py --runs g2p2c_adol7_noplan_s1 --n_trials 200 --keep_traces 200 --out sensor_eval_noplan_s1
python evaluate_sensor_errors.py --runs g2p2c_adol7_nomodel_s1 --n_trials 200 --keep_traces 200 --out sensor_eval_nomodel_s1
# same for s2, s3
```

### Reference controllers

```bash
python run_clinical_baseline.py --args_from ppo_adol1_s1 --n_trials 500 --out clinical_baseline
python run_clinical_baseline.py --args_from ppo_adol1_s1 --n_trials 500 --basal_only --out basal_only
```

### Runs executed but not used in the paper

Every run that was executed is listed here, including failed and superseded ones.

| Run(s) | Date | What happened | Kept? |
|---|---|---|---|
| `sensor_eval_A/B/C` (v1) | 29 Nov 2026 | Stopped after about 11 min (1,803 of about 25,000 days) with a RecursionError under the offset condition. The start-of-day check used the faulty sensor reading, so with an offset valid starts became rare, and days were no longer paired across conditions. Fixed by checking the start on the clean reading | `results/old/`, `experiments/old/` |
| `sensor_eval_v2_A/B/C` (v2) | 30 Nov 2026 | Complete (25,200 days), but failures were judged on the sensor reading, which mixes sensor error with control quality. Replaced by v3, which judges failures on true glucose | `results/old/`, `experiments/old/` |
| `g2p2c_adol7_noplan_s1`–`s3`, first attempt | 9 Dec 2026 | Launched with `--use_planning no`, but `run_RL_agent.py` forces planning on for G2P2C, so these were full G2P2C agents. Stopped early. The option `--ablation_no_planning` was added | Deleted |
| `g2p2c_adol7_noplan_s1`–`s3`, second attempt | 9 Dec 2026 | Crashed at start (matrix shape error) because the line `args = set_args(args)` was removed by mistake while editing `run_RL_agent.py`. Line restored and runs relaunched (third attempt, used in the paper) | Deleted |
| `sensor_eval_nomodel_s3`, first attempt | 14 Dec 2026 | The same evaluation was launched by mistake in two terminals at once, so both processes wrote to the same results file and log (400 rows per condition instead of 200). Not used. Evaluation re-run on 16 Dec 2026 | `results/old/sensor_eval_nomodel_s3_duplicated`, `experiments/old/sensor_eval_nomodel_s3_duplicated.log` |
| `sensor_eval_test`, `test2`, `test3`, `clinical_test` | 29 Nov – 10 Dec 2026 | Short checks (2–10 days) that the scripts ran, before the full evaluations | Deleted |
| `smoke_ppo`, `smoke_g2p2c` | before 29 Nov 2026 | Very short training runs to check the installation | `results/` |
## Expected runtime

Measured on the hardware listed under Installation. Training times come from `python analysis/compute_time.py`,
which sums the time of every rollout saved by the training code (`results/<run>/experiment_summary.csv`) and writes
`results/tables/compute_time.csv`. They exclude the final 500-day validation, which the training code does not time.

| Step | Time |
|---|---|
| Training, one PPO agent | 4.4–14.2 h (mean 7.5 h) |
| Training, one G2P2C (3e-4) agent | 9.3–10.2 h (mean 9.8 h) |
| Training, one G2P2C (1e-4) agent | 8.3–18.2 h (mean 12.8 h) |
| Training, one G2P2C agent without planning | 5.4–6.0 h (mean 5.8 h) |
| Training, one G2P2C agent without planning and model learning | 5.8–5.9 h (mean 5.9 h) |
| Sensor evaluation, 6 agents × 7 conditions × 200 days | about 3.5 h per process |
| Reference controllers, 2 patients × 500 days | about 15 min each |
| All tables and figures | under 1 min |

Several runs were executed in parallel, which explains part of the variation. Total training time: 215.4 h.

## Regenerating figures and tables

The per-day raw files are stored as two archives, so that the repository stays small. Extract them first:

```bash
bash scripts/unpack_results.sh             # extracts results/archives/*.zip into results/<run>/
python analysis/reproduction_table.py      # Table Y  -> results/tables/table_Y_reproduction.csv
```

Then open `analysis/sensor_analysis.ipynb` and run all cells (Run All). It reads only the `results.csv` files and
traces in `results/` and produces:

| Paper | Notebook section | Output file |
|---|---|---|
| Table Z (failure rate under sensor errors) | 7 | `results/tables/table_Z_sensor_failures.csv` |
| RI results (supplementary) | 7 | `results/tables/table_S_ri_changes.csv` |
| Reference controllers (Section 9.1) | 8 | `results/tables/table_reference_controllers.csv` |
| Insulin after lunch (Discussion) | 9 | printed in the notebook |
| Table W (ablation) | 10–11 | `results/tables/table_W_ablation.csv` |
| Figure X | 5 | `figures/fig_main.pdf` |

Statistics: exact McNemar test for failure rates, Wilcoxon signed-rank test for RI and insulin, Holm correction,
95% CIs by percentile bootstrap (2000 resamples within each agent, fixed random seed 0).

### Folder layout

The brief suggests folder names for the supplementary folder. This repository keeps the layout of the original
code, so that inherited files stay where the authors put them. The table shows where each suggested item is.

| Suggested by the brief | Where it is here |
|---|---|
| `src/` (code) | `agents/`, `utils/`, `environments/` (inherited, with the hooks above) and the scripts in `experiments/` |
| `configs/` | `configs/`, one file per trained agent (`args.json` without local paths) |
| `scripts/` | `experiments/` (training and evaluation), `analysis/` (tables, statistics, figures) and `scripts/` (packing the raw results) |
| `results/raw/` | `results/<evaluation>/results.csv`, `results/archives/<run>.zip` (per-day files, see above), `experiments/*.log` |
| `figures/` | `figures/`, the figures exactly as they appear in the paper |
| `requirements.txt` | `requirements-mac.txt` (to install) and `requirements-lock.txt` (exact versions) |
| Licence and attribution | `LICENSE.txt` and the section "Citation and licence" below |

Other folders from the original repository (`visualiser/`, `docs/`, `img/`) are unchanged and not used by this work.

## Known limitations

- Scaled reproduction: 2 adolescent patients (the paper uses 20 patients) and 3 training seeds.
- Errors are applied at test time only. Agents are trained with the default sensor.
- One-day tests with fixed meals, and no multi-day calibration drift.
- Gain and offset come from an adult Dexcom G6 error model, while the patients are adolescents, and the sensor
  noise is still the simulator's GuardianRT noise. The extra lag (τ = 6 min) is a stress test, and gap rates are approximate.
- During a gap the last reading is held, whereas a real CGM shows no value.
- Simulator results are not clinical evidence.

## Generative AI acknowledgement and collaboration

I used Claude (Claude Opus 5) (Anthropic, https://claude.ai) to understand the G2P2C code, to write analysis and
evaluation scripts, which I read, ran and checked myself, to verify details of the original paper and of the
coursework brief, and to revise the English of my drafts. Within Claude, I also used its web search (Anthropic)
to find and check the related literature. No other agents, plugins or MCP servers were used.
I confirm that the submitted work is my own and that every reported result comes from my own logged runs.

Collaboration: none. This work was carried out individually.

## Citation and licence

- G2P2C code: MIT licence, Copyright (c) 2022 Chirath Yudara Hettiarachchi (see `LICENSE.txt`, kept unchanged).
  Please cite the paper above when reusing it.
- simglucose: MIT licence, Jinyu Xie.
- My additions are released under the same MIT licence.
