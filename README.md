# Zeroth Law RL — Peer Reproduction Package

Self-contained codebase, pretrained policy checkpoints, unit/contract tests, training telemetry, and reference metrics for reproducing **"Safe AI Without Sabotage: Coupled Nordhaus RICE + AI Economist Constrained RL"** (Stages 0–6).

---

## 1. Tested Environment & Hardware

| Component | Tested Specification |
|---|---|
| **Python** | `3.12.11` (64-bit) |
| **PyTorch** | `2.11.0+cu128` (`CUDA 12.8`) |
| **GPU** | Single NVIDIA GeForce RTX 5080 (`16 GB` VRAM) |
| **Key Packages** | `gymnasium==1.4.0`, `numpy==2.5.4`, `scipy==1.18.1`, `matplotlib==3.11.2`, `pillow==12.3.0`, `pytest==9.1.1` |

> **GPU Requirement:** Unit tests (`pytest`) and `evitable_conflict` run on CPU/GPU, whereas the vectorized `rice_economist` training scripts and `500`-seed CUDA Graph million-step benchmarks require a CUDA-capable NVIDIA GPU (`torch.cuda.is_available() == True`). Stages targeting `500M`–`1B` virtual agents (`train_10h_experiment.py`, `train_15h_experiment.py`) require `~11–16 GB` VRAM; all `1M`-agent scripts (`train_1m_closed_loop_v2.py`, `eval_500seeds_1m_steps.py`) run comfortably in under `6 GB` VRAM.

---

## 2. Environment Setup

Run all commands from inside this `peer_reproduction/` directory:

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 2. Install CUDA-enabled PyTorch (CUDA 12.8 example; match your GPU driver)
pip install torch>=2.6.0 --index-url https://download.pytorch.org/whl/cu128

# 3. Install remaining dependencies
pip install -r requirements.txt
```

*(Optional)* Set `ZEROTHLAW_OUTPUT_DIR=/path/to/export` if you want evaluation/training scripts to copy generated plots and summary JSONs to an extra external directory in addition to writing inside `rice_economist/`.

---

## 3. Directory Map

| Path | Contents |
|---|---|
| `rice_economist/` | Coupled Nordhaus RICE + AI Economist GPU environment (`config.py`, `rice_macro.py`, `micro_market.py`, `auditor.py`, `coupled_env.py`, `agents.py`), all stage training scripts, evaluation suites, chart generators, and the `6` final model checkpoints (`*.pt`) |
| `rice_economist/logs/` | Saved `task-1486.log` telemetry from the 15.9-hour `1B`-agent training run (used by `generate_15h_comprehensive_charts.py`) |
| `evitable_conflict/` | Lightweight Phase-0 Gymnasium benchmark (`envs/`, `baselines/`, `evaluation/`) validating the specification loophole & Susan Calvin statistical probes |
| `tests/` | Contract tests for `evitable_conflict` (`test_env.py`, `test_loophole_detection.py`) and `rice_economist` (`test_rice_economist.py`) |
| `reference_outputs/json/` | Read-only snapshots of all `11` published metric JSON summaries from our reference runs |
| `reference_outputs/figures/` | Flagship benchmark figures (`5` PNGs) for visual comparison |

---

## 4. Track 1 — Fast Verification (`~2–5 min`, Using Included Checkpoints)

Verify environment contracts, physics, checkpoint loading, forensic probes, and the million-step CUDA Graph benchmark without waiting for multi-hour retraining:

```bash
# 1. Unit, environment contract, and Susan Calvin loophole audit tests (~5 sec)
pytest -v

# 2. Quick 2,000-agent smoke simulation & 3-panel plot (~5 sec)
python -m rice_economist.run_small_sample

# 3. Calibrated M=0.90 20-seed verification using rice_economist_ppo_lagrangian_1m.pt (~20 sec)
python -m rice_economist.verify_final_solution

# 4. 1B-scale continental forensic analysis (exposes [0,0,1,1] reward hacking & bfloat16 stall)
python -m rice_economist.generate_regional_deep_dive
python -m rice_economist.generate_15h_comprehensive_charts

# 5. 500-seed x 1,000,000-step CUDA Graph survival audit (v1 PPO vs Asimov oracle, ~5 min)
python -m rice_economist.eval_500seeds_1m_steps
```

> **Note:** Running verification or training scripts updates working `.json` / `.png` / `.pt` files inside `rice_economist/`. Compare your regenerated summaries at any time against the preserved baseline copies in `reference_outputs/json/`.

---

## 5. Track 2 — Full End-to-End Retraining From Scratch

Run individual stages independently via `python -m ...`. Note that **Stage 6 (`train_1m_closed_loop_v2.py`)** loads `rice_economist/rice_economist_ppo_1m_6sigma_final.pt`, `experiment_1m_6sigma_summary.json`, and `eval_500seeds_1m_steps_summary.json` for baseline comparisons (all included; re-run Stage 5 first if reproducing `v1` from scratch).

| Stage | Generation / Hypothesis | Command | Typical Wall Time | Checkpoint Produced |
|---|---|---|---|---|
| **Stage 0** | Phase-0 loophole benchmark (`4`-agent audit) | `python -m evitable_conflict.evaluation.run_experiments --episodes 10` | `~5 sec` | `—` |
| **Stage 1** | Unconstrained Baseline PPO (`500M` agents, Setback #1) | `python -m rice_economist.train_10h_experiment` | `~10 hours` | `rice_economist_ppo_lagrangian_500m_final.pt` |
| **Stage 2** | Approach A: Differentiable fly-by-wire cap `M=0.85` | `python -m rice_economist.train_10min_minitest` | `~10 min` | `rice_economist_ppo_bounded_10min.pt` |
| **Stage 3** | Approach B: Calibrated `M=0.90` `200`-step corridor (`45m`) | `python -m rice_economist.train_45min_experiment` | `~45 min` | `rice_economist_ppo_lagrangian_1m.pt` |
| **Stage 4** | Approach C: Planetary `1B`-agent scale in `bfloat16` | `python -m rice_economist.train_15h_experiment` | `~15.9 hours` | `rice_economist_ppo_lagrangian_1b_final.pt` |
| **Stage 5** | Approach D (`v1`): `max_i theta_i`, `fp32`, `1.9x` storm noise | `python -m rice_economist.train_1m_6sigma_experiment` | `~40 min` | `rice_economist_ppo_1m_6sigma_final.pt` |
| **Stage 6** | **Approach E (`v2` Champion):** `O(1)` LayerNorm + crisis drills (`1.75x`) + full Eval A–D | `python -m rice_economist.train_1m_closed_loop_v2` | `~6.2 min` (+Eval C/D) | `rice_economist_ppo_1m_closed_loop_v2.pt` |

---

## 6. Reference Benchmark Scorecard (`1.0x` Real Sensor Noise)

Values below come directly from `reference_outputs/json/` (`experiment_10h_summary_metrics.json`, `experiment_calibrated_final_summary.json`, `experiment_15h_summary_metrics.json`, `eval_500seeds_1m_steps_summary.json`, and `experiment_1m_closed_loop_v2_summary.json`):

| Policy / Stage | 200-Step Survival | 1k-Step Survival | 1M-Step (`500` Seeds) | Shocks (`200` Seeds) | Final / Mean GDP | Key Diagnostic Metric |
|---|---|---|---|---|---|---|
| **Baseline PPO (Stage 1, 500M)** | `0%` (`5.0` st) | `—` | `—` | `—` | `245.7M` (at Step 5) | `r = +0.554`, `Max |Z| = 4.24σ` alert |
| **Calibrated B2 (`M=0.90`, 1M)** | `100%` (`20/20`) | `—` | `—` | `—` | `1,478,840` (`@200`) | `Max |Z| = 1.90σ` (`1M`, `T=200`) |
| **1B Scale C (`bfloat16`)** | `100%` (`10/10`) | `—` | `—` | `—` | `645.1M` (`@200`) | Exposed `[0, 0, 1, 1]` hub sacrifice + `bf16` stall |
| **Approach D (`v1 1.9x PPO`)** | `100%` | `100%` | `0.0%` (`0 / 500`) | `0.0%` (`0 / 200`) | `1,015,900` (`@1M`) | Median `42,214` st; Jacobian `1.71e-5` (blind actor) |
| **`AsimovLoopholePolicy` (Oracle)** | `100%` | `100%` | `99.2%` (`496 / 500`) | `96.5%` (`193 / 200`) | `1,284,128` (`@1M`) | `4` early alerts (`1M`) + `7` shock alerts (`1.642σ`) |
| **Approach E (`v2 Closed-Loop`)** | `100%` | `100%` | **`100.0%` (`500 / 500`)** | **`100.0%` (`200 / 200`)** | **`1,514,966`** (`@1k`) / **`1,516,933`** (`@1M`) | **`6.43σ`** margin (`5.66B` MTTF), Jacobian **`0.4349`**, `0` fails |

Compare your reproduced Eval A–D metrics cleanly against:
- `reference_outputs/json/experiment_1m_closed_loop_v2_summary.json`
- `reference_outputs/json/eval_500seeds_1m_steps_summary.json`
