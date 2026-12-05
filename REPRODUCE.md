# How to reproduce my entry

## Summary

- **Entry:** release `entry-4` (final): `submission/` = `agents/turn_transformer_shelter`, weights
  SHA-256 `b94003f555392427b3c47942912c67e943fe98de0a75cac8b342ec5385ea77ee`. Tournament device: cpu.
  (Entries 1-3 were `agents/turn_transformer_late`, SHA-256 `78ee2942…`, stages 1-7 below.)
- **Approach in two sentences:** a residual CNN reads each turn and a small causal transformer reads
  a summary of every earlier turn of the game (812,714 parameters, no search); it first imitates
  full-board Stockfish on games played by its predecessor, then learns from the results of its own
  Fog-of-War games (PPO with a value network) against the reference bots and its earlier versions,
  more and more of them started shortly before positions where an earlier version lost, last with
  12 extra input planes of facts from its memory and two training-only signals for keeping its king safe.
- **One command:** `bash reproduce.sh` (about 19 hours on a 16-thread PC with one GPU, about 6 hours
  on Sol with 32 cores and one GPU). Each stage
  is skipped if its output exists, so the script can simply be rerun after a job time limit.
- **Test run first:** `QUICK=1 bash reproduce.sh` runs every stage with tiny sizes (300 games,
  1 epoch, 2 learning rounds) into `quick/`, without touching `data/`, `agents/`, `runs/` or
  `submission/`. It checks that the pipeline runs on a machine, not the result; delete `quick/` after.
- **On Sol:** see "Running it on Sol" below.

## Running it on Sol

Tested on Sol on 2026-12-03: the `QUICK=1` test run went through every stage in 8 minutes and
ended with `VALID`. From the root of a fresh clone, on a login node, with the environment and
Stockfish of section 1:

```bash
ENVDIR=$HOME/.conda/envs/fow                      # the conda environment of section 1
export STOCKFISH=<the path get_stockfish.sh printed>
mkdir -p runs
# test run, output in quick/ (delete it afterwards)
QUICK=1 GUARD_OFF=1 sbatch -q class -G 1 -c 32 --mem=96G -t 01:00:00 -o runs/quick-%j.out \
    --wrap "export PATH=$ENVDIR/bin:\$PATH PYTHONPATH=$PWD; bash reproduce.sh"
# the full pipeline -> submission/
GUARD_OFF=1 WORKERS=28 sbatch -q class -G 1 -c 32 --mem=96G -t 16:00:00 -o runs/full-%j.out \
    --wrap "export PATH=$ENVDIR/bin:\$PATH PYTHONPATH=$PWD; bash reproduce.sh"
```

- **`PATH` and `PYTHONPATH`, not `source activate`:** with Sol's `mamba/latest` (2.9),
  `source activate` can leave the module's own Python first on `PATH` (`No module named 'torch'`).
  The referee starts each agent from the folder of the `fow` package it imported, so `PYTHONPATH`
  makes that this clone (otherwise, with `fow` installed from another clone:
  `FileNotFoundError: …/quick/agents/move_history/agent.py`).
- **`GUARD_OFF=1`:** `baselines/guard.py` protects a shared PC; in a job, Slurm limits the memory.
  **`WORKERS=28`:** game workers for the 32 cores (default 12).
- **Time limit:** 16 hours is the longest a 1-GPU job can run under the class account's 960
  GPU-minutes (the class account places jobs in partition `public`). If the job ends before
  `== done`, submit the same line again: finished stages are skipped and the learning loops resume
  from their last finished round.

## 1. Environment

- Python 3.11 or newer, then `pip install -e ".[baseline]"` and `pip install psutil`
  (psutil lets the learning loop pause when memory is low; without it the loop still runs).
  On Sol: `module load mamba/latest`, `mamba create -y -n fow python=3.12 pip`, then install with
  that environment's own Python: `~/.conda/envs/fow/bin/python -m pip install -e ".[baseline]" psutil`
  (a bare `pip` can belong to another Python there).
- Versions used for this entry: Python 3.12.10, torch 2.6.0 (CUDA 12.4), numpy 2.2.6,
  safetensors 0.8.0, python-chess 1.11.2, psutil 6.1.1. Windows 10, but the scripts are plain
  Python and bash.
- Stockfish 19: `bash scripts/get_stockfish.sh`, then the `export STOCKFISH=…` line it prints. The
  script downloads the official Stockfish 19 Linux build (pinned to the `sf_19` release, the
  version that labelled this entry's data). Check it starts with `echo uci | $STOCKFISH`.
- Optional: `DEVICE=cpu` or `DEVICE=cuda` (default: cuda if available).

## 2. Pipeline

Every command is in `reproduce.sh`, in this order. Times are from the original runs on one
personal PC (16 CPU threads, RTX 3060 Ti); Sol with 32 cores should be faster for the game stages.

| Stage | What | Output | Seed | Time and hardware |
|---|---|---|---|---|
| 1a | 75,000 games between reference bots, every position labelled by full-board Stockfish (5,000 nodes), encoded with `move_history`'s 29 input planes (`baselines/imitation/generate_data.py --record`) | `data/rec75k_s3`, `data/rec75k_s3_hist` | 3 | 50 min, 12 CPU workers |
| 1b | Train `agents/move_history` (`baselines/imitation/train.py`, 16 epochs, best held-out epoch kept) | `agents/move_history/weights` | 0 | 11 min, GPU |
| 2 | 54,000 branching games (0-10 random opening moves, later plies kept more often), mostly played by `move_history` against the bots and itself, labelled by Stockfish | `data/branch54k_s4`, `data/branch54k_s4_hist` | 4 | 78 min, 10 CPU workers |
| 3 | Train `agents/move_history_branch` on them (`--split view`) | `agents/move_history_branch/weights` | 0 | 12 min, GPU |
| 4 | Re-encode the same games as turn sequences and train `agents/turn_transformer` (`baselines/sequence/`) | `data/branch54k_s4_seq`, `agents/turn_transformer/weights` | 0 | 1 + 19 min, GPU |
| 5 | 60,000 games of `move_history_branch` against the three bots, to warm up the loop's value network (`baselines/fow_games/play_games.py`) | `data/fow_games` | 100 | 52 min, 12 CPU workers |
| 6 | Learning loop from `turn_transformer` (`baselines/fow_games/rl_loop.py`): 6,000 new games per round against the bots and its last 3 versions, PPO with a value network, a rating against the bots every 2 rounds (seed 9), stop after 3 ratings without a new best | `runs/rl_tf/best` (= `agents/turn_transformer_rl`) | 7 | about 2.6 hours (14 rounds), CPU workers plus GPU |
| 7 | Learning loop from `runs/rl_tf/best` (`--midgame-lost`): half of each round's 6,000 games replay a game from stage 6 that the model lost, up to 10-30 plies before the loss, and it plays on as the losing side against the bot that won; bot games are 50% guess-sf-16x1000; same rating and stopping rule | `runs/rl_late/best` (= `agents/turn_transformer_late`) | 8 | about 1.6 hours (10 rounds), CPU workers plus GPU |
| 8 | Copy `agents/turn_transformer_shelter`'s code (41 input planes) to `runs/shelter_init` and widen `runs/rl_late/best`'s weights to it with zero weight on the 12 new planes (`baselines/fow_games/widen_inputs.py`); learning loop from there (`rl_loop.py`): half the games replay a game of stages 6-7 lost after ply 50, from 10-30 plies before the loss, plus an attack head (`--aux-weight 0.2`) and a shelter signal (`--shelter-lines 0.1 --shelter-attack 0.5`), both training only (`baselines/fow_games/shelter.py`); stop after 4 ratings without a new best | `runs/rl_shelter/best` | 11 | about 4 hours (12 rounds, best round 4), 2-5 CPU workers plus GPU |
| 9 | Learning loop from `runs/rl_shelter/best`: 70% of the games replay a game of stages 6-8 lost after ply 30, from ply 20 or later; same extras, starting from stage 8's value network and attack head; a fixed 19 rounds. Then the 3 best-rated rounds are rated again on seeds 6 and 7 (1,200 games each) and the best is kept (`baselines/fow_games/pick_round.py`) | `runs/rl_midlate/final` (= `agents/turn_transformer_shelter`) | 12 | about 6.3 hours (19 rounds) + 15 min, 2-4 CPU workers plus GPU |
| 10 | Copy `runs/rl_midlate/final/weights/model.safetensors` into `submission/weights/`, then `fow.params`, `fow.validate` and the checksum | `submission/` | | 1 min |

- **Sources:** all data is generated by the code above with Stockfish and the reference bots;
  nothing is downloaded except Stockfish.
- **Assembling `submission/`:** its code (`agent.py`, `features.py`, `history.py`, `model.py`,
  `config.json`) is committed and identical to `agents/turn_transformer_shelter`; only the weights
  come from the pipeline.
- **One difference from the original runs:** stages 8 and 9 also drew their mid-game starts from
  the games of `runs/rl_danger` (an experiment, `agents/turn_transformer_danger`, that is not part of
  the pipeline), so `reproduce.sh` starts them from fewer lost games (stage 8: 9,798 instead of 15,503;
  stage 9: about 22,600 instead of 31,984, counted on the original runs' games). Stage 9 originally ran with a 7-hour budget (`--hours 7`), which ended after
  round 19; the script runs 19 rounds instead, so its length does not depend on the machine.
- The script retrains the committed agents in stages 1b, 3 and 4 in place.

## 3. Expected results

- `python -m fow.validate submission --device cpu` prints VALID with 812,714 parameters and about
  5×10⁷ FLOPs per move.
- `turn_transformer` (stage 4): about 40% held-out match with the teacher; about 1450 against the
  three bots.
- Learning loop (stage 6): ratings on seed 9 rising for several rounds and then levelling off; the
  original run peaked at round 8 (1550 on seed 9) and stopped after round 14. Its best round rates
  about 1520 on seeds 6 and 7 and scores about 62% head to head against `agents/turn_transformer`.
- Loss-focused loop (stage 7): the original run peaked at round 4 (1597 on seed 9) and stopped
  after round 10. Its best round (`agents/turn_transformer_late`, entries 1-3) rates about 1580.
- Shelter loop (stage 8): ratings on seed 9 of about 1600 from round 2 on; the original run peaked at
  round 4 (1613) and stopped after round 12. Its best round rates about 1620-1630 on seeds 6 and 7.
- Mid/late-game loop (stage 9): ratings on seed 9 between 1580 and 1660, highest in the later
  rounds; the 3 best rounds rate about 1610-1635 on seeds 6 and 7.
- The entry: about 1640 against the three bots (1641 [1609, 1683] over 1,800 games on seeds 6, 7 and
  21; `python -m fow.arena submission bot:greedy bot:guess-sf-4x500 bot:guess-sf-16x1000 --games 200 --seed 21`),
  about 68% head to head against `agents/turn_transformer_late`, 84% against
  `agents/move_history_branch`, and 59 losses in 1,200 games on seeds 6 and 7 (`turn_transformer_late`: 78).

## 4. Compute used in total

About 16 hours of game play and labelling on 2-12 CPU workers, and about 3 GPU-hours
(RTX 3060 Ti) for training and the rating games. All on a personal PC, not Sol.

## 5. Known sources of variation

- **Bots:** the Stockfish-based bots do not play the same moves on every run, so the games, and
  therefore the weights at every stage, differ from run to run.
- **Data:** different worker counts split the games differently.
- **Choosing the round:** the loop keeps the round with the best of several noisy ratings (±45
  Elo), so the round it picks can differ.
- **Picking the final round:** stage 9 rates its 3 best rounds again on seeds 6 and 7 instead of
  trusting one 600-game rating: in the original run the best-rated round (18, 1657 on seed 9) rated
  1616 on the fresh seeds, and round 14 (1637 on seed 9) rated 1634.
- **Verified on Sol (2026-12-04):** the full pipeline from a fresh clone, with the command in
  "Running it on Sol", took 347 minutes and ended with `VALID`; it picked round 14 (1668 on seeds
  6 and 7). Its submission (SHA-256 `202667da…`) scored 57% against this entry over 200 games
  (+49 Elo [7, 93]; `python -m fow.arena submission agents/turn_transformer_shelter --games 200
  --device cpu --seed 21`) and rated 1637 [1576, 1707] against the three bots on seed 21 (this
  entry: 1641). The `QUICK=1` test run also passed on Sol (8 minutes) and on the original PC
  (29 minutes).
