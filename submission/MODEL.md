# Model card: submission (turn_transformer_shelter)

- **Tournament device:** cpu
- **Entry:** `entry-4`, the final entry: a copy of `agents/turn_transformer_shelter` (same code, config and weights). One CPU thread (`torch.set_num_threads(1)` in `agent.py`)
- **Name:** `agents/turn_transformer_late` plus 12 input planes of facts from its own memory, then two learning loops of its own Fog-of-War games with an attack head and a "keep the king covered" signal (both used only in training): `runs/rl_shelter` (half the games started before late-game losses) and `runs/rl_midlate` (70% started before middle- and late-game losses). PPO with a value network, no teacher moves, no search. The final entry (`entry-4`)
- **Core model:** identical to `agents/turn_transformer_late` (same `model.py` and `agent.py`) except `in_planes` 41 in `config.json`: `PolicyNet(in_planes=41, channels=64, blocks=4, d_model=128, layers=2, heads=4, context=64)`, a residual CNN per turn plus a 2-layer causal transformer over the agent's last 64 turns. See `agents/turn_transformer` for the architecture
- **Parameters:** 812,714 as counted by `python -m fow.params submission` (6,912 more than `turn_transformer_late`: the first convolution's weights for the new planes); under the 1M size floor
- **Weight files and SHA-256:** `weights/model.safetensors`, `b94003f555392427b3c47942912c67e943fe98de0a75cac8b342ec5385ea77ee` (round 14 of `runs/rl_midlate`)
- **Why:** almost all of `turn_transformer_late`'s losses (78 in 1,200 rating games) were its king taken by a piece it could not see, 83% by a rook, queen or bishop, often from far away, and the late game was by far the riskiest stage. Probes on its network (`baselines/fow_games/attack_probe.py`, JOURNAL.md 2026-12-03) showed it already locates hidden attackers in the opening and middle game but much less in the late game; that a "danger" input plane added nothing (`agents/turn_transformer_danger`); that facts it can know (how many enemy pieces are unaccounted for, how long squares and remembered pieces have gone unseen) and training it to locate attackers both helped; and that late in the game a king with no open line into the fog was never taken
- **Input planes (`features.py`, `history.py`):** planes 0-28 as `turn_transformer_late`. Planes 29-31: squares out of view for at least 2, 5, 10 of its turns. Planes 32-33: remembered enemy pieces last seen at least 3, 8 turns ago. Planes 34-40 (each all ones or all zeros): enemy queen, rooks (>= 1, >= 2), bishops (>= 1, >= 2), knights and pawns unaccounted for, that is, still on the board by the course memory's count of captures but neither in view nor remembered. All from the agent's own observations and memory, never from the hidden board
- **State within a game and play:** as `agents/turn_transformer`: the turn vectors and memory of this game only (cleared in `reset`), the first 4 own moves sampled at temperature 1 with the game seed, then the top-scoring legal move
- **Rules (`docs/POLICIES.md`, "At play time"):** the planes encode the observation and the agent's memory; nothing in `agent.py` prefers or forbids a move; the network alone scores the moves. The attack head and the shelter signal exist only in training (`baselines/fow_games/shelter.py`) and are not part of the agent
- **Training-only extras (`baselines/fow_games/shelter.py`):**
  - Attack head (`--aux-weight 0.2`): a small head on the policy's CNN features and transformer output predicts, from the real board, which hidden squares attack the king, what is hidden on each square, and whether the king is attacked by a hidden piece. Its loss also trains the shared CNN and transformer. It is dropped after training
  - Shelter signal (`--shelter-lines 0.1 --shelter-attack 0.5`, from ply 20): a potential phi = -(0.1 x open lines from the king into the fog (at most 4) + 0.5 x real attackers of the king (at most 2)); the reward phi(t+1) - phi(t) after each turn is added to the advantage. Over a game it adds up to a constant, so the game is won the same way; it only makes a move's effect on the king's cover felt at once
- **Starting weights:** `baselines/fow_games/widen_inputs.py --src runs/rl_late/best --dst runs/shelter_init` (this folder's code): `turn_transformer_late`'s weights with zero weight on planes 29-40, so it first plays exactly like it (the same move scores on 389 of 389 test turns)
- **Training data:** only games the model played itself, 6,000 new games per round against the bots (75%: 50% bot:guess-sf-16x1000, 25% each bot:greedy and bot:guess-sf-4x500) and its last 3 saved rounds (25). Replayed moves give the model its memory of the game but are not learned from. No Stockfish labels. Game seeds never overlap the evaluation seeds (6, 7, 9, 21)
  - Stage 1, `runs/rl_shelter` (seed 11): half the games replay a recorded game lost by an earlier model after ply 50 (15,503 games from `runs/rl_tf`, `runs/rl_late` and `runs/rl_danger`), up to 10-30 plies before the loss, playing on as the losing side against the bot that won. Rounds 1-4 (the round kept): 24,000 games, 600,000 turns, 307,000 learned from
  - Stage 2, `runs/rl_midlate` (seed 12), from stage 1's round 4: 70% of the games replay a game lost after ply 30 (31,984 games, the stage-1 games added), starting at ply 20 or later. Rounds 1-14 (the round kept): 84,000 games, 2.2 million turns, 1.1 million learned from
- **Value network (training only):** stage 1 starts from `runs/rl_late`'s, stage 2 from stage 1's; one pass per round on the buffer. Its error on new games: 0.85 in stage 1's round 1, 0.75-0.77 by stage 2's last rounds
- **Training:** per round, 2 passes of PPO over the buffer (the last 2 rounds), GAE (lambda 0.8, gamma 1), ratio clip 0.2, a penalty of 0.1 x KL(starting model || current) (stage 1: `turn_transformer_late`; stage 2: stage 1's round 4), learning rate 5e-5, each game's turns weighted min(1, 40 / its turns), learner moves sampled at temperature 0.5. KL to the starting model: 0.052 after stage 1's round 4, 0.076 after stage 2's round 14; 6-11% of ratios clipped per round in stage 1, 3-6% in stage 2
- **Choosing the round:**
  - Stage 1 rated every even round on seed 9 (600 games): 1607, **1613**, 1597, 1586, 1572, 1591 (rounds 2-12), so it stopped after 4 ratings without a new best and kept round 4
  - Stage 2 ran a fixed 19 rounds (no early stop): 1624, 1602, 1631, 1597, 1581, 1613, 1637, 1643, **1657** (rounds 2-18). The 3 best-rated rounds were rated again on seeds 6 and 7 (1,200 games each, `baselines/fow_games/pick_round.py`): round 18: 1616, round 16: 1608, **round 14: 1634**, so round 14 was kept. Seed 21 was used only after that choice, as a check
- **Training compute:** stage 1, 236 minutes for 12 rounds (74 minutes to round 4); stage 2, 374 minutes for 19 rounds; plus about 15 minutes to pick the round. Game play on 2-5 CPU workers (as free memory allowed) plus under a minute of GPU training per round, on one RTX 3060 Ti PC, not Sol
- **Validity:** `python -m fow.validate submission --device cpu --games 10` prints VALID: mean 4.52e7, max 5.19e7 FLOPs per move, 11.6 ms per move on average on one CPU thread of this PC, loaded in 1.7 s
- **Local rating:** 200 games each against bot:greedy, bot:guess-sf-4x500 and bot:guess-sf-16x1000:

  | Run | This model | Stage 1 (`runs/rl_shelter/best`) | `turn_transformer_late` |
  |---|---|---|---|
  | seed 6 | 1624 [1552, 1684] | 1597 [1538, 1656] | 1589 [1549, 1650] |
  | seed 7 | 1643 [1577, 1705] | 1675 [1606, 1750] | 1572 [1514, 1628] |
  | seed 21 (never used to choose) | **1657 [1587, 1742]** | 1602 [1544, 1667] | |
  | all games | **1641 [1609, 1683]** (1,800) | 1622 [1590, 1659] (1,800) | 1580 [1544, 1625] (1,200) |

  On seeds 6 and 7 it scored 382 / 400 against greedy, 386 against guess-sf-4x500 and 373 against guess-sf-16x1000
- **Head to head** (1,000 games per seed, seeds 6 and 7; colours alternate):

  | Against | Score | About |
  |---|---|---|
  | `turn_transformer_late` (entries 1-3) | 673 + 687 = **1360 / 2000 (68.0%)** | +131 Elo |
  | Stage 1 (`runs/rl_shelter/best`) | 573 + 590 = **1163 / 2000 (58.2%)** | +57 Elo |
  | `turn_transformer_danger` | 476 + 472 = 948 / 2000 (47.4%) | -18 Elo |
  | `move_history_branch` (never played in training) | 837 + 842.5 = **1679.5 / 2000 (84.0%)** | +288 Elo |

  Against `move_history_branch`, stage 1 scored 81.2% and `turn_transformer_late` 73.7%, so the gains are not only against the bots it trained with
- **Where it still loses** (1,200 bot games, seeds 6 and 7):

  | | `turn_transformer_late` | Stage 1 | This model |
  |---|---:|---:|---:|
  | King captured | 78 | 59 | 59 |
  | Losses per 100 plies, plies 1-20 | 0.05 | 0.06 | 0.07 |
  | plies 21-50 | 0.34 | 0.23 | 0.26 |
  | plies 51 and later | 1.35 | 1.43 | 1.40 |
  | King already attacked by a piece it could not see | 52 | 37 | 34 |
  | King stepped onto a square attacked by a piece it could not see | 18 | 12 | 16 |
  | Taken by a rook, queen or bishop | 83% | 86% | 85% |
  | Open lines from the king into the fog after its move, plies 21-50 | 0.66 | 0.55 | 0.48 |
  | the same after ply 50 | 3.23 | 2.78 | 2.10 |

  It keeps its king much better covered, and loses a quarter fewer games than `turn_transformer_late`, mostly in the middle game. The late game is still the riskiest stage: per ply it loses there as often as before, and in 10 of its 22 late losses it had already played the most covered move available
- **How to reproduce:** stages 8-10 of `reproduce.sh` (see `REPRODUCE.md`):

  ```
  python baselines/fow_games/widen_inputs.py --src runs/rl_late/best --dst runs/shelter_init   # after copying this folder's code there
  python baselines/fow_games/rl_loop.py --init runs/shelter_init --out runs/rl_shelter --rounds 24 --patience 4 --seed 11 \
      --midgame-share 0.5 --midgame-lost --midgame-plies 40,120 \
      --midgame-games "runs/rl_tf/games/games_*.jsonl.gz,runs/rl_late/games/games_*.jsonl.gz,runs/rl_danger/games/games_*.jsonl.gz" \
      --bot-weights 1,1,2 --value-init runs/rl_late/value.safetensors --holdout agents/move_history_branch \
      --aux-weight 0.2 --shelter-lines 0.1 --shelter-attack 0.5 --shelter-from 20
  python baselines/fow_games/rl_loop.py --init runs/rl_shelter/best --out runs/rl_midlate --rounds 19 --patience 0 --seed 12 \
      --midgame-share 0.7 --midgame-lost --midgame-plies 20,120 \
      --midgame-games "runs/rl_tf/games/games_*.jsonl.gz,runs/rl_late/games/games_*.jsonl.gz,runs/rl_danger/games/games_*.jsonl.gz,runs/rl_shelter/games/games_*.jsonl.gz" \
      --bot-weights 1,1,2 --value-init runs/rl_shelter/value.safetensors --head-init runs/rl_shelter/attack_head.safetensors \
      --holdout agents/move_history_branch --aux-weight 0.2 --shelter-lines 0.1 --shelter-attack 0.5 --shelter-from 20
  python baselines/fow_games/pick_round.py --run runs/rl_midlate --top 3 --seeds 6,7 --games 200
  ```

  then copy `runs/rl_midlate/final`. The original stage 2 ran with `--hours 7` (a time budget) instead of `--rounds 19`; it stopped after round 19. `reproduce.sh` leaves out `runs/rl_danger/games` (the games of `agents/turn_transformer_danger`, an experiment not in the pipeline), so its mid-game starts come from slightly fewer lost games. The bots are not deterministic, so a rerun will not give the same weights
