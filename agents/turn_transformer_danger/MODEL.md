# Model card: turn_transformer_danger

> **Status (2026-12-02):** trained (`runs/rl_danger`, 24 rounds); `weights/` holds round 20, the
> best rating. Against the bots it ties `turn_transformer_late`; head to head it scores 68% against it.
> The plane itself did not help (see Results and JOURNAL.md, 2026-12-02).

- **Name:** `agents/turn_transformer_late` plus one input plane, "danger from the fog", then fine-tuned with half its games started shortly before late-game losses
- **Why:** in the 1,200 rating games of `turn_transformer_late` (seeds 6 and 7), its king was captured 78 times. In all 78 the capturing piece was out of view on the agent's last turn, and 65 (83%) were rooks, queens or bishops, 35 of them from 4 or more squares away. Following a long line from the king across the board into the fog is hard for a 3 x 3 CNN to learn; this plane gives it that line directly
- **Core model:** identical to `agents/turn_transformer_late` (same `model.py`, `agent.py` and `history.py`) except `in_planes` 30 instead of 29 in `config.json`: `PolicyNet(in_planes=30, channels=64, blocks=4, d_model=128, layers=2, heads=4, context=64)`
- **Parameters:** 806,378 as counted by `python -m fow.params agents/turn_transformer_danger` (576 more than `turn_transformer_late`: the first convolution's weights for the new plane); under the 1M size floor
- **Input planes (`features.py`):** planes 0-28 as `turn_transformer_late`. Plane 29, danger from the fog: 1 on every square you can see from which a straight line (a rook's or queen's) or a diagonal (a bishop's or queen's) runs over empty squares you can see into a square you cannot see, while the enemy may still have a piece of that kind you cannot see (from the course memory's count of captured pieces). Squares you cannot see stay 0. It is computed every move from the agent's own observation and memory only, never from the hidden board, in about 0.1 ms
- **Rules (`docs/POLICIES.md`, "At play time"):** the plane is part of encoding the observation, from the game rules (how pieces move) and the agent's memory and belief about hidden pieces, which the rules allow. It is an input only: nothing in `agent.py` prefers or forbids a move because of it; the network alone scores the moves
- **Starting weights:** `baselines/fow_games/widen_inputs.py --src runs/rl_late/best --dst <dir>` copies `turn_transformer_late`'s weights and adds zero weights for plane 29
- **Training:** `baselines/fow_games/rl_loop.py` as for `turn_transformer_late`, from those starting weights and the value network of `runs/rl_late`, until 4 ratings in a row bring no new best (at most 24 rounds): 6,000 games per round, half of them replaying a game of `runs/rl_tf` or `runs/rl_late` that the agent lost after ply 50 (9,798 such games), from 10 to 30 plies before the loss; bot games 50% guess-sf-16x1000; seed 10
- **Validity (untrained weights):** `python -m fow.validate agents/turn_transformer_danger --device cpu --games 10` prints VALID: mean 4.41e7, max 4.95e7 FLOPs per move, 10.7 ms per move on one CPU thread
- **Reproduce:**

  ```
  python baselines/fow_games/widen_inputs.py --src runs/rl_late/best --dst runs/danger_init   # after copying this folder's code and config.json there
  python baselines/fow_games/rl_loop.py --init runs/danger_init --out runs/rl_danger --rounds 24 --patience 4       --workers 8 --seed 10 --midgame-share 0.5 --midgame-lost --midgame-plies 40,120       --midgame-games "runs/rl_tf/games/games_*.jsonl.gz,runs/rl_late/games/games_*.jsonl.gz" --bot-weights 1,1,2       --value-init runs/rl_late/value.safetensors --holdout agents/move_history_branch
  ```

  then copy `runs/rl_danger/best`. The loop ran 24 rounds in about 8.4 hours on an RTX 3060 Ti PC (2-7 game workers as free memory allowed). The bots are not deterministic, so a rerun will not give the same weights
- **Results (round 20):**

  | Test | `turn_transformer_danger` | `turn_transformer_late` |
  |---|---|---|
  | Rating, seed 9 (600 games, during the loop) | 1664 [1599, 1746] | |
  | Bots, seeds 6 and 7 (1,200 games) | 1589 [1552, 1632] | 1580 [1544, 1625] |
  | Head to head (2,000 games) | 1360 / 2000 (68%, about +130 Elo) | |
  | Against `move_history_branch` (2,000 games each) | 78.6% | 73.7% |
  | King captured in the 1,200 bot games | 75 | 78 |

  The plane marked the square where the king was taken in 61 of 75 losses, but it marks the king's square on 60% of opening turns and 36% later, and 83% of the visible squares in losing positions, so it carries little information. Where and by which piece the king is taken barely changed (rook, bishop or queen 84%, against 83%). The gain over `turn_transformer_late` most likely comes from the longer late-game training, not the plane
