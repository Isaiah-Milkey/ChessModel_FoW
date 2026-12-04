"""Labels for "where is my king attacked from?": replay recorded games on the real board and, for every
turn of the agent, save its input planes (as the agent encodes them) together with what was hidden.

    python baselines/fow_games/attack_labels.py --games "runs/rl_danger/games/games_r2*.jsonl.gz" \
        --max-games 20000 --out data/attack/train.npz
    python baselines/fow_games/attack_labels.py --arena "runs/eval_3bots_seed[67]_rl_danger_best.jsonl" \
        --out data/attack/test_danger.npz

Inputs are encoded with --agent-dir's features.py (default agents/turn_transformer_danger, 30 planes;
planes 0-28 are the same as agents/turn_transformer_late, so a 29-plane model uses x[:, :29]).
All squares are oriented as the agent sees them (flipped for Black), like the input planes.

Per agent turn:
  bits, ply      packed input planes (baselines/sequence/encode_seq.py)
  att            [8] packed 64 squares: hidden enemy pieces (not in view this turn) attacking our king
  hid            [64] uint8: what stands on each square out of view (0 nothing, 1-6 = P N B R Q K)
  unseen         [8] packed 64 squares the agent cannot see this turn
  cand           [8] packed 64 squares out of view from which some piece could reach our king: along
                 the 8 lines from the king up to the first piece the agent knows of (own, in view or
                 remembered), and the knight squares. The geometry a hand-made danger map can use.
  king           oriented square of our king
  escaped        1 if, on the real board, our king is not attacked after the move we played
  learn          0 for the forced opening moves of a mid-game start (the agent did not choose them)
  g_off, g_id    rows of each game; game ids
Extra facts the agent may know (from its own observations and memory), for testing new inputs:
  counts         [10] uint8: enemy P N B R Q still on the board (the memory's count of captures), then
                 how many of each are unaccounted for (neither in view nor remembered); an
                 unaccounted pawn may also have promoted
  fog_age        [64] uint8: our turns since each square was last in view (255: never)
  mem_age        [64] uint8: for each remembered enemy piece, our turns since it was last seen (0 elsewhere)
These labels use the hidden board, so they are for training and analysis only, never for play.
"""
import argparse
import glob
import gzip
import json
import multiprocessing as mp
import os
import sys

import chess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, "baselines", "imitation"), os.path.join(ROOT, "baselines", "sequence")):
    sys.path.insert(0, p)
from generate_data import load_encoding  # noqa: E402
from encode_seq import pack  # noqa: E402
from fow.game import Game  # noqa: E402

KNIGHT = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
LINES = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def candidates(ksq, seen, known):
    """Squares out of view from which some enemy piece could attack the king (unoriented, a1 = 0)."""
    out = np.zeros(64, bool)
    f0, r0 = ksq % 8, ksq // 8
    for df, dr in LINES:
        f, r = f0 + df, r0 + dr
        while 0 <= f < 8 and 0 <= r < 8:
            s = r * 8 + f
            if not seen[s]:
                out[s] = True
            if known[s]:
                break
            f, r = f + df, r + dr
    for df, dr in KNIGHT:
        f, r = f0 + df, r0 + dr
        if 0 <= f < 8 and 0 <= r < 8 and not seen[r * 8 + f]:
            out[r * 8 + f] = True
    return out


def records(path):
    """(moves, agent colour, start ply, id) of each game in a play_games.py or fow.arena file."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if "agent_color" in r:
                yield r["moves"], r["agent_color"], r.get("start_ply", 0), r["id"]
            else:                                       # fow.arena: our agent is the side that is not a bot
                bot_w, bot_b = r["white"].startswith("bot:"), r["black"].startswith("bot:")
                if bot_w == bot_b:
                    continue
                yield r["moves"], "black" if bot_w else "white", 0, i


def label_file(job):
    path, agent_dir, max_games = job
    make_memory, enc, _, _ = load_encoding(agent_dir)
    cols = {k: [] for k in ("bits", "ply", "att", "hid", "unseen", "cand", "king", "escaped", "learn",
                            "counts", "fog_age", "mem_age")}
    g_off, g_id = [0], []
    for n, (moves, me, start, gid) in enumerate(records(path)):
        if n >= max_games:
            break
        c = chess.WHITE if me == "white" else chess.BLACK
        flip = 0 if me == "white" else 56
        game, mem = Game(), make_memory()
        last_vis, ages, turn = np.full(64, -10 ** 6), {}, 0
        for mv in moves:
            if game.over:
                break
            obs = game.observation()
            if obs["color"] == me:
                mem.update(obs)
                b = game.board
                ksq = b.king(c)
                seen = np.zeros(64, bool)
                for s in obs["visible"]:
                    seen[chess.parse_square(s)] = True
                last_vis[seen] = turn
                fog_age = np.minimum(turn - last_vis, 255).astype(np.uint8)
                ages = {s: 0 if s in obs["enemy"] else ages.get(s, 0) + 1 for s in mem.last_seen}
                mem_age = np.zeros(64, np.uint8)
                for s, a in ages.items():
                    mem_age[chess.parse_square(s)] = min(a, 254)
                rem = mem.remaining()
                vis_n = {t: sum(1 for u in obs["enemy"].values() if u == t) for t in "PNBRQ"}
                mem_n = {t: sum(1 for s, u in mem.last_seen.items() if u == t and s not in obs["enemy"]) for t in "PNBRQ"}
                counts = [max(0, rem[t]) for t in "PNBRQ"] + [max(0, rem[t] - vis_n[t] - mem_n[t]) for t in "PNBRQ"]
                known = seen & np.array([b.piece_at(s) is not None for s in chess.SQUARES])
                for s in mem.last_seen:
                    known[chess.parse_square(s)] = True
                in_view = {chess.parse_square(s) for s in obs["enemy"]}
                att = np.zeros(64, bool)
                for s in b.attackers(not c, ksq):
                    if s not in in_view:
                        att[s] = True
                hid = np.zeros(64, np.uint8)
                for s in chess.SquareSet(b.occupied_co[not c]):
                    if not seen[s]:
                        hid[s] = b.piece_type_at(s)
                after = b.copy()
                after.push(chess.Move.from_uci(mv))
                k2 = after.king(c)
                o = np.arange(64) ^ flip                       # oriented index of every square
                ori = lambda a: a[o]                           # value at oriented square j = value at square j ^ flip
                cols["bits"].append(pack(enc(obs, mem), obs["ply"]))
                cols["ply"].append(obs["ply"])
                cols["att"].append(np.packbits(ori(att)))
                cols["hid"].append(ori(hid))
                cols["unseen"].append(np.packbits(ori(~seen)))
                cols["cand"].append(np.packbits(ori(candidates(ksq, seen, known))))
                cols["king"].append(ksq ^ flip)
                cols["escaped"].append(k2 is None or not after.attackers(not c, k2))
                cols["learn"].append(obs["ply"] >= start)
                cols["counts"].append(np.array(counts, np.uint8))
                cols["fog_age"].append(ori(fog_age))
                cols["mem_age"].append(ori(mem_age))
                turn += 1
            game.play(mv)
        g_off.append(len(cols["ply"]))
        g_id.append(gid)
    out = {k: np.array(v) for k, v in cols.items()}
    out["ply"] = out["ply"].astype(np.int16)
    out["king"] = out["king"].astype(np.uint8)
    out["escaped"] = out["escaped"].astype(np.uint8)
    out["learn"] = out["learn"].astype(np.uint8)
    out["g_off"], out["g_id"] = np.array(g_off, np.int64), np.array(g_id, np.int64)
    return out


def join(parts):
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "g_off"}
    offs, base = [np.zeros(1, np.int64)], 0
    for p in parts:
        offs.append(p["g_off"][1:] + base)
        base += p["g_off"][-1]
    out["g_off"] = np.concatenate(offs)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", default="", help="play_games.py files (glob, comma-separated)")
    ap.add_argument("--arena", default="", help="fow.arena .jsonl files of an agent against the bots (glob)")
    ap.add_argument("--agent-dir", default=os.path.join(ROOT, "agents", "turn_transformer_danger"))
    ap.add_argument("--max-games", type=int, default=10 ** 9, help="at most this many games in total")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = sorted(f for p in (args.games + "," + args.arena).split(",") if p for f in glob.glob(p))
    assert files, "no input files"
    per_file = -(-args.max_games // len(files)) if args.max_games < 10 ** 9 else 10 ** 9
    with mp.Pool(min(args.workers, len(files))) as pool:
        parts = pool.map(label_file, [(f, args.agent_dir, per_file) for f in files])
    out = join([p for p in parts if len(p["ply"])])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    att = np.unpackbits(out["att"], axis=1).any(1)
    print(f"{args.out}: {len(out['g_id'])} games, {len(out['ply'])} turns from {len(files)} files; "
          f"king attacked by a hidden piece on {att.sum()} turns ({100 * att.mean():.2f}%), "
          f"escaped on {int(out['escaped'][att].sum())} of them")


if __name__ == "__main__":
    main()
