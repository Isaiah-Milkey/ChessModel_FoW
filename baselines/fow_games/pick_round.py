"""Pick a learning run's final round without trusting one lucky rating.

rl_loop.py rates every other round on one seed (600 games, about +-60 Elo) and keeps the best of
them, so the round it keeps is partly the luckiest. This takes the --top best-rated rounds from
<run>/log.jsonl, rates each again against the three bots on --seeds (seeds the loop never used),
pools all those games into one rating per round, and copies the best round to <run>/final.

    python baselines/fow_games/pick_round.py --run runs/rl_midlate --top 3 --seeds 6,7 --games 200

Writes <run>/pick/rNNN_s<seed>.jsonl (every game), <run>/pick/pick.json and <run>/final/.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from fow.bots import REFERENCE_RATINGS  # noqa: E402

BOTS = ("bot:greedy", "bot:guess-sf-4x500", "bot:guess-sf-16x1000")


def rating(opp, score):
    """The rating whose expected score against these opponents equals the total score (bisection)."""
    lo, hi = 0.0, 3000.0
    for _ in range(60):
        r = (lo + hi) / 2
        if (1 / (1 + 10 ** ((opp - r) / 400))).sum() < score.sum():
            lo = r
        else:
            hi = r
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="output folder of rl_loop.py")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--seeds", default="6,7")
    ap.add_argument("--games", type=int, default=200, help="games against each bot per seed")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    log = [json.loads(line) for line in open(os.path.join(args.run, "log.jsonl"))]
    rated = sorted([e for e in log if e.get("elo") is not None], key=lambda e: -e["elo"])[:args.top]
    os.makedirs(os.path.join(args.run, "pick"), exist_ok=True)
    results = []
    for e in rated:
        rdir = os.path.join(args.run, "rounds", f"r{e['round']:03d}").replace("\\", "/")
        opp, sc = [], []
        for s in args.seeds.split(","):
            out = os.path.join(args.run, "pick", f"r{e['round']:03d}_s{s}.jsonl")
            if not os.path.exists(out):
                subprocess.run([sys.executable, "-m", "fow.arena", rdir, *BOTS, "--games", str(args.games),
                                "--device", args.device, "--workers", str(args.workers), "--seed", s,
                                "--out", out + ".part"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
                os.replace(out + ".part", out)
            for line in open(out):
                g = json.loads(line)
                me = "white" if g["white"] == rdir else "black"
                x = {"1-0": 1.0, "0-1": 0.0}.get(g["result"], 0.5)
                sc.append(x if me == "white" else 1 - x)
                opp.append(REFERENCE_RATINGS[g["black" if me == "white" else "white"]])
        r = round(rating(np.array(opp), np.array(sc)))
        results.append({"round": e["round"], "loop_rating": e["elo"], "rating": r, "games": len(sc)})
        print(f"round {e['round']}: loop rating {e['elo']}, on seeds {args.seeds}: {r} ({len(sc)} games)", flush=True)
    best = max(results, key=lambda x: x["rating"])
    shutil.rmtree(os.path.join(args.run, "final"), ignore_errors=True)
    shutil.copytree(os.path.join(args.run, "rounds", f"r{best['round']:03d}"), os.path.join(args.run, "final"))
    json.dump({"seeds": args.seeds, "games_per_bot": args.games, "rounds": results, "picked": best["round"]},
              open(os.path.join(args.run, "pick", "pick.json"), "w"), indent=1)
    print(f"picked round {best['round']} -> {args.run}/final", flush=True)


if __name__ == "__main__":
    main()
