"""Quick offline test of a "keep the king covered" signal: fine-tune a policy twice on games already
played, once as rl_loop.py trains (PPO with its value network, KL to the start) and once with the
shelter signal added to the advantages, then compare what each would play and how strong it is.

    python baselines/fow_games/shelter_offline.py --init agents/turn_transformer_late \
        --games "runs/rl_late/games/games_r[456]_*.jsonl.gz" --value runs/rl_late/value.safetensors \
        --test "runs/eval_3bots_seed[67]_rl_late_best.jsonl" --out runs/shelter_offline

Shelter signal (training only, never part of the agent). A potential on the position at each of our
turns, from ply --from-ply on (0 before):
    phi = -(--line-w x open lines from the king into the fog (at most 4) + --attack-w x enemy pieces
           attacking the king on the real board (at most 2))
open lines as in runs/overnight/king_activity.py: of the 8 directions from the king, those that run over
squares in view with no piece we know of until a square out of view. The reward after our turn t is
phi(t+1) - phi(t) (0 after the last turn), and its generalized advantage (same lambda) is added to the
advantage from the value network. Over a whole game these rewards add up to -phi(first turn), so they
push towards covering the king sooner without changing what the game is won by.
"""
import argparse
import glob
import gzip
import json
import multiprocessing as mp
import os
import sys
import time

import chess
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "baselines", "fow_games"))
import rl_loop as L  # noqa: E402
from encode_seq import pack  # noqa: E402
from fow.game import Game  # noqa: E402
from generate_data import load_encoding  # noqa: E402
from guard import Guard  # noqa: E402

DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def open_lines(k, seen, blocked):
    n, f0, r0 = 0, k % 8, k // 8
    for df, dr in DIRS:
        f, r = f0 + df, r0 + dr
        while 0 <= f < 8 and 0 <= r < 8:
            s = r * 8 + f
            if s not in seen:
                n += 1
                break
            if s in blocked:
                break
            f, r = f + df, r + dr
    return n


def danger_file(path):
    """(open lines, real attackers) of our king at each agent turn, in encode_record_file's row order."""
    out = []
    with gzip.open(path, "rt") as f:
        for line in f:
            rec = json.loads(line)
            me = rec["agent_color"]
            c = chess.WHITE if me == "white" else chess.BLACK
            game = Game()
            for mv in rec["moves"]:
                obs = game.observation()
                if obs["color"] == me:
                    b = game.board
                    k = b.king(c)
                    seen = {chess.parse_square(s) for s in obs["visible"]}
                    blocked = set(chess.SquareSet(b.occupied_co[c])) | {chess.parse_square(s) for s in obs["enemy"]}
                    out.append((open_lines(k, seen, blocked), len(b.attackers(not c, k))))
                game.play(mv)
    return np.array(out, np.int16).reshape(-1, 2)


def test_file(job):
    """Positions of our agent in a fow.arena file: packed inputs, legal policy indices, and for each legal
    move the open lines it leaves (view before the move) and whether the king is attacked after it."""
    path, agent_dir = job
    make_memory, enc, legal_idx, move_idx = load_encoding(agent_dir)
    bits, ply, g_off, moves, played = [], [], [0], [], []
    for line in open(path):
        r = json.loads(line)
        me = "black" if r["white"].startswith("bot:") else "white"
        c = chess.WHITE if me == "white" else chess.BLACK
        game, mem = Game(), make_memory()
        for uci in r["moves"]:
            obs = game.observation()
            if obs["color"] == me:
                mem.update(obs)
                bits.append(pack(enc(obs, mem), obs["ply"]))
                ply.append(obs["ply"])
                played.append(move_idx(uci if len(uci) == 4 else uci[:4] + "q", me))
                b = game.board
                seen = {chess.parse_square(s) for s in obs["visible"]}
                enemy = {chess.parse_square(s) for s in obs["enemy"]}
                info = {}
                for idx, mv in legal_idx(obs).items():
                    a = b.copy()
                    a.push(chess.Move.from_uci(mv))
                    k = a.king(c)
                    own = set(chess.SquareSet(a.occupied_co[c]))
                    blocked = own | {s for s in enemy if a.color_at(s) == (not c)}
                    info[idx] = (open_lines(k, seen | own, blocked), bool(a.attackers(not c, k)))
                moves.append(info)
            game.play(uci)
        g_off.append(len(ply))
    return dict(bits=np.stack(bits), ply=np.array(ply, np.int16), g_off=np.array(g_off, np.int64),
                played=np.array(played, np.int64)), moves


def shaping_adv(buf, phi, lam):
    """Generalized advantage of the rewards phi(t+1) - phi(t), with phi = 0 after a game's last turn."""
    adv = np.zeros(len(phi), np.float32)
    for g in range(len(buf["g_off"]) - 1):
        a, b = buf["g_off"][g], buf["g_off"][g + 1]
        r = np.r_[phi[a + 1:b], 0.0] - phi[a:b]
        carry = 0.0
        for t in range(b - a - 1, -1, -1):
            carry = r[t] + lam * carry
            adv[a + t] = carry
    return adv


def finetune(args, buf, ch, adv, w_pol, dev, out_dir):
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    net = L.load_policy(args.init).to(dev)
    anchor = L.load_policy(args.init).to(dev)
    for p in anchor.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    net.eval()                                            # dropout off, batch-norm statistics frozen
    st = {"kl": 0.0, "w": 0.0}
    for _ in range(args.epochs):
        for sel in L.batches(len(ch), args.batch, rng):
            x, lens, rows = L.gather(buf, ch, sel, dev)
            lp, mb = L.masked_logp(net, buf, x, lens, rows, dev)
            with torch.no_grad():
                lp0, _ = L.masked_logp(anchor, buf, x, lens, rows, dev)
            ar = torch.arange(len(rows), device=dev)
            mv = torch.from_numpy(buf["move"][rows]).to(dev)
            rho = torch.exp(lp[ar, mv] - torch.from_numpy(buf["logp_r"][rows]).to(dev))
            A = torch.from_numpy(adv[rows]).to(dev)
            w = torch.from_numpy(w_pol[rows]).to(dev)
            if w.sum() == 0:
                continue
            pol = -torch.min(rho * A, rho.clamp(1 - args.clip, 1 + args.clip) * A)
            kl = torch.where(mb, lp0.exp() * (lp0 - lp), 0.0).sum(1)
            loss = (w * (pol + args.kl * kl)).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            st["kl"] += (w * kl).sum().item()
            st["w"] += w.sum().item()
    L.save_agent(net, args.init, out_dir, f"shelter_offline from {args.init}")
    return net, st["kl"] / st["w"]


@torch.no_grad()
def greedy_moves(net, test, dev, size=64):
    ch, _ = L.chunks_of(test["g_off"], net.context)
    out = np.zeros(len(test["ply"]), np.int64)
    for i in range(0, len(ch), size):
        x, lens, rows = L.gather(test, ch, np.arange(i, min(i + size, len(ch))), dev)
        h, c = L.features(net, x, lens)
        out[rows] = _best_legal(net.policy(h, c), rows)
    return out


_LEGAL = None


def _best_legal(logits, rows):
    lg = logits.cpu().numpy()
    return np.array([max(_LEGAL[r], key=lambda i: lg[k, i]) for k, r in enumerate(rows)])


def behaviour(test, moves, chosen, ply_lo, ply_hi):
    rows = [r for r in range(len(chosen)) if ply_lo <= test["ply"][r] < ply_hi]
    excess = np.array([moves[r][chosen[r]][0] - min(v[0] for v in moves[r].values()) for r in rows])
    unsafe = np.array([moves[r][chosen[r]][1] and not all(v[1] for v in moves[r].values()) for r in rows])
    return {"turns": len(rows), "most_sheltered": round(float((excess == 0).mean()), 4),
            "excess_lines": round(float(excess.mean()), 4), "unsafe_when_safe_existed": int(unsafe.sum())}


def main():
    global _LEGAL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="agents/turn_transformer_late")
    ap.add_argument("--games", default="runs/rl_late/games/games_r[456]_*.jsonl.gz")
    ap.add_argument("--value", default="runs/rl_late/value.safetensors")
    ap.add_argument("--test", default="runs/eval_3bots_seed[67]_rl_late_best.jsonl")
    ap.add_argument("--out", default="runs/shelter_offline")
    ap.add_argument("--from-ply", type=int, default=20)
    ap.add_argument("--line-w", type=float, default=0.03)
    ap.add_argument("--attack-w", type=float, default=0.15)
    ap.add_argument("--lam", type=float, default=0.8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--turn-cap", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    L.GUARD = Guard("shelter_offline")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()

    files = sorted(glob.glob(args.games))
    with mp.get_context("spawn").Pool(min(args.workers, len(files))) as pool:
        parts = pool.map(L.encode_record_file, [(f, args.init, True) for f in files])
        dangers = pool.map(danger_file, files)
    buf = L.join(parts, ("bits", "ply", "move", "legal", "logp_b", "learn", "g_res", "g_opp", "g_id", "g_off"))
    dz = np.concatenate(dangers)
    assert len(dz) == len(buf["ply"]), (len(dz), len(buf["ply"]))
    del parts
    print(f"{len(buf['g_res']):,} games, {len(buf['ply']):,} turns from {len(files)} files "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    net0 = L.load_policy(args.init).to(dev)
    ch, _ = L.chunks_of(buf["g_off"], net0.context)
    buf["logp_r"] = L.round_logp(net0, buf, ch, dev)      # the starting model: every ratio starts at 1
    critic = L.Critic(net0).to(dev)
    critic.load_state_dict(L.load_file(args.value))
    _, res, opp, glen = L.per_row(buf)
    v = L.predict_values(critic, buf, ch, opp, dev)
    adv = L.gae(buf, v, args.lam)
    late = buf["ply"] >= args.from_ply
    phi = -np.where(late, args.line_w * np.minimum(dz[:, 0], 4) + args.attack_w * np.minimum(dz[:, 1], 2), 0.0)
    s_adv = shaping_adv(buf, phi.astype(np.float32), args.lam)
    w_pol = (np.minimum(1, args.turn_cap / glen) * buf["learn"]).astype(np.float32)
    print(f"value MSE on these games {float(np.mean((v - res) ** 2)):.4f}; mean |advantage| {np.abs(adv).mean():.4f}, "
          f"mean |shelter advantage| {np.abs(s_adv).mean():.4f} (after ply {args.from_ply}: "
          f"{np.abs(s_adv[late]).mean():.4f})", flush=True)
    del critic

    nets, result = {"start": net0}, {"args": vars(args), "kl": {}}
    for name, a in (("base", adv), ("shelter", adv + s_adv)):
        nets[name], result["kl"][name] = finetune(args, buf, ch, a, w_pol, dev, os.path.join(args.out, name))
        print(f"{name}: fine-tuned, KL to the start {result['kl'][name]:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    del buf

    tfiles = sorted(glob.glob(args.test))
    with mp.get_context("spawn").Pool(min(args.workers, len(tfiles))) as pool:
        tparts = pool.map(test_file, [(f, args.init) for f in tfiles])
    test = L.join([p[0] for p in tparts], ("bits", "ply", "played", "g_off"))
    moves = [m for p in tparts for m in p[1]]
    _LEGAL = [list(m) for m in moves]
    result["behaviour"] = {}
    for name, net in nets.items():
        chosen = greedy_moves(net, test, dev)
        result["behaviour"][name] = {ph: behaviour(test, moves, chosen, lo, hi)
                                     for lo, hi, ph in ((0, 20, "plies 1-20"), (20, 50, "plies 21-50"),
                                                        (50, 10 ** 4, "plies 51+"))}
        if name == "start":                               # the starting model must replay its own games
            result["start_matches_played"] = round(float((chosen == test["played"]).mean()), 4)
            print(f"start model's top move = move it played in these games: {100 * result['start_matches_played']:.1f}%")
        print(name, json.dumps(result["behaviour"][name]), flush=True)
    base_c, sh_c = greedy_moves(nets["base"], test, dev), greedy_moves(nets["shelter"], test, dev)
    result["moves_differ_base_vs_shelter"] = round(float((base_c != sh_c).mean()), 4)
    print(f"greedy moves differ between base and shelter on {100 * result['moves_differ_base_vs_shelter']:.1f}% of positions")
    json.dump(result, open(os.path.join(args.out, "result.json"), "w"), indent=1)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
