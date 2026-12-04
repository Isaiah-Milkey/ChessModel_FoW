"""How well can a turn transformer tell where its king is attacked from? A small probe head reads the
network's CNN features and transformer output for every turn and is trained on the labels of
attack_labels.py (the hidden board). Training and analysis only: the probe is never part of an agent.

    python baselines/fow_games/attack_probe.py --net runs/rl_danger/best --name danger_frozen
    python baselines/fow_games/attack_probe.py --net agents/turn_transformer_late --name late_frozen
    python baselines/fow_games/attack_probe.py --net agents/turn_transformer_late --random --name random
    python baselines/fow_games/attack_probe.py --net agents/turn_transformer_late --finetune --name late_finetune

Variants: frozen (what the trained network already knows), --random (the same architecture with
random weights: what a probe reads from the inputs alone), --finetune (the network learns too: roughly
what training with an attack head could reach).

Three outputs, trained together on the squares the agent cannot see:
  attacker map   per square: a hidden enemy piece here attacks my king
  hidden pieces  per square: nothing, P, N, B, R, Q or K
  attacked       per turn: my king is attacked by some hidden piece
Writes runs/attack_probe/<name>.json and prints the comparison with two hand-made predictors:
the danger plane (plane 29 on the king's square) and the number of squares out of view from which
some piece could reach the king (attack_labels.py's `cand`, the "open lines into the fog").

--extras tests facts the agent could be given (attack_labels.py's counts, fog_age, mem_age): "head"
feeds them to the probe next to the network's features; "input" adds them to the network as 12 new
input planes with zero weights (2 maps, 10 constant planes), for use with --finetune.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "baselines", "fow_games"))
from rl_loop import chunks_of, features, load_module, load_policy  # noqa: E402
from widen_inputs import widen  # noqa: E402
from encode_seq import unpack  # noqa: E402
from guard import Guard  # noqa: E402

N_SQ, N_G = 2, 10
G_SCALE = np.array([8, 2, 2, 2, 1] * 2, np.float32)


def extras(d, rows, dev):
    """[n, 2, 8, 8] square facts (turns since in view, turns since a remembered piece was seen; 20+ = 1)
    and [n, 10] counts of enemy pieces left and unaccounted for (divided by the starting numbers)."""
    sq = np.stack([d["fog_age"][rows], d["mem_age"][rows]], 1).astype(np.float32)
    sq = np.minimum(sq, 20) / 20
    g = d["counts"][rows].astype(np.float32) / G_SCALE
    return (torch.from_numpy(sq.reshape(-1, N_SQ, 8, 8)).to(dev), torch.from_numpy(g).to(dev))


PHASES = [(0, 20, "plies 1-20"), (20, 50, "plies 21-50"), (50, 10 ** 4, "plies 51+")]
DANGER = 29


class Probe(nn.Module):
    def __init__(self, ch=64, d=128, k=64, extra=False):
        super().__init__()
        self.extra = extra
        self.h, self.c = nn.Conv2d(ch + (N_SQ if extra else 0), k, 1), nn.Linear(d + (N_G if extra else 0), k)
        self.mid = nn.Sequential(nn.ReLU(), nn.Conv2d(k, k, 3, padding=1), nn.ReLU())
        self.att, self.hid = nn.Conv2d(k, 1, 1), nn.Conv2d(k, 7, 1)
        self.any = nn.Linear(2 * k, 1)

    def forward(self, h, c, ex=None):
        if self.extra:
            h, c = torch.cat([h, ex[0]], 1), torch.cat([c, ex[1]], 1)
        z = self.mid(self.h(h) + self.c(c)[:, :, None, None])
        pooled = torch.cat([z.amax((2, 3)), z.mean((2, 3))], 1)
        return self.att(z).flatten(1), self.hid(z).flatten(2).transpose(1, 2), self.any(pooled)[:, 0]


def load(path):
    d = dict(np.load(path))
    for k in ("att", "unseen", "cand"):
        d[k] = np.unpackbits(d[k], axis=1).astype(bool)
    return d


def batch(d, ch, sel, planes, dev, mode=None):
    """Inputs of the selected chunks, chunk lengths, rows, and the extra facts (None unless --extras)."""
    cs = ch[sel]
    rows = np.concatenate([np.arange(a, a + n) for a, n in cs])
    x = torch.from_numpy(unpack(d["bits"][rows], d["ply"][rows])[:, :planes]).float().to(dev)
    ex = extras(d, rows, dev) if mode else None
    if mode == "input":
        x = torch.cat([x, ex[0], ex[1][:, :, None, None].expand(-1, -1, 8, 8)], 1)
    return x, cs[:, 1], rows, (ex if mode == "head" else None)


def losses(out, d, rows, dev):
    att_l, hid_l, any_l = out
    unseen = torch.from_numpy(d["unseen"][rows]).to(dev)
    att = torch.from_numpy(d["att"][rows]).float().to(dev)
    hid = torch.from_numpy(d["hid"][rows].astype(np.int64)).to(dev)
    m = unseen.float()
    l_att = (F.binary_cross_entropy_with_logits(att_l, att, reduction="none") * m).sum() / m.sum()
    l_hid = (F.cross_entropy(hid_l.reshape(-1, 7), hid.reshape(-1), reduction="none").view_as(m) * m).sum() / m.sum()
    l_any = F.binary_cross_entropy_with_logits(any_l, att.amax(1))
    return l_att + l_hid + l_any


def freeze_norms(net):
    for m in net.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.Dropout)):
            m.eval()


@torch.no_grad()
def predict(net, probe, d, planes, dev, mode=None, size=64):
    ch, _ = chunks_of(d["g_off"], net.context)
    n = len(d["ply"])
    p_att, p_any, top_cls = np.zeros((n, 64), np.float32), np.zeros(n, np.float32), np.zeros((n, 64), np.uint8)
    ce = np.zeros((n, 64), np.float32)
    net.eval(), probe.eval()
    for i in range(0, len(ch), size):
        x, lens, rows, ex = batch(d, ch, np.arange(i, min(i + size, len(ch))), planes, dev, mode)
        h, c = features(net, x, lens)
        a, hd, an = probe(h, c, ex)
        p_att[rows] = torch.sigmoid(a).cpu().numpy()
        p_any[rows] = torch.sigmoid(an).cpu().numpy()
        top_cls[rows] = hd.argmax(-1).cpu().numpy().astype(np.uint8)
        tgt = torch.from_numpy(d["hid"][rows].astype(np.int64)).to(dev)
        ce[rows] = F.cross_entropy(hd.reshape(-1, 7), tgt.reshape(-1), reduction="none").view(len(rows), 64).cpu().numpy()
    return p_att, p_any, top_cls, ce


def auc(score, y):
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):                                     # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = y.sum()
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / max(pos * (len(y) - pos), 1))


def avg_precision(score, y):
    """Average precision, with tied scores counted together."""
    order = np.argsort(-score, kind="stable")
    s, t = score[order], y[order]
    tp = fp = 0
    ap, prev_recall, pos = 0.0, 0.0, max(int(y.sum()), 1)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        tp += int(t[i:j + 1].sum())
        fp += int((~t[i:j + 1]).sum())
        recall = tp / pos
        ap += (recall - prev_recall) * tp / (tp + fp)
        prev_recall = recall
        i = j + 1
    return float(ap)


def precision_at_recall(score, y, recall):
    order = np.argsort(-score, kind="stable")
    tp = np.cumsum(y[order])
    k = int(np.searchsorted(tp, recall * y.sum()))
    k = min(k, len(y) - 1)
    return float(tp[k] / (k + 1))


def report(d, preds, prior_ce):
    p_att, p_any, top_cls, ce = preds
    y = d["att"].any(1)
    out = {}
    for lo, hi, name in [(0, 10 ** 4, "all")] + PHASES:
        r = (d["ply"] >= lo) & (d["ply"] < hi)
        yr = y[r]
        e = {"turns": int(r.sum()), "attacked": int(yr.sum())}
        if yr.sum() >= 5 and (~yr).sum() >= 5:
            e["auc"], e["ap"] = auc(p_any[r], yr), avg_precision(p_any[r], yr)
            lines = d["cand"][r].sum(1).astype(float)
            e["auc_open_lines"], e["ap_open_lines"] = auc(lines, yr), avg_precision(lines, yr)
            if "danger" in d:
                pl = d["danger"][r].astype(bool)
                tp = int((pl & yr).sum())
                e["plane_recall"], e["plane_precision"] = tp / int(yr.sum()), tp / max(int(pl.sum()), 1)
                e["probe_precision_at_plane_recall"] = precision_at_recall(p_any[r], yr, e["plane_recall"])
            ra = np.flatnonzero(r & y)                    # where is it attacked from, on attacked turns
            masked = np.where(d["unseen"][ra], p_att[ra], -1)
            best = masked.argmax(1)
            e["top1"] = float(d["att"][ra, best].mean())
            top3 = np.argsort(-masked, 1)[:, :3]
            e["top3"] = float(np.take_along_axis(d["att"][ra], top3, 1).any(1).mean())
            cand = d["cand"][ra]
            e["top1_random_candidate"] = float(((d["att"][ra] & cand).sum(1) / np.maximum(cand.sum(1), 1)).mean())
        u = d["unseen"][r]
        slider = u & np.isin(d["hid"][r], (3, 4, 5))
        e["hidden_slider_squares"] = int(slider.sum())
        e["hidden_slider_type_correct"] = float((top_cls[r][slider] == d["hid"][r][slider]).mean()) if slider.any() else None
        e["hidden_ce"] = float(ce[r][u].mean())
        e["hidden_ce_prior"] = float(prior_ce[r][u].mean())
        out[name] = e
    return out


def behaviour(d, p_any):
    """On turns where a hidden piece attacks the king: how often the move played got the king out of
    the attack, by how sure the probe was that the king was attacked."""
    y = d["att"].any(1)
    out = {}
    for lo, hi, name in [(0, 0.2, "probe below 0.2"), (0.2, 0.5, "probe 0.2-0.5"), (0.5, 1.01, "probe 0.5+")]:
        r = y & (p_any >= lo) & (p_any < hi) & (d["learn"] == 1)
        out[name] = {"turns": int(r.sum()), "escaped": float(d["escaped"][r].mean()) if r.any() else None}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", required=True, help="agent directory with weights/ (its config gives the planes)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--random", action="store_true", help="random weights instead of the trained ones")
    ap.add_argument("--finetune", action="store_true", help="train the network with the probe")
    ap.add_argument("--train", default="data/attack/train.npz")
    ap.add_argument("--test", default="data/attack/test_r24.npz,data/attack/test_arena_danger.npz,data/attack/test_arena_late.npz")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--net-lr", type=float, default=1e-4)
    ap.add_argument("--chunks", type=int, default=48, help="chunks of turns per batch")
    ap.add_argument("--extras", choices=["head", "input"], help="give the extra facts to the probe or the network")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/attack_probe")
    args = ap.parse_args()
    Guard("attack_probe")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.random:
        m = load_module(os.path.join(args.net, "model.py"), "probe_model")
        net = m.PolicyNet(**json.load(open(os.path.join(args.net, "config.json"))))
    else:
        net = load_policy(args.net)
    planes = net.stem[0].in_channels
    if args.extras == "input":                           # 12 more input planes, zero weights at first
        m = load_module(os.path.join(args.net, "model.py"), "probe_model_wide")
        cfg = dict(json.load(open(os.path.join(args.net, "config.json"))), in_planes=planes + N_SQ + N_G)
        wide = m.PolicyNet(**cfg)
        wide.load_state_dict(widen(net.state_dict(), wide.state_dict()))
        net = wide
    net.to(dev)
    probe = Probe(net.stem[0].out_channels, net.film.in_features, extra=args.extras == "head").to(dev)
    params = [{"params": probe.parameters(), "lr": args.lr}]
    if args.finetune:
        params.append({"params": net.parameters(), "lr": args.net_lr})
    else:
        for p in net.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(params, weight_decay=1e-4)

    tr = load(args.train)
    ch, _ = chunks_of(tr["g_off"], net.context)
    t0 = time.time()
    for ep in range(args.epochs):
        probe.train()
        net.train() if args.finetune else net.eval()
        freeze_norms(net)
        tot, n = 0.0, 0
        for k, sel in enumerate(np.array_split(rng.permutation(len(ch)), max(1, len(ch) // args.chunks))):
            x, lens, rows, ex = batch(tr, ch, sel, planes, dev, args.extras)
            with torch.set_grad_enabled(args.finetune):
                h, c = features(net, x, lens)
            loss = losses(probe(h, c, ex), tr, rows, dev)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, n = tot + float(loss), n + 1
            if k % 200 == 0:
                print(f"  epoch {ep + 1} step {k}: loss {tot / n:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        print(f"epoch {ep + 1}: train loss {tot / n:.4f}", flush=True)

    # per-square prior over hidden pieces, from the training labels: the baseline for the hidden map
    counts = np.ones((64, 7))
    u = tr["unseen"]
    for cls in range(7):
        counts[:, cls] += ((tr["hid"] == cls) & u).sum(0)
    prior_logp = np.log(counts / counts.sum(1, keepdims=True))
    del tr

    result = {"net": args.net, "random": args.random, "finetune": args.finetune, "extras": args.extras, "planes": planes,
              "epochs": args.epochs, "minutes": round((time.time() - t0) / 60, 1), "tests": {}}
    for path in args.test.split(","):
        d = load(path)
        x29 = unpack(d["bits"], d["ply"])
        if x29.shape[1] > DANGER:                          # danger plane on the king's square
            d["danger"] = x29[np.arange(len(d["ply"])), DANGER].reshape(-1, 64)[np.arange(len(d["ply"])), d["king"]]
        del x29
        preds = predict(net, probe, d, planes, dev, args.extras)
        prior_ce = -prior_logp[np.arange(64)[None, :], d["hid"]]
        name = os.path.splitext(os.path.basename(path))[0]
        result["tests"][name] = {"metrics": report(d, preds, prior_ce), "behaviour": behaviour(d, preds[1])}
        a = result["tests"][name]["metrics"]["all"]
        print(f"{name}: attacked AUC {a.get('auc', float('nan')):.3f} (open lines {a.get('auc_open_lines', float('nan')):.3f}), "
              f"AP {a.get('ap', float('nan')):.3f} (open lines {a.get('ap_open_lines', float('nan')):.3f}), "
              f"attacker top-1 {a.get('top1', float('nan')):.2f} top-3 {a.get('top3', float('nan')):.2f} "
              f"(random candidate {a.get('top1_random_candidate', float('nan')):.2f}), "
              f"hidden map CE {a['hidden_ce']:.3f} (prior {a['hidden_ce_prior']:.3f})", flush=True)
    os.makedirs(args.out, exist_ok=True)
    json.dump(result, open(os.path.join(args.out, args.name + ".json"), "w"), indent=1)
    print("wrote", os.path.join(args.out, args.name + ".json"))


if __name__ == "__main__":
    main()
