"""Training-only extras for rl_loop.py: labels from the real board, an attack head on the policy's
features, and a "keep the king covered" signal. None of this is part of an agent.

Per agent turn, from the real board (turn_labels):
  att        packed 64 squares: hidden enemy pieces (not in view this turn) attacking our king
  hid        [64]: what stands on each square out of view (0 nothing, 1-6 = P N B R Q K)
  unseen     packed 64 squares out of view
  lines      open lines from the king into the fog: of the 8 directions, those that run over squares
             in view with no piece we know of (ours, or an enemy in view) until a square out of view
  attackers  enemy pieces attacking our king (in view or not)
  escaped    1 if our king is not attacked after the move we played
Squares are oriented as the agent sees them (flipped for Black), like the input planes.

Attack head (--aux-weight): reads the CNN features and transformer output of every turn and predicts
the attacker map, the hidden-piece map and whether the king is attacked by a hidden piece; its loss
trains the shared CNN and transformer too (runs/attack_probe: about +25% precision at spotting attacks).

Shelter signal (--shelter-lines, --shelter-attack): a potential on our position from ply --shelter-from
on, phi = -(lines_w x min(lines, 4) + attack_w x min(attackers, 2)); the reward after our turn t is
phi(t+1) - phi(t) (0 after the last turn), whose generalized advantage is added to the advantage. Over a
whole game these rewards add up to -phi(first turn), so the game is still won the same way; the signal
only makes the effect of a move on the king's cover felt at once.
"""
import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
LABEL_KEYS = ("att", "hid", "unseen", "lines", "attackers", "escaped")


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


def turn_labels(board, obs, me, move):
    """Labels of the agent's turn (board before `move`, obs = the agent's observation)."""
    c = chess.WHITE if me == "white" else chess.BLACK
    flip = 0 if me == "white" else 56
    k = board.king(c)
    seen = {chess.parse_square(s) for s in obs["visible"]}
    in_view = {chess.parse_square(s) for s in obs["enemy"]}
    attackers = board.attackers(not c, k)
    att, hid, unseen = np.zeros(64, bool), np.zeros(64, np.uint8), np.ones(64, bool)
    for s in seen:
        unseen[s ^ flip] = False
    for s in attackers:
        if s not in in_view:
            att[s ^ flip] = True
    for s in chess.SquareSet(board.occupied_co[not c]):
        if s not in seen:
            hid[s ^ flip] = board.piece_type_at(s)
    after = board.copy()
    after.push(chess.Move.from_uci(move))
    k2 = after.king(c)
    return dict(att=np.packbits(att), hid=hid, unseen=np.packbits(unseen),
                lines=open_lines(k, seen, set(chess.SquareSet(board.occupied_co[c])) | in_view),
                attackers=len(attackers), escaped=int(k2 is None or not after.attackers(not c, k2)))


def stack_labels(rows):
    return dict(att=np.stack([r["att"] for r in rows]), hid=np.stack([r["hid"] for r in rows]),
                unseen=np.stack([r["unseen"] for r in rows]), lines=np.array([r["lines"] for r in rows], np.int8),
                attackers=np.array([r["attackers"] for r in rows], np.int8),
                escaped=np.array([r["escaped"] for r in rows], np.uint8))


class AttackHead(nn.Module):
    def __init__(self, ch=64, d=128, k=64):
        super().__init__()
        self.h, self.c = nn.Conv2d(ch, k, 1), nn.Linear(d, k)
        self.mid = nn.Sequential(nn.ReLU(), nn.Conv2d(k, k, 3, padding=1), nn.ReLU())
        self.att, self.hid = nn.Conv2d(k, 1, 1), nn.Conv2d(k, 7, 1)
        self.any = nn.Linear(2 * k, 1)

    def forward(self, h, c):
        z = self.mid(self.h(h) + self.c(c)[:, :, None, None])
        pooled = torch.cat([z.amax((2, 3)), z.mean((2, 3))], 1)
        return self.att(z).flatten(1), self.hid(z).flatten(2).transpose(1, 2), self.any(pooled)[:, 0]


def attack_loss(out, buf, rows, dev):
    att_l, hid_l, any_l = out
    unseen = torch.from_numpy(np.unpackbits(buf["unseen"][rows], axis=1)).to(dev).float()
    att = torch.from_numpy(np.unpackbits(buf["att"][rows], axis=1)).to(dev).float()
    hid = torch.from_numpy(buf["hid"][rows].astype(np.int64)).to(dev)
    l_att = (F.binary_cross_entropy_with_logits(att_l, att, reduction="none") * unseen).sum() / unseen.sum()
    l_hid = (F.cross_entropy(hid_l.reshape(-1, 7), hid.reshape(-1), reduction="none").view_as(unseen)
             * unseen).sum() / unseen.sum()
    return l_att + l_hid + F.binary_cross_entropy_with_logits(any_l, att.amax(1))


def potential(buf, from_ply, lines_w, attack_w):
    late = buf["ply"] >= from_ply
    return -np.where(late, lines_w * np.minimum(buf["lines"], 4) + attack_w * np.minimum(buf["attackers"], 2),
                     0.0).astype(np.float32)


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


def round_stats(buf, from_ply=20, late_ply=50):
    """Behaviour of the agent in a round's games (its own moves only, not a mid-game start's opening)."""
    learn = buf["learn"].astype(bool)
    att = np.unpackbits(buf["att"], axis=1).any(1)
    after = learn & (buf["ply"] >= from_ply)
    late = learn & (buf["ply"] >= late_ply)
    last = buf["g_off"][1:] - 1
    lost_late = int(((buf["g_res"] < 0) & (buf["ply"][last] >= late_ply)).sum())
    return {"under_hidden_attack_after20": round(float(att[after].mean()), 4),
            "escaped_when_attacked_after20": round(float(buf["escaped"][after & att].mean()), 3) if (after & att).any() else None,
            "open_lines_after20": round(float(buf["lines"][after].mean()), 3),
            "late_losses_per100_turns": round(100 * lost_late / max(int(late.sum()), 1), 2)}
