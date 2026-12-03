"""Turn an observation (plus memory) into network input, and moves into policy indices.

Board orientation: the board is flipped for Black, so the side to move always plays "up".
Input planes (30 x 8 x 8):
   0-5   your pawns, knights, bishops, rooks, queens, king
   6-11  enemy pieces you can see now (same order)
   12    squares you can see
   13-18 enemy pieces you saw earlier and have not seen move since (memory)
   19    your kingside castling right (all ones or all zeros)
   20    your queenside castling right
   21    the square where you lost a piece on the opponent's last move
   22    turn number: min(ply, PLY_CAP) on every square (model.py divides by PLY_CAP)
   23-24 from and to square of your previous move
   25-26 from and to square of your move before that
   27-28 from and to square of your move 3 turns ago
   29    danger from the fog: squares you can see that a hidden enemy rook, bishop or queen could
         reach, that is, a straight (diagonal) line from the square runs over empty squares you can
         see into a square you cannot see, while the enemy may still have a rook or queen (bishop or
         queen) you cannot see. Squares you cannot see stay 0 (your pieces are never on them)
Planes 0-28 are the same as agents/turn_transformer. Planes stay uint8.
Moves: index = from_square * 64 + to_square (oriented). Promotions always use the queen.
"""
import numpy as np

from history import N_MOVES_KEPT, HistoryMemory

ORDER = "PNBRQK"
N_PLANES = 30
N_MOVES = 64 * 64
TURN_PLANE = 22
MOVE_PLANES = 23
DANGER = 29
PLY_CAP = 100   # the turn plane is 1.0 from ply 100 (move 50) on

STRAIGHT = [(0, 1), (0, -1), (1, 0), (-1, 0)]
DIAGONAL = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def _rays(dirs):
    """For every square (a1 = 0), the squares along each direction, nearest first."""
    out = []
    for s in range(64):
        f, r = s % 8, s // 8
        rays = []
        for df, dr in dirs:
            ray, ff, rr = [], f + df, r + dr
            while 0 <= ff < 8 and 0 <= rr < 8:
                ray.append(rr * 8 + ff)
                ff, rr = ff + df, rr + dr
            rays.append(ray)
        out.append(rays)
    return out


STRAIGHT_RAYS, DIAGONAL_RAYS = _rays(STRAIGHT), _rays(DIAGONAL)


def sq_index(name: str) -> int:
    return (ord(name[1]) - ord("1")) * 8 + (ord(name[0]) - ord("a"))


def orient(sq: int, color: str) -> int:
    return sq if color == "white" else sq ^ 56


def make_memory() -> HistoryMemory:
    return HistoryMemory()


def encode_from_memory(obs: dict, mem: HistoryMemory) -> np.ndarray:
    return encode(obs, mem.last_seen, mem.own_moves, mem.remaining())


def danger(obs: dict, last_seen: dict, remaining: dict | None = None) -> np.ndarray:
    """Plane 29 as a boolean [64] array over unoriented squares (a1 = 0).
    remaining: upper bound on enemy pieces of each type still on the board (Memory.remaining())."""
    seen = np.zeros(64, bool)
    for s in obs["visible"]:
        seen[sq_index(s)] = True
    occupied = np.zeros(64, bool)                         # every piece you know of: yours, visible, remembered
    for s in list(obs["own"]) + list(obs["enemy"]) + list(last_seen):
        occupied[sq_index(s)] = True
    rem = remaining or {"B": 2, "R": 2, "Q": 1}
    vis = {t: sum(1 for u in obs["enemy"].values() if u == t) for t in "BRQ"}
    may_hide = {"straight": rem["R"] + rem["Q"] > vis["R"] + vis["Q"],
                "diagonal": rem["B"] + rem["Q"] > vis["B"] + vis["Q"]}
    hidden = np.zeros(64, bool)
    for kind, all_rays in (("straight", STRAIGHT_RAYS), ("diagonal", DIAGONAL_RAYS)):
        if not may_hide[kind]:
            continue
        for s in np.flatnonzero(seen & ~hidden):
            for ray in all_rays[s]:
                for t in ray:
                    if not seen[t]:
                        hidden[s] = True
                        break
                    if occupied[t]:
                        break
                if hidden[s]:
                    break
    return hidden


def encode(obs: dict, last_seen: dict, own_moves: list, remaining: dict | None = None) -> np.ndarray:
    c = obs["color"]
    x = np.zeros((N_PLANES, 64), np.uint8)
    for s, t in obs["own"].items():
        x[ORDER.index(t), orient(sq_index(s), c)] = 1
    for s, t in obs["enemy"].items():
        x[6 + ORDER.index(t), orient(sq_index(s), c)] = 1
    for s in obs["visible"]:
        x[12, orient(sq_index(s), c)] = 1
    for s, t in last_seen.items():
        x[13 + ORDER.index(t), orient(sq_index(s), c)] = 1
    if obs["castling"]["kingside"]:
        x[19] = 1
    if obs["castling"]["queenside"]:
        x[20] = 1
    if obs.get("lost_on"):
        x[21, orient(sq_index(obs["lost_on"]), c)] = 1
    x[TURN_PLANE] = min(obs["ply"], PLY_CAP)
    for k, mv in enumerate(own_moves[:N_MOVES_KEPT]):
        x[MOVE_PLANES + 2 * k, orient(sq_index(mv[0:2]), c)] = 1
        x[MOVE_PLANES + 2 * k + 1, orient(sq_index(mv[2:4]), c)] = 1
    flip = 0 if c == "white" else 56
    x[DANGER, np.flatnonzero(danger(obs, last_seen, remaining)) ^ flip] = 1
    return x.reshape(N_PLANES, 8, 8)


def move_index(uci: str, color: str) -> int:
    return orient(sq_index(uci[0:2]), color) * 64 + orient(sq_index(uci[2:4]), color)


def legal_indices(obs: dict) -> dict:
    """policy index -> uci move, for the legal moves (under-promotions are left out)."""
    out = {}
    for mv in obs["legal_moves"]:
        if len(mv) == 5 and mv[4] != "q":
            continue
        out[move_index(mv, obs["color"])] = mv
    return out
