"""Turn an observation (plus memory) into network input, and moves into policy indices.

Board orientation: the board is flipped for Black, so the side to move always plays "up".
Input planes (41 x 8 x 8):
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
   29-31 squares out of view for at least 2, 5, 10 of your turns
   32-33 remembered enemy pieces (planes 13-18) last seen at least 3, 8 of your turns ago
   34-40 enemy pieces unaccounted for (still on the board by the memory's count of captures, but
         neither in view nor remembered), each plane all ones or all zeros: queen >= 1, rooks >= 1,
         rooks >= 2, bishops >= 1, bishops >= 2, knights >= 1, pawns >= 1 (a pawn may also have promoted)
Planes 0-28 are the same as agents/turn_transformer_late; 29-40 come only from your own observations
and memory (history.py). Planes stay uint8.
Moves: index = from_square * 64 + to_square (oriented). Promotions always use the queen.
"""
import numpy as np

from history import N_MOVES_KEPT, HistoryMemory

ORDER = "PNBRQK"
N_PLANES = 41
FACTS = 29
NAMES = [f + r for r in "12345678" for f in "abcdefgh"]   # square names, a1 = 0
N_MOVES = 64 * 64
TURN_PLANE = 22
MOVE_PLANES = 23
PLY_CAP = 100   # the turn plane is 1.0 from ply 100 (move 50) on


def sq_index(name: str) -> int:
    return (ord(name[1]) - ord("1")) * 8 + (ord(name[0]) - ord("a"))


def orient(sq: int, color: str) -> int:
    return sq if color == "white" else sq ^ 56


def make_memory() -> HistoryMemory:
    return HistoryMemory()


def encode_from_memory(obs: dict, mem: HistoryMemory) -> np.ndarray:
    x = encode(obs, mem.last_seen, mem.own_moves).reshape(N_PLANES, 64)
    c = obs["color"]
    flip = 0 if c == "white" else 56
    now = mem.turn - 1                                    # memory.update() has counted this turn
    for s in range(64):
        age = now - mem.seen_turn.get(NAMES[s], -10 ** 6)
        if age >= 2:
            o = s ^ flip
            x[FACTS, o] = 1
            x[FACTS + 1, o] = age >= 5
            x[FACTS + 2, o] = age >= 10
    for s, a in mem.piece_age.items():
        if s not in obs["enemy"] and a >= 3:
            o = sq_index(s) ^ flip
            x[FACTS + 3, o] = 1
            x[FACTS + 4, o] = a >= 8
    rem = mem.remaining()
    known = {t: 0 for t in "PNBRQ"}
    for t in list(obs["enemy"].values()) + [t for s, t in mem.last_seen.items() if s not in obs["enemy"]]:
        if t in known:
            known[t] += 1
    hidden = {t: rem[t] - known[t] for t in known}
    for k, (t, n) in enumerate([("Q", 1), ("R", 1), ("R", 2), ("B", 1), ("B", 2), ("N", 1), ("P", 1)]):
        if hidden[t] >= n:
            x[FACTS + 5 + k] = 1
    return x.reshape(N_PLANES, 8, 8)


def encode(obs: dict, last_seen: dict, own_moves: list) -> np.ndarray:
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
