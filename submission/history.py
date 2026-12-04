"""The course's memory (fow.memory.Memory), plus the agent's own last few moves, and how long ago
each square was in view and each remembered piece was seen (for features.py planes 29-33).

The observation's "last_move" is the move this side played on its previous turn, so the
history is built only from the agent's own observations.
"""
from fow.memory import Memory

N_MOVES_KEPT = 3


class HistoryMemory(Memory):
    def __init__(self) -> None:
        super().__init__()
        self.own_moves: list[str] = []   # most recent first, at most N_MOVES_KEPT
        self.turn = 0                    # own turns seen so far
        self.seen_turn: dict[str, int] = {}    # square -> own turn when it was last in view
        self.piece_age: dict[str, int] = {}    # remembered square -> own turns since that piece was seen

    def update(self, obs: dict) -> None:
        super().update(obs)
        mv = obs.get("last_move")
        if mv is not None:
            self.own_moves = [mv] + self.own_moves[:N_MOVES_KEPT - 1]
        for s in obs["visible"]:
            self.seen_turn[s] = self.turn
        self.piece_age = {s: 0 if s in obs["enemy"] else self.piece_age.get(s, 0) + 1 for s in self.last_seen}
        self.turn += 1
