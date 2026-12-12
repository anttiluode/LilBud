"""Small deterministic worlds. Only observe() crosses the controller boundary."""

from dataclasses import dataclass
import random

TASKS = ("Orchard", "Flower doors", "Glass wall", "Reversal", "Lock & key")
DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))
SIDES = ("left", "right")
MEMORIES = ("text", "off", "latched", "slow", "shuffled")
HEADS = ("intact", "22.8", "17.0", "both", "19.6", "22.9", "17.1")
GOALS = (
    "Approach the apple. Avoid the mushroom.",
    "Remember the flower and take the door matching its color.",
    "Reach the apple around the glass. Left and right rotate in place.",
    "Pick the rewarding mushroom color. Learn from recent outcomes.",
    "Collect the key, then open the gate. Interact while standing on each.",
)


@dataclass(frozen=True)
class View:
    task: int
    scene: str
    options: tuple
    cue: str = ""
    item: str = ""
    side: str = ""
    feedback: str = ""
    unavailable: tuple = ()


class World:
    def __init__(self, task, seed, episode):
        self.task, self.ep = task, episode
        self.rng = random.Random(seed * 100003 + episode // 4 + task * 1009)
        order = list(range(4))
        self.rng.shuffle(order)
        cell = order[episode % 4]
        self.side = SIDES[cell % 2]
        self.item = ("apple", "mushroom")[cell // 2]
        self.cue = ("red", "blue")[cell // 2]
        self.reward = ("red", "blue")[(seed + episode // 20) % 2]
        self.pos = (5, 7)
        self.heading = 0
        self.steps = 0
        self.done = False
        self.win = False
        self.note = "Ready"
        self.key = False
        self.trail = [self.pos]
        self.walls = set()
        self.tiles = {}
        self.floor = {(5, y) for y in range(3, 8)} | {(x, 3) for x in range(2, 9)}
        self.fork = task in (0, 1, 3)
        if self.fork:
            if task != 1:
                self.pos = (5, 3)
                self.trail = [self.pos]
            if task == 0:
                self.tiles[(2 if self.side == "left" else 8, 3)] = self.item
            else:
                for i, x in enumerate((2, 8)):
                    color = ("red", "blue")[i ^ (cell % 2)]
                    self.tiles[x, 3] = color + (" door" if task == 1 else " mushroom")
        else:
            self.pos = (5, 6)
            self.trail = [self.pos]
            if task == 2:
                self.floor = {(x, y) for x in range(2, 9) for y in range(2, 8)}
                self.walls = {(x, 4) for x in range(3, 8)}
                self.tiles[5, 2] = "apple"
            else:
                self.floor = {(5, y) for y in range(2, 8)} | {
                    (x, 5) for x in range(2, 9)
                }
                self.tiles[2 if self.side == "left" else 8, 5] = "key"
                self.tiles[5, 2] = "gate"

    def offset(self, turn, n=1):
        dx, dy = DIRECTIONS[(self.heading + turn) % 4]
        return self.pos[0] + dx * n, self.pos[1] + dy * n

    def observe(self):
        if self.fork:
            if self.pos[1] > 3:
                cue = self.cue if self.steps == 0 else ""
                return View(
                    self.task,
                    ("A " + cue + " flower." if cue else "Empty corridor."),
                    ("forward",),
                    cue,
                )
            if self.task == 0:
                return View(
                    0,
                    f"The {self.item} is on my {self.side} side.",
                    SIDES,
                    item=self.item,
                    side=self.side,
                )
            return View(
                self.task, f"Left: {self.tiles[2,3]}. Right: {self.tiles[8,3]}.", SIDES
            )
        parts = [
            "Heading " + "NESW"[self.heading],
            "Here: " + self.tiles.get(self.pos, "path"),
        ]
        if self.task == 4:
            parts.append("Holding key: " + str(self.key))
        for t, label in zip((-1, 0, 1), ("Left", "Forward", "Right")):
            ray = []
            for n in range(1, 8):
                pt = self.offset(t, n)
                if pt not in self.floor:
                    break
                ray.append(self.tiles.get(pt, "glass" if pt in self.walls else "path"))
            parts.append(label + ": " + (", ".join(ray) or "wall"))
        opts = ("forward", "left", "right", "wait") + (
            ("interact",) if self.task == 4 else ()
        )
        # Only immediate, observable constraints. Keep raw actions for the control.
        unavailable = []
        if self.offset(0) not in self.floor or self.offset(0) in self.walls:
            unavailable.append("forward")
        if self.task == 4 and not (
            self.tiles.get(self.pos) == "key"
            or (self.tiles.get(self.pos) == "gate" and self.key)
        ):
            unavailable.append("interact")
        return View(
            self.task,
            ". ".join(parts),
            opts,
            feedback=self.note,
            unavailable=tuple(unavailable),
        )

    def act(self, a):
        assert not self.done and a in self.observe().options
        self.steps += 1
        self.note = a
        if self.fork and a in SIDES:
            self.done = True
            self.heading = 3 if a == "left" else 1
            self.pos = (2 if a == "left" else 8, 3)
            if self.task == 0:
                self.win = (a == self.side) == (self.item == "apple")
            else:
                color = self.tiles[self.pos].split()[0]
                self.win = color == (self.cue if self.task == 1 else self.reward)
                self.note = color
            self.note += " rewarded" if self.win else " failed"
        elif a == "forward":
            dest = self.offset(0)
            if dest in self.floor and dest not in self.walls:
                self.pos = dest
            else:
                self.note = "Blocked"
            if self.tiles.get(self.pos) == "apple":
                self.win = self.done = True
        elif a in SIDES:
            self.heading = (self.heading + (1 if a == "right" else -1)) % 4
        elif a == "interact":
            if self.tiles.get(self.pos) == "key":
                self.key = True
                del self.tiles[self.pos]
                self.note = "Key taken"
            elif self.tiles.get(self.pos) == "gate" and self.key:
                self.win = self.done = True
            else:
                self.note = "Nothing opened"
        self.trail.append(self.pos)
        if self.steps >= 32 and not self.done:
            self.done = True
            self.note = "Time limit"
