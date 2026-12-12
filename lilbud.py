"""LilBud | python lilbud.py [--demo] [--headless --episodes 40]"""

import argparse
from datetime import datetime
import json
from pathlib import Path
from dataclasses import asdict
from habitat import World, TASKS, HEADS, MEMORIES
from brain import Brain, Mind, demo, MODEL, REV


class Run:
    def __init__(self, args, brain, log):
        self.args, self.brain, self.log = args, brain, log
        self.restart()

    def restart(self):
        self.task = self.args.task - 1
        self.ep = 0
        self.minds = [Mind(), Mind()]
        self.history = [[], []]
        self.log.write(
            json.dumps(
                dict(
                    event="start",
                    config=vars(self.args),
                    model=MODEL if self.brain else "script",
                    revision=REV if self.brain else None,
                )
            )
            + "\n"
        )
        self.begin()

    def begin(self):
        self.worlds = [World(self.task, self.args.seed, self.ep) for _ in range(2)]
        self.last = [{}, {}]
        for m in self.minds:
            m.reset()

    def advance(self):
        if all(w.done for w in self.worlds):
            self.ep += 1
            self.begin()
        for i, (w, m) in enumerate(zip(self.worlds, self.minds)):
            if w.done:
                continue
            v = w.observe()
            mode = self.args.memory if i else self.args.base_memory
            edit = self.args.edit if i else "intact"
            if self.brain:
                result = self.brain.decide(
                    v,
                    m,
                    mode,
                    edit,
                    self.args.policy,
                    self.args.think,
                    self.args.seed,
                    self.ep,
                    raw=self.args.raw,
                )
            else:
                result = demo(v, m, mode, self.args.seed, self.ep)
            a = result["action"]
            w.act(a)
            m.actions.append(a)
            if w.done:
                self.history[i].append(int(w.win))
                if self.task == 3:
                    m.outcomes.append(w.note)
            self.last[i] = dict(result, view=v.scene)
            self.log.write(
                json.dumps(
                    dict(
                        event="step",
                        animal="AB"[i],
                        task=self.task + 1,
                        episode=self.ep,
                        step=w.steps,
                        observation=asdict(v),
                        decision=result,
                        position=w.pos,
                        heading=w.heading,
                        outcome=w.note,
                        done=w.done,
                        success=w.win,
                    )
                )
                + "\n"
            )
        self.log.flush()

    def summary(self):
        a, b = self.history
        n = min(len(a), len(b))
        summary = dict(
            task=TASKS[self.task],
            pairs=n,
            A=sum(a[:n]),
            B=sum(b[:n]),
            A_only=sum(x > y for x, y in zip(a, b)),
            B_only=sum(y > x for x, y in zip(a, b)),
        )
        if self.task in (0, 1):
            summary["complete_quartets"] = [
                sum(all(h[j : j + 4]) for j in range(0, n - 3, 4)) for h in (a, b)
            ]
        if self.task == 3:
            summary["blocks_of_20"] = [
                [sum(h[j : j + 20]) for j in range(0, n, 20)] for h in (a, b)
            ]
        return summary


def main():
    p = argparse.ArgumentParser(description="LilBud paired habitat")
    p.add_argument("--demo", action="store_true", help="scripted preview without Qwen")
    p.add_argument("--headless", action="store_true")
    p.add_argument(
        "--episodes", type=int, default=40, help="paired trials in headless mode"
    )
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--task", type=int, choices=range(1, 6), default=1)
    p.add_argument("--edit", choices=HEADS, default="22.8")
    p.add_argument("--base-memory", choices=MEMORIES, default="text")
    p.add_argument("--memory", choices=MEMORIES, default="text")
    p.add_argument("--policy", choices=["direct", "switch"], default="direct")
    p.add_argument(
        "--raw",
        action="store_true",
        help="replay original prompts and unrestricted action scoring",
    )
    p.add_argument("--think", action="store_true")
    args = p.parse_args()
    if args.episodes < 1:
        p.error("episodes must be positive")
    if args.demo and (
        args.base_memory not in MEMORIES[:2] or args.memory not in MEMORIES[:2]
    ):
        p.error("Vector memory requires Qwen")
    brain = None if args.demo else Brain()
    directory = Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory.mkdir(parents=True)
    print("Saving to", directory, flush=True)
    with (directory / "steps.jsonl").open("w", encoding="utf8") as log:
        run = Run(args, brain, log)
        if args.headless:
            while min(map(len, run.history)) < args.episodes:
                run.advance()
                if all(w.done for w in run.worlds):
                    print(run.summary(), flush=True)
        else:
            from garden import show

            show(run)
        (directory / "summary.json").write_text(
            json.dumps(run.summary(), indent=2), encoding="utf8"
        )


if __name__ == "__main__":
    main()
