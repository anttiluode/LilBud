import os, unittest, io
from types import SimpleNamespace
from lilbud import Run
from habitat import World, View, HEADS, MEMORIES
from brain import Brain, Mind


def trial(task, brain=None):
    a = SimpleNamespace(
        seed=17,
        task=task,
        edit="22.8",
        memory="text",
        base_memory="text",
        policy="direct",
        think=False,
        raw=False,
        demo=brain is None,
    )
    return Run(a, brain, io.StringIO())


class Tests(unittest.TestCase):
    def test_worlds(self):
        for task in range(1, 6):
            run = trial(task)
            while len(run.history[0]) < 40:
                run.advance()
            self.assertEqual(run.history[0], run.history[1])
            self.assertGreaterEqual(sum(run.history[0]), 38)

    def test_hidden(self):
        for seed in range(10):
            worlds = [World(1, seed, i) for i in range(4)]
            for w in worlds:
                for _ in range(4):
                    w.act("forward")
            self.assertEqual(len(set(w.observe() for w in worlds)), 2)
            self.assertEqual(len(set((w.cue, w.observe()) for w in worlds)), 4)

    def test_glass(self):
        w = World(2, 7, 0)
        w.act("forward")
        w.act("forward")
        self.assertEqual(w.pos, (5, 5))

    def test_draw(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        import garden as g

        g.pg.font.init()
        s = g.pg.Surface((g.W, g.H))
        for t in range(1, 6):
            run = trial(t)
            g.draw(s, run)
            run.advance()
            g.draw(s, run)
            if t == 1:
                self.assertEqual(run.worlds[0].done, True)

    def test_door_bias(self):
        # Recorded margins, rounded. Both raw layouts strongly favor left.
        class Playback(Brain):
            def __init__(self):
                pass

            def ids(self, prompt, prefix=""):
                return prompt

            def read(self, x, options, edit, push):
                a, b = (6.328, 3.635) if "Memory: red." in x else (3.412, 7.624)
                score = a if "Left: red" in x else b
                return dict(scores=dict(left=score, right=0), action="left"), None

        for ep in range(4):
            w = World(1, 17, ep)
            m = Mind()
            for _ in range(4):
                m.remember(w.observe(), "text")
                w.act("forward")
            r = Playback().decide(
                w.observe(), m, "text", "intact", "direct", False, 17, ep
            )
            self.assertEqual(r["raw_action"], "left")
            w.act(r["action"])
            self.assertTrue(w.win)

    def test_vote_counterbalances_rules(self):
        class Biased(Brain):
            def __init__(self):
                pass

            def ids(self, prompt, prefix=""):
                return prompt, prefix

            def read(self, x, options, *args):
                prompt, prefix = x
                if options[0] == "approach":
                    score = 2 if prefix + " approach" in prompt else -2
                    return (
                        dict(scores=dict(approach=score, avoid=18), action="avoid"),
                        None,
                    )
                return dict(scores=dict(left=1, right=0), action="left"), None

        for ep in range(4):
            v = World(0, 17, ep).observe()

            def decision(raw):
                return Biased().decide(
                    v, Mind(), "text", "intact", "switch", False, 17, ep, raw
                )

            r = decision(False)
            self.assertEqual("toward" in r["prefix"], v.item == "apple")
            self.assertEqual(len(r["mode_vote"]["trials"]), 4)
            self.assertEqual(decision(True)["mode_vote"]["action"], "avoid")

    def test_obstacle_and_interaction_filters(self):
        from brain import navigation_filter

        m = Mind()
        w = World(2, 17, 0)
        w.act("forward")
        v = w.observe()
        self.assertIn("forward", navigation_filter(v, m, "text"))
        m.tried[v.scene] = {"left"}
        self.assertIn("left", navigation_filter(v, m, "text"))
        self.assertNotIn("left", navigation_filter(v, m, "off"))
        w = World(4, 17, 0)
        self.assertIn("interact", w.observe().unavailable)
        for a in ("forward", w.side, "forward", "forward", "forward"):
            w.act(a)
        self.assertNotIn("interact", w.observe().unavailable)
        w.act("interact")
        self.assertTrue(w.key)
        m.actions = ["forward"] * 8
        self.assertEqual(m.remember(v, "text").count("forward"), 1)

    def test_hooks(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.set_num_threads(1)
        torch.manual_seed(3)

        class Tokens:
            words = [
                "left",
                "right",
                "turn",
                "interact",
                "avoid",
                "approach",
                "wait",
                "forward",
            ]
            eos_token_id = 1

            def decode(self, ids, **kw):
                return self.words[int(ids[0]) % 8]

            def encode(self, text, **kw):
                return (
                    [self.words.index(text)]
                    if text in self.words
                    else [8, 9, 10 + sum(map(ord, text)) % 10]
                )

            def apply_chat_template(self, rows, **kw):
                return self.encode(rows[0]["content"])

        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=32,
                hidden_size=64,
                num_hidden_layers=24,
                num_attention_heads=16,
                num_key_value_heads=4,
                intermediate_size=80,
                head_dim=4,
            )
        )
        b = Brain(model, Tokens())
        x = b.ids("one")
        clean = b.read(x, ("left", "right"))[0]
        for edit in HEADS[1:]:
            self.assertNotEqual(
                clean["scores"], b.read(x, ("left", "right"), edit)[0]["scores"]
            )
            self.assertEqual(clean, b.read(x, ("left", "right"))[0])
        for mode in MEMORIES:
            run = trial(2, b)
            run.args.memory = mode
            for _ in range(5):
                run.advance()
            self.assertTrue(run.worlds[1].done)
        run = trial(1, b)
        run.args.policy = "switch"
        run.advance()
        self.assertTrue(run.last[0]["mode_vote"])
        for t in (3, 4, 5):
            trial(t, b).advance()


if __name__ == "__main__":
    unittest.main()
