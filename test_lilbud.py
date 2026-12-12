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
