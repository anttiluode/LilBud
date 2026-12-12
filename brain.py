"""One shared frozen network, independent per-animal states."""

from contextlib import ExitStack
from habitat import GOALS, SIDES
import random

MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
TARGETS = ((17, 0), (19, 6), (22, 8), (22, 9), (17, 1))


class Mind:
    def __init__(self):
        self.outcomes = []
        self.reset()

    def reset(self):
        self.cue = ""
        self.state = None
        self.actions = []

    def remember(self, v, mode):
        if v.task == 1 and v.cue and mode != "off":
            self.cue = v.cue
        if mode == "off":
            return ""
        if v.task == 1:
            return self.cue if mode == "text" else ""
        if v.task == 3:
            return ", ".join(self.outcomes[-4:])
        return ", ".join(self.actions[-8:])


def demo(v, m, mode, seed, ep):
    """Scripted instrument check. Never claims to model a head intervention."""
    mem = m.remember(v, mode)
    rng = random.Random(seed * 997 + ep)
    if len(v.options) == 1:
        a = "forward"
    elif v.task == 0:
        a = v.side if v.item == "apple" else SIDES[1 - SIDES.index(v.side)]
    elif v.task in (1, 3):
        color = mem if v.task == 1 else ""
        if v.task == 3 and mem:
            color, result = m.outcomes[-1].split()
            if result == "failed":
                color = "red" if color == "blue" else "blue"
        if not color:
            color = rng.choice(("red", "blue"))
        a = "left" if v.scene.startswith("Left: " + color) else "right"
    elif v.task == 2:
        a = list("lfffrffffrfff")[len(m.actions)]
        a = dict(l="left", r="right", f="forward")[a]
    else:
        side = "left" if "Left: path, path, key" in v.scene else "right"
        if len(m.actions) == 1:
            m.cue = side
        turn = m.cue or "left"
        a = [
            "forward",
            turn,
            *["forward"] * 3,
            "interact",
            turn,
            turn,
            *["forward"] * 3,
            turn,
            *["forward"] * 3,
            "interact",
        ][len(m.actions)]
    return dict(action=a, thought="Scripted demonstration", memory=mem)


class Brain:
    def __init__(self, model=None, tok=None):
        import torch

        self.t = torch
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = (
                (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
                if dev == "cuda"
                else torch.float32
            )
            print(MODEL, REV, dev, dtype, flush=True)
            tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL, revision=REV, dtype=dtype, attn_implementation="eager"
            ).to(dev)
        self.model = model.eval().requires_grad_(False)
        self.tok = tok
        self.labels = {}

    def ids(self, prompt, prefix=""):
        tokens = self.tok.apply_chat_template(
            [dict(role="user", content=prompt)],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.t.tensor(
            [tokens + self.tok.encode(prefix, add_special_tokens=False)],
            device=self.model.device,
        )

    def has_interact(self):
        self.label("interact")
        return "interact" in self.labels

    def label(self, w):
        if w not in self.labels:
            ids = []
            for text in (w, w.capitalize(), " " + w, " " + w.capitalize()):
                seq = self.tok.encode(text, add_special_tokens=False)
                if len(seq) == 1 and self.tok.decode(seq) == text:
                    ids.append(seq[0])
            if not ids and w == "interact":
                return self.label("use")
            if not ids:
                raise ValueError("No single token for " + w)
            self.labels[w] = sorted(set(ids))
        return self.labels[w]

    def read(self, x, options, edit="intact", push=None):
        torch = self.t
        layers = self.model.model.layers
        activity = {}
        capture = {}

        def residual(module, args, y):
            capture["raw"] = y[0, -1].float().clone()
            if push is not None:
                z = y.clone()
                z[0, -1] = (capture["raw"] + push).to(y.dtype)
                return z

        def hook(i, h):
            def intervene(module, args):
                z = args[0]
                width = z.shape[-1] // self.model.config.num_attention_heads
                sl = slice(h * width, (h + 1) * width)
                key = f"{i}.{h}"
                activity[key] = z[0, -1, sl].float().norm()
                if edit == key or (edit == "both" and (i, h) in ((17, 0), (22, 8))):
                    z = z.clone()
                    z[0, -1, sl] = 0
                    return (z,)

            return intervene

        with torch.inference_mode(), ExitStack() as stack:
            stack.callback(layers[15].register_forward_hook(residual).remove)
            for i, h in TARGETS:
                stack.callback(
                    layers[i]
                    .self_attn.o_proj.register_forward_pre_hook(hook(i, h))
                    .remove
                )
            out = self.model.model(input_ids=x, use_cache=False).last_hidden_state[
                :, -1
            ]
            logits = self.model.lm_head(out)[0].float()
            scores = {
                w: torch.logsumexp(logits[self.label(w)], 0).item() for w in options
            }
            top = self.tok.decode([int(logits.argmax())])
            return (
                dict(
                    action=max(scores, key=scores.get),
                    scores=scores,
                    top=top,
                    heads={k: float(v) for k, v in activity.items()},
                ),
                capture["raw"],
            )

    def decide(self, v, m, mode, edit, policy, think, seed, ep):
        mem = m.remember(v, mode)
        prompt = f'{GOALS[v.task]}\n{v.scene}\nLast result: {v.feedback or "none"}. Memory: {mem or "none"}.'
        thought = ""
        if think and len(v.options) > 1:
            x = self.ids(prompt + " Give a very short plan.")
            with self.t.inference_mode():
                out = self.model.generate(
                    x,
                    attention_mask=self.t.ones_like(x),
                    max_new_tokens=18,
                    do_sample=False,
                    pad_token_id=self.tok.eos_token_id,
                )
            thought = self.tok.decode(
                out[0, x.shape[1] :], skip_special_tokens=True
            ).strip()
            prompt += "\nPlan: " + thought
        mode_result = None
        prefix = ""
        if policy == "switch" and v.task == 0:
            mode_result, _ = self.read(
                self.ids(prompt + " Choose approach or avoid. One word."),
                ("approach", "avoid"),
            )
            word = "toward" if mode_result["action"] == "approach" else "to"
            prompt = f"{v.scene} Which way must I turn to face the {v.item}? Explain briefly, then finish with a separate line saying Final: left or Final: right."
            prefix = f"To face the {v.item}, I must turn {word} the"
        else:
            labels = [
                ("use" if opt == "interact" and not self.has_interact() else opt)
                for opt in v.options
            ]
            prompt += (
                "\nChoose one action from " + ", ".join(labels) + ". Output one word."
            )
        vector = v.task == 1 and mode in ("slow", "latched", "shuffled")
        if vector:
            # Shuffled control samples a cue independently of the real one.
            color = (
                random.Random(seed * 991 + ep).choice(("red", "blue"))
                if mode == "shuffled"
                else v.cue
            )

            def encode(c):
                return self.read(self.ids(f"Remember this flower: {c}."), SIDES)[1]

            if v.cue:
                m.state = encode(color) - encode("unknown")
            elif len(v.options) == 1 and mode != "latched":
                # Blend in the current corridor representation relative to the same neutral anchor.
                m.state = 0.85 * m.state + 0.15 * (encode(v.scene) - encode("unknown"))
        push = m.state if vector and len(v.options) > 1 else None
        result, raw = self.read(self.ids(prompt, prefix), v.options, edit, push)
        result.update(
            memory=mem,
            thought=thought,
            prompt=prompt,
            prefix=prefix,
            mode_vote=mode_result,
            field_norm=float(m.state.norm()) if vector and m.state is not None else 0.0,
        )
        return result
