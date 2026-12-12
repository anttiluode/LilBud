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
        self.tried = {}

    def remember(self, v, mode, raw=False):
        if v.task == 1 and v.cue and mode != "off":
            self.cue = v.cue
        if mode == "off":
            return ""
        if v.task == 1:
            return self.cue if mode == "text" else ""
        if v.task == 3:
            return ", ".join(self.outcomes[-4:])
        if raw:
            return ", ".join(self.actions[-8:])
        return "Last move: " + self.actions[-1] if self.actions else ""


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


LEGACY_GOAL = "Take the path with the apple or the path away from the mushroom."


def choose(result, rng, excluded=()):
    scores = result["scores"]
    available = [a for a in scores if a not in excluded]
    best = max(scores[a] for a in available)
    ties = [a for a in available if scores[a] == best]
    result.update(action=rng.choice(ties), tie=len(ties) > 1, excluded=list(excluded))


def contrast(actual, control, options):
    # A constant answer preference cancels. Scores retain half the paired margin.
    return {a: (actual[a] - control[a]) / 2 for a in options}


def mirrored(scene):
    left, right = scene.removeprefix("Left: ").removesuffix(".").split(". Right: ")
    return f"Left: {right}. Right: {left}."


def navigation_filter(v, m, mode):
    excluded = list(v.unavailable)
    if v.feedback == "wait":
        excluded.append("wait")
    if mode != "off":
        tried = m.tried.get(v.scene, set())
        # On revisiting the identical view, try an unused physical move before repeating.
        if any(a not in tried and a not in excluded and a != "wait" for a in v.options):
            excluded.extend(a for a in v.options if a in tried and a not in excluded)
    return excluded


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

    def vote(self, v, thought, rng):
        # Same noun in the query, rule binding reversed in the control. Cross
        # both noun orders so the nearer rule cannot determine the choice.
        options = ("approach", "avoid")
        trials = []
        for order in (("apple", "mushroom"), ("mushroom", "apple")):
            for reverse in (False, True):
                rules = dict(
                    zip(("apple", "mushroom"), options[::-1] if reverse else options)
                )
                table = "\n".join(f"{noun}: {rules[noun]}" for noun in order)
                prompt = f"Use this game rule to name the action for the object.\n{table}\n{v.scene}"
                if thought:
                    prompt += "\nPlan: " + thought
                prefix = v.item + ":"
                result, _ = self.read(self.ids(prompt, prefix), options)
                trials.append(
                    dict(result, prompt=prompt, prefix=prefix, reverse=reverse)
                )
        scores = {
            a: sum((-1 if r["reverse"] else 1) * r["scores"][a] for r in trials) / 4
            for a in options
        }
        vote = dict(scores=scores, trials=trials)
        choose(vote, rng)
        return vote

    def decide(self, v, m, mode, edit, policy, think, seed, ep, raw=False):
        mem = m.remember(v, mode, raw)
        rng = random.Random(f"{seed}/{ep}/{len(m.actions)}")
        goal = LEGACY_GOAL if raw and v.task == 0 else GOALS[v.task]
        prompt = f'{goal}\n{v.scene}\nLast result: {v.feedback or "none"}. Memory: {mem or "none"}.'
        if not raw and v.task == 0:
            prompt = f"{goal}\n{v.scene}"
        if not raw and v.task in (2, 4):
            prompt = f"{goal}\n{v.scene}\nPrevious result: {v.feedback}."
            if mem and v.feedback != m.actions[-1]:
                prompt += " " + mem + "."
            if v.unavailable:
                prompt += " Unavailable: " + ", ".join(v.unavailable) + "."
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
            if raw:
                mode_result, _ = self.read(
                    self.ids(prompt + " Choose approach or avoid. One word."),
                    ("approach", "avoid"),
                )
            else:
                mode_result = self.vote(v, thought, rng)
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
        result, _ = self.read(self.ids(prompt, prefix), v.options, edit, push)
        result["raw_scores"] = result["scores"].copy()
        result["raw_action"] = result["action"]
        if not raw:
            excluded = []
            if v.task in (1, 3) and v.options == SIDES:
                swapped = prompt.replace(v.scene, mirrored(v.scene), 1)
                other, _ = self.read(self.ids(swapped, prefix), v.options, edit, push)
                result["mirror"] = dict(other, prompt=swapped)
                result["scores"] = contrast(
                    result["scores"], other["scores"], v.options
                )
            elif v.task in (2, 4):
                excluded = navigation_filter(v, m, mode)
            choose(result, rng, excluded)
            if v.task in (2, 4) and mode != "off":
                m.tried.setdefault(v.scene, set()).add(result["action"])
        result.update(
            memory=mem,
            thought=thought,
            prompt=prompt,
            prefix=prefix,
            mode_vote=mode_result,
            field_norm=float(m.state.norm()) if vector and m.state is not None else 0.0,
        )
        return result
