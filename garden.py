"""Observer display. Inference runs on one worker while the window stays responsive."""

import pygame as pg
import math, random, textwrap
from concurrent.futures import ThreadPoolExecutor
from habitat import HEADS, MEMORIES, TASKS, DIRECTIONS, GOALS

INK = "#101d22"
PANEL = "#1a2e33"
WHITE = "#f6f1dc"
DIM = "#a0bfb9"
MINT = "#86ebbc"
GOLD = "#ffcc77"
RED = "#ff887b"
BLUE = "#80bbff"
W, H = 1220, 842


def draw(s, run, paused=False, busy=False, delay=900):
    s.fill(INK)
    ticks = pg.time.get_ticks()

    def box(x, y, w, h, c, r=8):
        pg.draw.rect(s, c, (x, y, w, h), border_radius=r)

    def dot(x, y, r, c):
        pg.draw.circle(s, c, (int(x), int(y)), r)

    def txt(x, y, t, size=19, c=WHITE):
        if size not in fonts:
            fonts[size] = pg.font.Font(None, size)
        s.blit(fonts[size].render(str(t), True, c), (x, y))

    def item(x, y, name):
        color = BLUE if "blue" in name else RED
        if name == "apple":
            dot(x - 4, y, 8, RED)
            dot(x + 4, y, 8, RED)
            dot(x - 6, y - 3, 2, WHITE)
            pg.draw.ellipse(s, MINT, (x, y - 14, 10, 6))
        elif "mushroom" in name:
            box(x - 5, y - 3, 10, 15, WHITE, 4)
            pg.draw.ellipse(s, color, (x - 13, y - 12, 26, 17))
            for a, b in [(-7, -3), (1, -7), (6, -2)]:
                dot(x + a, y + b, 2, WHITE)
        elif name == "key":
            pg.draw.circle(s, GOLD, (x - 6, y), 7, 4)
            box(x, y - 2, 15, 4, GOLD)
            box(x + 9, y, 4, 7, GOLD)
        elif "flower" in name:
            for a, b in [(0, 7), (0, -7), (7, 0), (-7, 0)]:
                dot(x + a, y + b, 6, color)
            dot(x, y, 5, GOLD)
        else:
            box(x - 15, y - 16, 30, 34, INK, 7)
            box(x - 12, y - 13, 24, 31, GOLD if name == "gate" else color, 6)
            dot(x + 6, y + 3, 3, INK)

    txt(30, 18, "LilBud", 43, MINT)
    txt(
        154,
        30,
        "BEHAVIOR LAB    /    "
        + ("SCRIPTED PREVIEW" if run.args.demo else "QWEN3   1.7B"),
        19,
        DIM,
    )
    if not run.args.demo:
        txt(532, 30, "RAW" if run.args.raw else "CALIBRATED", 19, GOLD)
    txt(785, 30, "PAIR  %03d     SEED  %d" % (run.ep + 1, run.args.seed), 20)
    dot(1000, 36, 5, GOLD if paused else MINT)
    txt(
        1015,
        29,
        ("PAUSED" if paused else "THINKING" if busy else "RUNNING") + f"    {delay} ms",
        18,
    )
    for i, name in enumerate(TASKS):
        x = 30 + i * 234
        box(x, 67, 224, 37, MINT if i == run.task else PANEL)
        txt(x + 14, 77, f"{i+1}     {name}", 23, INK if i == run.task else WHITE)
    txt(34, 119, GOALS[run.task], 22)
    for i, w in enumerate(run.worlds):
        x = 30 + 585 * i
        accent = GOLD if i else MINT
        box(x, 153, 575, 591, PANEL, 16)
        tag = (
            "A    /    Intact"
            if not i
            else "B    /    "
            + ("Script" if run.args.demo else "Edit  " + run.args.edit)
        )
        if run.args.demo and not i:
            tag = "A    /    Script"
        txt(x + 18, 169, tag, 26, accent)
        txt(
            x + 219,
            173,
            "Memory   " + (run.args.memory if i else run.args.base_memory),
            19,
            DIM,
        )
        h = run.history[i]
        txt(x + 443, 171, f"{sum(h)} / {len(h)} won", 21)
        box(x + 12, 204, 551, 331, "#203f39", 12)
        rng = random.Random(run.args.seed + run.task)

        def xy(p):
            return x + 287 + (p[0] - 5) * 46, 207 + p[1] * 38

        for _ in range(165):
            dot(
                x + rng.randrange(24, 551),
                rng.randrange(214, 527),
                rng.choice([1, 2]),
                "#366050",
            )
        for j in range(8):
            for k in range(11):
                u, v = xy((k, j))
                if (k, j) in w.floor:
                    box(
                        u - 23,
                        v - 19,
                        46,
                        38,
                        "#567262" if (k + j) % 2 else "#506b5c",
                        3,
                    )
                    for _ in range(4):
                        dot(
                            u + rng.randrange(-17, 17),
                            v + rng.randrange(-14, 14),
                            1,
                            "#78917a",
                        )
                elif j > 0 and (k in (0, 1, 9, 10) or rng.random() < 0.30):
                    dot(u, v + 5, 16, "#18342f")
                    dot(u, v, 16, "#28604b")
                    dot(u - 3, v - 5, 11, "#347557")
                    dot(u - 6, v - 8, 5, "#468464")
        for p in w.walls:
            u, v = xy(p)
            box(u - 23, v - 10, 46, 20, "#5d999d", 3)
            box(u - 22, v - 8, 44, 4, "#a5e0dc", 2)
        for p in w.trail:
            dot(*xy(p), 4, accent)
        for p, name in w.tiles.items():
            item(*xy(p), name)
        if w.task == 1 and not w.steps:
            item(x + 287, 425, w.cue + " flower")
        if w.task == 0:
            for k in (2, 8):
                if (k, 3) not in w.tiles:
                    pg.draw.circle(s, DIM, xy((k, 3)), 10, 2)
        u, v = xy(w.pos)
        progress = min(
            1.0,
            (ticks - getattr(run, "moved", ticks - 500))
            / max(1, min(450, delay * 0.75)),
        )
        progress = 0.5 - 0.5 * math.cos(math.pi * progress)
        if len(w.trail) > 1:
            old_x, old_y = xy(w.trail[-2])
            u = round(old_x + (u - old_x) * progress)
            v = round(old_y + (v - old_y) * progress)
        bob = 0 if w.done else int(2 * math.sin(ticks / 275))
        pg.draw.ellipse(s, INK, (u - 17, v + 10, 34, 9))
        v += bob
        dot(u - 8, v + 11, 5, accent)
        dot(u + 8, v + 11, 5, accent)
        dot(u, v, 16, accent)
        pg.draw.ellipse(s, INK, (u - 12, v - 6, 24, 15))
        for dx in (-5, 5):
            dot(u + dx, v + 1, 3, WHITE)
        dx, dy = DIRECTIONS[w.heading]
        dot(u + 22 * dx, v + 22 * dy, 3, WHITE)
        txt(x + 24, 215, "NESW"[w.heading] + "   /   " + str(w.steps) + " steps", 18)
        if w.done:
            if w.pos in w.tiles:
                item(u, v - 33, w.tiles[w.pos])
            txt(
                x + 208,
                221,
                ("WIN   " if w.win else "MISS   ") + w.note,
                22,
                MINT if w.win else RED,
            )
        r = run.last[i]
        scene = r.get("view", w.observe().scene)
        for j, line in enumerate(textwrap.wrap(scene, 77)[:2]):
            txt(x + 18, 546 + 17 * j, line, 18)
        txt(x + 18, 586, "MOVE", 17, accent)
        txt(x + 78, 582, r.get("action", "Ready").upper(), 23)
        scores = r.get("scores", {})
        if r.get("tie"):
            txt(x + 145, 586, "TIE", 16, GOLD)
        if r.get("excluded"):
            txt(x + 18, 659, "Filtered: " + ", ".join(r["excluded"]), 16, GOLD)
        if scores:
            txt(
                x + 200,
                584,
                (
                    "L - R   %+.2f" % (scores["left"] - scores["right"])
                    if "left" in scores
                    else "Corridor"
                ),
                20,
            )
            txt(x + 355, 584, "Top   " + repr(r["top"])[:19], 19, DIM)
        txt(
            x + 18,
            613,
            "MEM    "
            + (
                r.get("memory")
                or ("Field %.2f" % r["field_norm"] if r.get("field_norm") else "-")
            )[:62],
            18,
            DIM,
        )
        vote = r.get("mode_vote")
        plan = (r.get("thought") or "No plan") + (
            "  /  " + vote["action"] if vote else ""
        )
        for j, line in enumerate(
            textwrap.wrap(plan, 72)[: 1 if r.get("excluded") else 2]
        ):
            txt(x + 18, 637 + j * 16, line, 18)
        if vote:
            txt(
                x + 316,
                613,
                "Approach - avoid   %+.2f"
                % (vote["scores"]["approach"] - vote["scores"]["avoid"]),
                18,
                accent,
            )
        for j, (key, value) in enumerate(r.get("heads", {}).items()):
            txt(x + 18 + j * 109, 679, key + "  %.2f" % value, 17, accent)
        for j, win in enumerate(h[-39:]):
            box(x + 18 + j * 14, 713, 10, 10, MINT if win else RED, 3)
    txt(
        33,
        761,
        "SPACE   pause      N   step      R   restart      1-5   puzzle      +/-   speed      ESC   exit",
        21,
    )
    txt(
        33,
        797,
        "H   edit B     M   memory B     P   policy  /  "
        + run.args.policy
        + "     T   plan  /  "
        + ("on" if run.args.think else "off"),
        20,
        DIM,
    )
    txt(830, 797, "Settings restart both animals", 19, GOLD)


fonts = {}


def show(run):
    pg.display.init()
    pg.font.init()
    pg.display.set_caption("LilBud  /  Behavior Lab")
    info = pg.display.Info()
    scale = min(1, info.current_w / W, (info.current_h - 80) / H)
    screen = pg.display.set_mode((int(W * scale), int(H * scale)), pg.RESIZABLE)
    canvas = pg.Surface((W, H))
    clock = pg.time.Clock()
    delay = 1050
    due = pg.time.get_ticks() + delay
    paused = step = False
    work = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        while True:
            if work and work.done():
                work.result()
                run.moved = pg.time.get_ticks()
                work = None
                due = pg.time.get_ticks() + delay
            for e in pg.event.get():
                if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                    return
                if e.type != pg.KEYDOWN:
                    continue
                k = e.unicode.lower()
                if k == " ":
                    paused = not paused
                elif k in ("+", "=", "-"):
                    delay = max(100, min(4000, delay + (150 if k == "-" else -150)))
                elif k == "n":
                    paused = step = True
                elif k and k in "12345rhmpt" and not work:
                    a = run.args
                    if k.isdigit():
                        a.task = int(k)
                    if k == "h" and not a.demo:
                        a.edit = HEADS[(HEADS.index(a.edit) + 1) % len(HEADS)]
                    if k == "m":
                        opts = MEMORIES[:2] if a.demo else MEMORIES
                        a.memory = opts[(opts.index(a.memory) + 1) % len(opts)]
                    if k == "p" and not a.demo:
                        a.policy = "switch" if a.policy == "direct" else "direct"
                    if k == "t" and not a.demo:
                        a.think = not a.think
                    run.restart()
                    due = pg.time.get_ticks() + delay
            if not work:
                draw(canvas, run, paused, False, delay)
                if step or (not paused and pg.time.get_ticks() >= due):
                    step = False
                    if all(w.done for w in run.worlds):
                        run.ep += 1
                        run.begin()
                        due = pg.time.get_ticks() + delay
                    else:
                        draw(canvas, run, paused, True, delay)
                        work = pool.submit(run.advance)
            pg.transform.smoothscale(canvas, screen.get_size(), screen)
            pg.display.flip()
            clock.tick(30)
