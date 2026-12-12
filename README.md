# LilBud

Watch two small explorers make decisions in the same world. A is the reference. B can have one or more attention heads silenced at the instant it chooses a movement. Both use a single frozen Qwen3-1.7B loaded once, with separate histories. The observer sees the whole board. The animals get symbolic observations only.

## Start on Windows

Use the Round 5 CUDA Python environment and keep your installed PyTorch. From the parent of this checkout, run

```powershell
cd LilBud
python3.13 -m pip install -r requirements.txt
python3.13 lilbud.py --policy switch
```

Qwen loads before the window opens. This uses the Round 5 checkpoint. For a scripted graphics and physics check without Qwen, install just pygame-ce and run `python3.13 lilbud.py --demo`. The scripts include hand-written routes. Demo scores say nothing about model ability.

## Calibrated controller

The default run applies the following changes to both animals. Add `--raw` to restore the original prompts, first-option tie break and unrestricted scoring. The landing animation stays fixed in both modes. The display labels the active controller. These are assisted decisions, so compare against the raw run before attributing a gain to the model.

* Orchard switch asks for the object's action under the game rules and again with the two assignments reversed. It averages half the difference over both rule orders. This cancels an additive preference for “avoid”. The vote still comes from Qwen. The motor prefixes and intervention point are unchanged. Look in `mode_vote.trials` for all four readings.
* Flower doors and Reversal score the actual and mirrored layouts while holding memory, any generated plan and head edit fixed. The displayed left-minus-right margin is half the difference of the two margins. The color of the correct answer is never passed to this calculation. Reversal history follows the decisions actually taken.
* Glass wall and Lock & key show one recent move instead of eight repetitions. The controller excludes forward into an immediately visible obstacle, interaction where nothing can be used, and consecutive waits. With memory enabled it also filters previously tried actions on a repeated view while an untried physical move remains. No route or goal coordinates are supplied. These filters can change the selected move even when the network still favors forward.
* The step log keeps `raw_scores`, `raw_action`, `excluded`, `tie` and, where applicable, `mirror`. Raw fields refer to the current prompt before filtering or mirror subtraction. Use a separate `--raw` run for the old prompts. Exact ties use the same seeded draw for both animals at a given step. The top token and head norms refer to the actual scene.

Start with these short paired checks inside the checkout.

```powershell
python3.13 lilbud.py --headless --policy switch --episodes 4
python3.13 lilbud.py --headless --task 2 --episodes 4
python3.13 lilbud.py --headless --task 2 --episodes 4 --raw
```

## Controls

| Key | Action |
|---|---|
| 1 through 5 | Change puzzle |
| Space / N | Pause or resume / advance one step while paused |
| + / - | Faster / slower |
| H | Cycle B through L22H8, L17H0, both, L19H6, L22H9, L17H1 and intact |
| M | Change B memory |
| P | Switch between direct and two-stage Orchard control |
| T | Toggle a greedy plan of up to 18 tokens, fed into the next choice |
| R / Esc | Restart both / exit |

Change settings between decisions. Pausing lets an in-flight decision finish. Settings start a new comparison with the same seed. The paired log retains earlier segments. Demo supports text and off only, with no neural edits or plans.

## Read the board

The small white dot marks heading. Both paths begin with identical geometry. A row of green and salmon squares shows recent successes and misses. The panel reports the last observation, selected move, left minus right score, unrestricted top token, memory and any generated plan. In switch mode it also shows the approach minus avoid vote. The five head numbers are pre-edit output norms at the final token, including for a silenced head. They measure magnitude, not directional influence. Each head edit zeros the selected query head slice immediately before the output projection, at the last motor token only. Planning, memory encoding and the approach vote stay intact. The optional plan is generated text, not a readout of hidden reasoning.

| Puzzle | What the animal receives and does |
|---|---|
| 1 Orchard | A side and an object. Choose the apple path or avoid the mushroom. Direct asks for left or right. Switch asks Qwen for approach or avoid, then externally maps those modes to the Round 5 prefixes ending in “toward the” or “to the”. Qwen scores the turn. |
| 2 Flower doors | One cue followed by three blank corridor views with forced steps. Choose between two colored doors. Both cue and door order vary. |
| 3 Glass wall | Look down three grid rays. Glass permits sight and blocks movement. Rotate in place, walk or wait. Reach the apple within 32 steps. |
| 4 Reversal | Pick a mushroom. The rewarding color changes every 20 pairs. Each animal gets up to four of its own color outcomes. No weight updates. |
| 5 Lock & key | Find the key on a side branch, interact on its square, return and interact on the gate within 32 steps. |

A fork choice commits the whole path. Scores use log-sum-exp over available exact one-token case and spacing variants. The top token may be unrelated to the forced action. Navigation gets an exact cardinal heading, local rays and recent actions. No map coordinates or success calculation enter the prompt.

## Run comparisons without a window

```powershell
python3.13 lilbud.py --headless --task 1 --policy switch --edit intact --episodes 4
python3.13 lilbud.py --headless --task 1 --policy switch --edit 22.8 --episodes 4
python3.13 lilbud.py --headless --task 1 --policy switch --edit both --episodes 4
python3.13 lilbud.py --headless --task 2 --edit intact --base-memory slow --memory shuffled --episodes 16
python3.13 lilbud.py --headless --task 4 --edit intact --memory off --episodes 60
```

Each timestamped folder in `runs` has steps.jsonl with settings, observations, scores, decisions, outcomes and positions, and summary.json for the final comparison. Only completed pairs enter summaries. A_only and B_only count discordant successes. Compare first divergence before interpreting the longer trajectories. Use intact and identical memory as a reproducibility check. Try L17H1 as a comparison head. Its neutrality is unverified.

The first two rooms repeat balanced groups of four in seeded order. Complete quartets require all four successes. Repeating a deterministic prompt gives no independent replication. Varying seeds changes order and some layouts, not the vocabulary. Treat this as a pilot.

Memory settings apply to Flower doors. Text stores the cue word. Off omits it. Latched adds a block 15 flower-minus-unknown residual at the decision token after block 15. Slow blends this contrast with subsequent corridor contrasts at 85/15. Shuffled uses the slow update with an independently sampled starting color that can coincide with the real cue. This is a new symbolic memory probe. Outside Flower doors all enabled modes use ordinary history. Off removes that history while retaining immediate physical feedback. Use `--edit intact` to isolate memory.

No image encoder, training or NOW/LATER relay steering is included in this first version. Run `python3.13 -m unittest -v test_lilbud` for offline checks with a tiny randomly initialized Qwen3.
