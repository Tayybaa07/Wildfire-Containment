# Game window (ui.py)

A Tkinter window to play and demo the project: pick a fire chief (an AI, or you), set the real
wind and the wind the AI believes, and watch the fire spread over a map of grass, shrub and
forest. Run it from the project root:
```
python ui.py
```
Needs Tkinter (included with Python on Windows) and Pillow (installed with matplotlib; `pillow` is
also listed in requirements.txt). Without the `assets/` pictures it still works, using coloured
squares with a letter.

## The map
| Picture | Meaning | Ignition probability (default) |
|---|---|---|
| Light green tile, grass blades | Grass | 0.60 (burns fastest) |
| Mid green tile, bush | Shrub | 0.45 |
| Dark green tile, pine tree | Forest | 0.30 (burns slowest) |
| Flame on dark red | Burning | |
| Grey charred tree | Burnt | |
| Tan tile with an axe | Firebreak | |

## Settings (left panel)
Settings apply when you press **Apply settings, new game**.

| Setting | What it does |
|---|---|
| Fire chief | Who places the firebreaks: NoOp, B0 Random, B1 Nearest, B2 Greedy, MCTS, Exact (3 x 3 and 3 x 4 only) or You (click green cells). |
| Grid size | Rows x columns, from 3 x 3 to 8 x 8. |
| Vegetation | grass, shrub or forest for the whole map, or mixed (a random map of all three). |
| Real wind | The true wind; the fire spreads faster downwind (the way the arrow points). |
| Wind the AI believes | What the AI thinks the wind is. Different from the real wind = a wrong model (Stage 5a). |
| Fire seed | Same seed = the same fire every time. |

**More settings...** (pop-up): map seed (which random mixed map), spread scale the AI believes
(1.0 = correct, 0.7 = underestimates, 1.3 = overestimates), firebreak cost lambda, firebreaks per
turn k, and the MCTS rollouts.

## Buttons
Step (space bar), Play / Pause with a speed slider, Skip turn (only when you are the fire chief),
New fire (next seed). As **You**, click unburnt cells; a cyan outline marks your picks and an
amber outline marks the firebreaks placed last.

## Compare agents (right panel)
Runs every AI on seeds 0 to N-1. If the believed wind or spread differs from the truth, it runs
them again with the correct belief and shows the paired change in return (the Stage 5a
experiment, live). AIs that ignore the model (NoOp, Random, Nearest) show no change.

## How it connects to the project
- `ui.py` is only the window. The game logic is in `wildfire/session.py` (`GameSession`), tested in
  `tests/test_session.py`. A game with seed s plays exactly the episode `run_episode(env, agent, s)`.
- The fire follows the real environment; the AI plans with the believed one.
- No existing file was changed.

## Good demo (5 x 5, mixed, wind E, seed 5)
B2 Greedy saves 22 of 25 cells; NoOp saves only 4. Set "Wind the AI believes" to W and play it again,
or press Run comparison.
