<p align="center">
  <img src="https://raw.githubusercontent.com/ChinmoyGitPy/PolyGym/main/docs/assets/banner.png" alt="PolyGym: reinforcement learning for The Battle of Polytopia" width="100%">
</p>

<p align="center">
  <a href="https://pypi.org/project/polygym/"><img alt="PyPI" src="https://img.shields.io/pypi/v/polygym?logo=pypi&logoColor=white&color=3775A9"></a>
  <a href="#installation"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://github.com/ChinmoyGitPy/PolyGym/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2ea44f"></a>
  <a href="#how-the-environment-works"><img alt="Gymnasium" src="https://img.shields.io/badge/Gymnasium-PolyGym--v0-0081a5"></a>
  <a href="#4-multi-agent-training-with-pettingzoo"><img alt="PettingZoo" src="https://img.shields.io/badge/PettingZoo-AEC-6f42c1"></a>
  <a href="#performance"><img alt="C++17 engine" src="https://img.shields.io/badge/engine-C%2B%2B17-00599c?logo=cplusplus&logoColor=white"></a>
  <a href="#letting-language-models-play"><img alt="LLM agents" src="https://img.shields.io/badge/LLM%20agents-Claude-d97757?logo=anthropic&logoColor=white"></a>
</p>

<p align="center">
  <b>A headless, deterministic re-implementation of Polytopia's rules for reinforcement-learning research.</b><br>
  Train agents with any Gymnasium or PettingZoo library, play them against the game's own AI, each other or a<br>
  language model, and watch every game in your browser.
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/ChinmoyGitPy/PolyGym/main/docs/assets/gameplay.gif" alt="Four built-in bots play a 30-turn game, shown in PolyGym's replay viewer" width="92%">
  <br>
  <sub>A real game: four built-in bots (hard) on a 14×14 Continents map, played back in the replay viewer.
  <code>python scripts/make_readme_assets.py</code> recreates it.</sub>
</p>

<table>
  <tr>
    <td width="33%" valign="top"><b>🎯 Faithful rules</b><br>Game version 124: combat, movement, fog of war, economy, tech, diplomacy, every victory rule and all 16 tribes. Checked against 2,523 vectors recorded from the game's own code.</td>
    <td width="33%" valign="top"><b>⚡ Fast</b><br>The engine and the AI also run in C++: 40 to 120 times the Python engine's speed, with identical games. About 43,000 steps per second on one core.</td>
    <td width="33%" valign="top"><b>🧩 Standard APIs</b><br>A Gymnasium env for one learner and a PettingZoo AEC env for self-play, with a flat action space and legality mask ready for <code>MaskablePPO</code>.</td>
  </tr>
  <tr>
    <td valign="top"><b>🤖 Real opponents</b><br>The game's built-in AI, ported in full, at four difficulties, plus random and passive baselines. Any trained model can take a seat.</td>
    <td valign="top"><b>🏟️ Arena</b><br>Head-to-head matches, win-rate evaluation and round-robin tournaments, from Python or the command line.</td>
    <td valign="top"><b>💬 LLM agents</b><br>The game as text, so a language model can play: Claude is built in, and any other model plugs in with one function.</td>
  </tr>
  <tr>
    <td valign="top"><b>🎬 Replay viewer</b><br>Any game becomes one self-contained HTML page: a low-poly map, per-player fog, tech trees and score charts.</td>
    <td valign="top"><b>🔁 Reproducible</b><br>One seed fixes the whole game; the same seed and actions give the same game, byte for byte, on either engine.</td>
    <td valign="top"><b>🧪 Tested</b><br>Spec-cited rule tests, whole-game invariants, and the C++ engine checked against Python step by step over 150,000 steps.</td>
  </tr>
</table>

> **This is an unofficial fan project, not developed by Midjiwan AB. All intellectual property rights to The Battle of Polytopia® belong to Midjiwan AB.**
>
> PolyGym is an independent, non-commercial research project. It is not affiliated with or endorsed by
> Midjiwan AB, the developer of _The Battle of Polytopia_. See [Legal](#legal).

---

## Contents

1. [Installation](#installation)
2. [Quickstart](#quickstart)
3. [How the environment works](#how-the-environment-works)
4. [Training your own agent](#training-your-own-agent)
5. [Playing agents against each other](#playing-agents-against-each-other)
6. [Watching games](#watching-games)
7. [Baseline opponents](#baseline-opponents)
8. [Reinforcement-learning baselines](#reinforcement-learning-baselines)
9. [Letting language models play](#letting-language-models-play)
10. [Performance](#performance)
11. [The engine API](#the-engine-api)
12. [How correctness is checked](#how-correctness-is-checked)
13. [Project layout](#project-layout)
14. [Status and limitations](#status-and-limitations)
15. [Development](#development)
16. [Legal](#legal)

---

## Installation

PolyGym needs **Python 3.10 or newer**. Install it from PyPI:

```bash
pip install "polygym[train]"
```

Prebuilt wheels include the C++ engine for Windows (x86-64), macOS (Intel and Apple silicon) and Linux (x86-64
and ARM64). Or work from a clone:

```bash
git clone https://github.com/ChinmoyGitPy/PolyGym.git
cd PolyGym
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS / Linux: source .venv/bin/activate
pip install -e ".[train]"
```

Pick the extras you need:

| Extra | Adds | Use it for |
|---|---|---|
| _(none)_ | `numpy` | the engine, the arena against built-in bots, the replay viewer |
| `rl` | `gymnasium`, `pettingzoo` | the Gymnasium and PettingZoo environments |
| `train` | `rl` + `sb3-contrib` (Stable-Baselines3, PyTorch) | the training examples, loading trained models |
| `llm` | `anthropic` | letting Claude play ([Letting language models play](#letting-language-models-play)) |
| `test` | `pytest`, `psutil` | running the test suite and the sanity check |
| `all` | everything above | development |

Check the install:

```bash
python -c "import polygym, polygym.envs; print(polygym.__version__)"
polygym-arena bot:hard random --games 2 --turns 10
```

Installing also adds two commands: `polygym-arena` (the same as `python -m polygym.arena`) and `polygym-replay`
(the same as `python -m polygym.viz`).

**The C++ engine.** The wheels on PyPI already contain it. Installing from source (a clone, or a platform with no
prebuilt wheel) compiles it when a C++17 compiler is available (Visual Studio Build Tools 2019 or newer on Windows,
GCC or Clang elsewhere); `pybind11` is fetched automatically. Without a compiler the build skips it and PolyGym
runs on the pure-Python engine, with the same results, only slower. Check which one you have, and rebuild it in a
clone after changing `cpp/`:

```bash
python -c "import polygym; print('C++ engine:', polygym.cpp_available())"
python setup.py build_ext --inplace        # in a clone; or reinstall with pip install -e .
```

Set `POLYGYM_NO_CPP=1` while installing to skip the C++ build.

---

## Quickstart

```python
import gymnasium as gym
import numpy as np
import polygym.envs                                   # registers "PolyGym-v0"

env = gym.make("PolyGym-v0", tribes=("imperius", "bardur"), opponents="bot:easy", max_turns=30)
obs, info = env.reset(seed=0)

done = False
while not done:
    legal = np.flatnonzero(info["action_mask"])       # the actions allowed right now
    action = np.random.choice(legal)                  # <- your policy goes here
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

print("turn", info["turn"], "score", info["score"], "winner", info["winner"])
```

[`examples/quickstart.py`](https://github.com/ChinmoyGitPy/PolyGym/blob/main/examples/quickstart.py) is the same loop. It also prints what each action means
(`env.unwrapped.describe_action(a)`) and an ASCII map (`render_mode="ansi"`).

---

## How the environment works

### Seats, turns and steps

A game has 2 to 16 **seats**. Seat _k_ is player id _k + 1_, and seat 0 moves first. In the Gymnasium env, one
seat is the **learner** (`learner_seat`, default 0) and the other seats are **opponents**.

**One `step` is one command**: move a unit, attack, train, build, research, accept a city reward, end the turn,
and so on. A turn is a sequence of commands that finishes with *end turn*. After each of the learner's
commands, the opponents and Nature play until it is the learner's turn again or the game ends. A typical
30-turn game takes the learner 50 to 300 steps.

### Actions and masking

The action space is `Discrete(n)`, a fixed layout of every command that could ever apply on this map size
(documented in [`polygym/engine/codec.py`](https://github.com/ChinmoyGitPy/PolyGym/blob/main/polygym/engine/codec.py)). `n` is large (94,142 on an 11×11 map)
but usually only 10 to 100 actions are legal. The mask is available in three ways:

- `info["action_mask"]`, a bool array of length `n`;
- `env.unwrapped.action_masks()`, which `sb3-contrib`'s `MaskablePPO` calls automatically;
- inside the observation under `"action_mask"`, if you pass `mask_in_obs=True`.

An illegal action raises `IllegalAction` by default, which catches agent bugs early. Set
`invalid_action="end_turn"` to play end turn instead, or `"penalty"` to give a reward of -0.1 and leave the
state unchanged. Use one of these with algorithms that cannot mask, and with Gymnasium's `check_env`, which
steps with unmasked random actions.

### Observations

With `obs_format="onehot"` (the default), the observation is a dict:

| Key | Shape (2 players, 11×11) | Contents |
|---|---|---|
| `map` | `float32 (H, W, C)`, here `(11, 11, 168)` | per tile: explored, terrain, resource, building and level, city flags, owner, roads, tile effects, unit type, owner, HP, veteran, moved/attacked (own units), unit effects |
| `global` | `float32 (G,)`, here `(74,)` | stars, income, turn, score, cities, kills, units, the pending choice, 50 tech bits, one row per opponent |

- **Ownership is relative to the observer:** channel `owner_seat0` is always "mine". A model therefore plays
  any seat, but the channel count depends on the number of players.
- **Only what the player's screen shows:** unexplored tiles are all zeros and hidden enemy units are not
  shown. A resource shows only once your technologies reveal its kind, and not under a building (the game's
  own `TileData.GetResource`). Other players' units do not show whether they have moved or attacked, their
  double-attack readiness or which unit a ship carries, and other players' cities do not show whether they are
  connected to their capital.
- **Channel names:** `env.unwrapped.map_channels` and `env.unwrapped.global_features`.
- **Compact form:** `obs_format="compact"` gives categorical `int16` planes instead, for models that embed
  categories themselves.

### Rewards and episode end

| `reward_mode` | Per step | At the end |
|---|---|---|
| `"score"` (default) | change in the learner's in-game score ÷ 1000 | +1 for a win, -1 for a loss or elimination |
| `"win"` | 0 | +1 / -1 |

- **`terminated`** is True when the game is decided: a player wins (each `game_mode` has its own victory rule),
  or the learner is eliminated.
- **`truncated`** is True at `max_turns`.
- `info` also carries `turn`, `score`, `winner`, `tribes` and `episode_seed`.

### Options

```python
gym.make("PolyGym-v0",
    tribes=("imperius", "bardur"),   # tribe per seat, or "random" / "random_regular" with n_players=...
    map_width=11,                    # raised to the game's minimum for the player count
    map_preset="lakes",              # dryland | lakes | continents | archipelago | waterworld | pangea
    game_mode="domination",          # domination | perfection | glory | might
    learner_seat=0,
    opponents="bot:normal",          # see below; one spec for all other seats or a list, one per seat
    reward_mode="score",
    max_turns=50,
    obs_format="onehot",             # or "compact"
    mask_in_obs=False,
    invalid_action="raise",          # or "end_turn" / "penalty"
)
```

**Opponent specs** are used everywhere: in the env's `opponents=`, in the arena and on the command line.

| Spec | Who plays |
|---|---|
| `"bot"`, `"bot:easy"`, `"bot:normal"`, `"bot:hard"`, `"bot:crazy"` | the game's own AI, run inside the engine |
| `"random"` | uniform over legal actions, ending the turn 10% of the time |
| `"passive"` | ends every turn at once |
| `"sb3:path/to/model.zip"` | a trained Stable-Baselines3 / sb3-contrib model |
| a model object, or any callable `policy(engine, player_id) -> int` | your own code |
| `OpponentPool([...])` | a different member each episode (for self-play) |

Tribes: Bardur, Imperius, Xin-xi, Oumaji, Kickoo, Hoodrick, Luxidoor, Vengir, Zebasi, Ai-Mo, Quetzali and
Yădakk are the regular tribes. The special tribes are Aquarion, ∑∫ỹriȱŋ (`elyrion`), Polaris and Cymanti.
Use the lower-case name without hyphens (`"xinxi"`, `"aimo"`, `"yadakk"`).

---

## Training your own agent

The examples use [sb3-contrib](https://sb3-contrib.readthedocs.io)'s `MaskablePPO`. Any library that can apply
an action mask works the same way.

### 1. Against a fixed opponent

```bash
python examples/train_maskable_ppo.py --opponent random --timesteps 200000
```

The script trains with 4 parallel environments and saves checkpoints and `runs/ppo_random/model.zip`. It then
plays 20 evaluation games and records one as `runs/ppo_random/eval_game.html`. The heart of it is:

```python
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
import polygym.envs           # registers PolyGym-v0; keep it at the top so worker processes run it too

if __name__ == "__main__":    # required by SubprocVecEnv on Windows and macOS
    venv = make_vec_env("PolyGym-v0", n_envs=4, vec_env_cls=SubprocVecEnv,
                        env_kwargs=dict(tribes=("imperius", "bardur"), opponents="random", max_turns=30,
                                        render_mode=None))
    model = MaskablePPO("MultiInputPolicy", venv, n_steps=512, batch_size=256, gamma=0.995, ent_coef=0.01,
                        policy_kwargs=dict(net_arch=[256, 256]), verbose=1)
    model.learn(total_timesteps=200_000)
    model.save("runs/my_agent")
```

### 2. A curriculum of baselines

Continue from a saved model against stronger opponents:

```bash
python examples/train_maskable_ppo.py --opponent bot:easy   --init runs/ppo_random/model.zip   --timesteps 1000000
python examples/train_maskable_ppo.py --opponent bot:normal --init runs/ppo_bot_easy/model.zip --timesteps 2000000
```

Opponents can also be mixed per seat in multiplayer games, for example
`opponents=["bot:hard", "random", "sb3:runs/rival.zip"]`.

### 3. Self-play

[`examples/self_play.py`](https://github.com/ChinmoyGitPy/PolyGym/blob/main/examples/self_play.py) trains against a growing pool of the agent's own past
snapshots. The pool starts with random play, every `--snapshot-every` steps the current model joins it, and
each episode draws an opponent from the pool. The pattern is:

```python
from polygym.envs import OpponentPool, PolytopiaEnv, SB3Policy

pool = OpponentPool(["random"], latest_weight=0.5)          # members are shared...
env = PolytopiaEnv(opponents=pool.spawn(seed=0), max_turns=30)  # ...each env draws its own opponent per episode
# later, while training:
model.save("runs/snap_1.zip")
pool.add(SB3Policy.load("runs/snap_1.zip", deterministic=False))
```

### 4. Multi-agent training with PettingZoo

The AEC env makes every seat whose controller is `"agent"` a learner. Seats set to `"bot:..."` are played by
the engine between agent turns. The agent to act is always the player whose turn it is.

```python
from polygym.envs import aec_env

env = aec_env(tribes=("imperius", "bardur", "oumaji"), controllers=("agent", "agent", "bot:hard"), max_turns=30)
env.reset(seed=0)
for agent in env.agent_iter():
    obs, reward, termination, truncation, info = env.last()    # obs = {"observation": ..., "action_mask": ...}
    action = None if termination or truncation else my_policies[agent](https://github.com/ChinmoyGitPy/PolyGym/blob/main/obs)
    env.step(action)
```

See [`examples/multiagent_pettingzoo.py`](https://github.com/ChinmoyGitPy/PolyGym/blob/main/examples/multiagent_pettingzoo.py).

### 5. Your own algorithm or network

You need nothing beyond the observation and the mask:

- **CNNs.** The `map` is channels-last `(H, W, C)`; transpose to `(C, H, W)` for PyTorch convolutions.
  SB3's default `MultiInputPolicy` flattens it, which works but ignores the spatial structure. A custom
  `features_extractor_class` with a small CNN is the usual next step.
- **Masking.** Apply the mask to the logits (set illegal logits to -inf) before sampling.
- **Big action head.** The output layer is wide (94k on 11×11). Factorising it, for example into source tile
  then action type, is a known win.
- **Fixed shapes.** A trained model only fits games with the same map width, number of players and
  `obs_format`. Loading it elsewhere raises a clear error.

### 6. Training on a CPU

The default `MultiInputPolicy` has one output per action id (94,142 on 11×11), about 35M weights, and trains at
around 15 steps per second on a laptop CPU. `polygym.rl.MapPolicy` keeps the board's shape and scores only the
legal actions (0.26M weights, 250–300 steps per second on the same CPU):

```python
from sb3_contrib import MaskablePPO
from polygym.rl import MapPolicy, SparseMaskDictRolloutBuffer

model = MaskablePPO(MapPolicy, venv, rollout_buffer_class=SparseMaskDictRolloutBuffer, n_steps=192,
                    batch_size=512, learning_rate=3e-4, gamma=0.997, ent_coef=0.01)
```

`scripts/ppo_baselines.py` trains, clones the built-in bot, evaluates and tabulates; see
[Reinforcement-learning baselines](#reinforcement-learning-baselines).

### Tips

- Start small: 2 players, an 11×11 `lakes` or `continents` map, and `max_turns=20`–`30`.
- `reward_mode="score"` gives a dense signal early on. Switch to `"win"` once the agent wins games.
- Opponents set to `bot:*` cost about 10 ms per decision in Python, so train against `random` first.
- Every episode's seed is in `info["episode_seed"]`. Run `env.reset(options={"episode_seed": s})` to replay
  a game exactly.

---

## Playing agents against each other

`polygym.arena` runs games between any player specs (bots, baselines, trained models or your own callables)
and reports results. For a game cut off at `max_turns`, no one wins and the **leader** is the living player
with the highest score. Reports count wins, losses and "won or led at the cut-off".

### From the command line

```bash
# head to head, 20 games, seats alternating
polygym-arena sb3:runs/ppo_random/model.zip bot:normal --games 20 --turns 30

# round robin between several players, with names
polygym-arena me=sb3:runs/self_play/model.zip old=sb3:runs/ppo_random/model.zip bot:hard bot:easy random --games 10

# record the first game as a replay
polygym-arena sb3:runs/ppo_random/model.zip bot:hard --games 10 --replay match.html
```

The other options are `--tribes`, `--width`, `--preset`, `--mode`, `--turns`, `--seed` and `--obs`, the
observation format model players were trained with.

### From Python

```python
from polygym.arena import play_game, evaluate, tournament, format_table

# one game, recorded for the viewer
r = play_game(["sb3:runs/ppo_random/model.zip", "bot:hard"], seed=7, max_turns=30, replay="game.html")
print(r.winner, r.leader, r.scores, r.turns)

# win rate against a baseline; the agent alternates seats, and so tribes
res = evaluate("sb3:runs/ppo_random/model.zip", opponents="bot:normal", n_games=50, max_turns=30)
print(res["win_rate"], res["lead_rate"], res["mean_score"])

# round robin
out = tournament({"ppo": "sb3:runs/ppo_random/model.zip", "hard": "bot:hard", "rnd": "random"}, n_games=10)
print(format_table(out["table"]))
```

Your own agent only has to be a function:

```python
from polygym.arena import evaluate
from polygym.policies import ObservationPolicy

def my_agent(obs, mask):          # same obs as the Gymnasium env gives a learner
    ...
    return action

evaluate(ObservationPolicy(my_agent), opponents="bot:hard", n_games=20)
```

Bots, scripted players and models can be mixed in games of up to 16 seats, for example
`play_game(["sb3:a.zip", "bot:hard", "random"], tribes="random_regular")`.

---

## Watching games

Every game can be saved as one self-contained HTML file. It needs no server or internet connection, and
opens in any browser.

```bash
polygym-replay --tribes bardur imperius xinxi oumaji --turns 70 --out demo.html     # a bot game
polygym-arena sb3:runs/my_agent.zip bot:hard --games 1 --replay my_agent.html       # your agent
```

To record from your own loop, attach a `ReplayRecorder` to the engine:

```python
from polygym.viz import ReplayRecorder

engine = env.unwrapped.engine
rec = ReplayRecorder()                      # one recorder per episode
engine.add_command_listener(rec)            # sees every command, bots' included
obs, info = env.reset(seed=3)
rec.start(engine)                           # opening frame (keeps anything opponents already played)
...                                         # play the episode
rec.save_html("episode.html")               # or rec.save_json("episode.json"), droppable onto any viewer page
```

The viewer has:

- **The map:** faceted low-poly terrain, units in tribe colours with HP and status markers, cities by level,
  buildings, resources, roads and borders, and an arrow for each move or attack.
- **A timeline:** play and pause, single steps, jumps by turn and a speed setting. The keyboard works too:
  <kbd>Space</kbd>, the arrow keys, and <kbd>Shift</kbd>+arrows for turns.
- **View:** the whole map, or any one player's fog of war.
- **Players:** stars and income, score, cities, units, techs and kills, plus a score-by-turn chart.
- **Tech tree:** all 26 techs per tribe, with what each unlocks and the turn it was researched.
- **Log:** a clickable history of every command, a sprite gallery, and tile details on hover.

[`examples/four_tribes_demo.html`](https://github.com/ChinmoyGitPy/PolyGym/blob/main/examples/four_tribes_demo.html) is a recorded 70-turn, four-tribe bot
game. The sprites are original artwork. They cover all units and buildings of the regular tribes; the special
tribes' unique units are drawn as a generic marker.

---

## Baseline opponents

The built-in bot is a full port of the game's AI (spec 08). Difficulty sets the bot's handicap, as in the
game: `easy` < `normal` < `hard` < `crazy`. For reference, here is how the baselines fare against each other
under the arena's defaults (2 players, Imperius vs Bardur, 11×11 Lakes, domination, 30-turn cut-off, seats
alternating, 10 games per pairing). Each cell is the share of games the row player won or led at the cut-off:

| row vs column | bot:crazy | bot:hard | bot:normal | bot:easy | random | passive |
|---|---:|---:|---:|---:|---:|---:|
| **bot:crazy** | – | 80% | 90% | 90% | 100% | 100% |
| **bot:hard** | 20% | – | 80% | 100% | 100% | 100% |
| **bot:normal** | 10% | 20% | – | 80% | 100% | 100% |
| **bot:easy** | 10% | 0% | 20% | – | 100% | 100% |
| **random** | 0% | 0% | 0% | 0% | – | 100% |
| **passive** | 0% | 0% | 0% | 0% | 0% | – |

Every bot beats random play outright most of the time within 30 turns: `crazy` 10/10, `hard` 10/10, `normal`
9/10, `easy` 4/10. Beating `bot:easy` consistently is a sensible first milestone for a learned agent;
beating `bot:crazy` is a strong result. To reproduce the table:

```bash
polygym-arena bot:crazy bot:hard bot:normal bot:easy random passive --games 10 --turns 30
```

---

## Reinforcement-learning baselines

First baselines on the standard task (2 players, 11×11 Lakes, Domination, 30 turns), all trained on one laptop
CPU. Each cell: **won or led at the cut-off / lost**, over 50 evaluation games on seeds training never saw;
rows over several training seeds give the mean and, in brackets, the range of the won-or-led rate. Bot opponents
keep their bonus stars; learned agents never get any.

| Agent | random | bot:easy | bot:normal | bot:hard | bot:crazy |
|---|---:|---:|---:|---:|---:|
| Random legal moves | 46% / 0% | 0% / 58% | 0% / 96% | 0% / 98% | 0% / 100% |
| PPO, no action mask | 0% / 0% | 0% / 0% | 0% / 8% | 0% / 92% | 0% / 96% |
| MaskablePPO, self-play (1M steps) | 80% / 0% | 4% / 14% | 0% / 42% | 0% / 100% | 0% / 100% |
| MaskablePPO vs bots (1M steps; mean of 2 seeds) | 98% / 1% | 29% (20–38) / 0% | 14% (8–20) / 25% | 0% / 92% | 0% / 98% |
| Behaviour cloning of the bot | 98% / 0% | 40% / 8% | 10% / 20% | 8% / 40% | 2% / 72% |
| Cloning + MaskablePPO (1M steps; mean of 3 seeds) | 99% / 1% | 75% (72–76) / 9% | 50% (44–60) / 23% | 28% (16–36) / 51% | 11% (2–16) / 73% |
| **Cloning + MaskablePPO (2.5M steps; 1 seed)** | **100% / 0%** | **88% / 6%** | **70% / 14%** | **38% / 46%** | **16% / 64%** |
| bot:normal | 100% / 0% | 74% / 6% | 56% / 8% | 30% / 20% | 6% / 46% |
| bot:hard | 100% / 0% | 94% / 0% | 74% / 6% | 40% / 10% | 20% / 28% |
| bot:crazy | 100% / 0% | 98% / 2% | 90% / 0% | 74% / 2% | 56% / 14% |

PPO from scratch learns an economy but never learns to fight, and plateaus below `bot:easy`. Cloning the bot
first, then fine-tuning with PPO, reaches about `bot:normal`'s level after 1M steps (averaged over 3 seeds, with a
wide spread against the stronger bots) and one longer run comes close to `bot:hard` on won-or-led rates after
2.5M, without the bots' bonus stars (it is still eliminated more often than `bot:hard`).
No learned agent yet comes close to `bot:crazy`, and none conquers the bots outright. Every run, the ablations, the method and
how to reproduce it: [docs/rl_baselines.md](docs/rl_baselines.md). These agents were trained and evaluated with
the observation of 0.3.0, which also showed some things the game hides from a player (see the
[changelog](CHANGELOG.md)); they have not been retrained on the corrected observation yet.

---

## Letting language models play

[`polygym.llm`](https://github.com/ChinmoyGitPy/PolyGym/blob/main/polygym/llm) turns the game into text so that a language model can take a seat. At each
decision the model reads the game from its side (economy, a text map, its cities and units, visible enemies,
opponents) and a numbered list of its legal actions, each described with the numbers a player would look at
(costs, the damage an attack would deal and take, what a tech unlocks). It answers with one action id and a
short note to itself, which it sees again at its next decision. Fog of war applies as for any other player.

Claude is built in. Install the extra and sign in (`ant auth login`, or set `ANTHROPIC_API_KEY`):

```bash
pip install -e ".[llm]"
python -m polygym.llm --opponent bot:normal --turns 20 --replay llm_game.html   # watch one game
polygym-arena llm bot:easy --games 4 --turns 20                                  # or any arena command
```

From Python, an LLM seat works anywhere a policy does: `play_game`, `evaluate`, `tournament`, and as an env
opponent. Any other model works too: pass a function `llm(system, prompt) -> str` that returns JSON
`{"action": <id>, "notes": "..."}` (a bare id is also accepted).

```python
from polygym.arena import play_game
from polygym.llm import AnthropicLLM, LLMPolicy

claude = LLMPolicy(AnthropicLLM(effort="low"), verbose=True)      # Claude Opus 5.5 by default
play_game([claude, "bot:normal"], max_turns=20, replay="llm_game.html")

my_model = LLMPolicy(lambda system, prompt: call_my_model(system, prompt))   # any LLM

from polygym.llm import describe_state, format_actions                     # or build your own agent
print(describe_state(engine, player_id), format_actions(engine, player_id))
```

| Seat spec | Player |
|---|---|
| `llm` | Claude Opus 5.5 (`claude-opus-5-5`) at medium effort |
| `llm:<model>` | another Claude model, e.g. `llm:claude-sonnet-5-5` |
| `llm:<model>:<effort>` | with an effort level: `low`, `medium`, `high`, `xhigh` or `max` |

Each decision is one API request of about 1,000 to 3,000 input tokens, and a turn usually takes 5 to 20
decisions, so a 20-turn game is a few hundred requests. Lower `effort` makes moves faster and cheaper.
`max_actions_per_turn` (default 40) ends a turn that runs on. A reply that is not a legal id is asked again
once, then the turn ends; failed calls and refusals end the turn too (counted in `policy.illegal` and
`policy.errors`). The Claude adapter constrains replies to the expected JSON (structured outputs) and turns on
the API's server-side fallback for declined requests (`AnthropicLLM(fallbacks=None)` turns it off). Token use is
in `AnthropicLLM.usage`, and every decision with the model's reply in `LLMPolicy.log`.

### Agents playing from a shell

Coding agents (Claude Code and others) can also take a seat by running commands, one turn at a time. A session is
a game saved to disk between commands; several agents can share one game, each waiting for its turn, and bots
play inside the engine:

```bash
python -m polygym.llm.session new game.json --seats agent:me bot:crazy bot:crazy bot:crazy --turns 30
python -m polygym.llm.session show game.json --seat 1      # your view (fog of war applies) and legal actions
python -m polygym.llm.session act  game.json --seat 1 --notes "take the village" 84211 85547 152416
python -m polygym.llm.session wait game.json --seat 1      # blocks until it is your turn again
python -m polygym.llm.session replay game.json game.html   # the whole game in the replay viewer
```

`act` applies several action ids in order and stops at the first one that is no longer legal. Every action is
logged, so `replay` rebuilds the game exactly.

### Results so far: Claude against the built-in bots

Claude models played through the shell interface above, each deciding every move itself from what the
commands show (no scripts, no hidden information). All games: 4 tribes, 14×14 Lakes, Domination, cut off at turn
30, the same map (seed 7), with Claude as Imperius moving first. One game per row, so these are anecdotes, not
measurements.

**One Claude model against three `bot:normal` AIs**

| Model | Place | Score | Cities | Kills | Best bot |
|---|---|---:|---:|---:|---|
| Claude Opus 5.5 | **1st** | 13,640 | 8 | 47 | 3,650 (2 bots eliminated by Opus) |
| Claude Sonnet 5.5 | **1st** | 6,165 | 4 | 33 | 5,755 |
| Claude Haiku 5.5 | 2nd | 4,380 | 1 | 10 | 8,500 |

**Opus, Sonnet, Haiku and one `bot:normal` in the same game:** Opus won by Domination on turn 28 (10,475 points,
10 cities), eliminating Sonnet on turn 20 and Haiku and the bot on turn 28.

**Claude Opus 5.5 at maximum effort against three `bot:crazy` AIs: Opus lost badly.**

| Place | Player | Score | Cities | Kills |
|---|---|---:|---:|---:|
| 1st (winner) | bot:crazy (Oumaji) | 10,250 | 6 | 20 |
| 2nd | bot:crazy (Xin-xi) | 6,340 | 5 | 44 |
| 3rd | bot:crazy (Bardur) | 5,810 | 1 | 19 |
| 4th, eliminated turn 28 | **Claude Opus 5.5 (max effort)** | 5,940 | 0 | 17 |

Opus lost its capital on turn 13 after swapping its defender for a weaker archer, survived on one walled city by
playing for score (embassies, the whole tech tree, monuments and parks) and even led on turn 27, then moved its
defender out of the city to train a unit and lost the city, and the game, the next turn.

**Why this matters.** A fairly experienced human Polytopia player beats the crazy bots most of the time. Today's
strongest language model, at its highest effort, did not survive them. `bot:crazy` and `bot:normal` are the
baselines to beat: an agent that shows clear dominance over them, across seeds and tribes, is a real result. If
you build one (RL, search, an LLM agent or a mix), please share it.


---

## Performance

The engine exists twice: in C++ (`polygym._core`, built from [`cpp/src`](https://github.com/ChinmoyGitPy/PolyGym/blob/main/cpp/src)) and in pure Python
([`polygym/engine`](https://github.com/ChinmoyGitPy/PolyGym/blob/main/polygym/engine)). `make_engine`, the envs and the arena use the C++ engine when it is built
(`backend="auto"`); pass `backend="python"` or `backend="cpp"` to choose. Both give the same games for the same
config, seed and actions (see [How correctness is checked](#how-correctness-is-checked)).

`python scripts/sanity_check.py --episodes 1000` on a 12-core Windows machine, with episodes that mix 2 to 4
players, special tribes, all six presets, 11×11 and 14×14 maps, and a 30-turn cut-off:

| Opponents | Engine | Episodes | Crashes | Learner steps/s per core | Engine commands/s per core | Learner steps/s, all workers |
|---|---|---:|---:|---:|---:|---:|
| random | C++ | 1,000 | 0 | 3,808 | 11,383 | 29,209 (12 workers) |
| random | Python | 1,000 | 0 | 92 | 275 | 1,021 (12 workers) |
| `bot:normal` | C++ | 120 | 0 | 1,773 | 10,400 | 6,356 (11 workers) |
| `bot:normal` | Python | 120 | 0 | 15 | 88 | 107 (11 workers) |

A learner step includes everything the other seats do before the learner acts again; both engines played the
same episodes. On the bare engine API (`python scripts/benchmark.py`), one core runs about 43,000 random-play
steps per second (33,000 with an observation each step) and about 600 turns of bot-vs-bot play per second on a
14×14 map, against 440 steps and 4 turns per second in Python. At these rates the game is rarely what limits
training speed; the network updates are.

---

## The engine API

The environments sit on a small, array-in/array-out interface
([`polygym/engine/api.py`](https://github.com/ChinmoyGitPy/PolyGym/blob/main/polygym/engine/api.py)). You can also use it directly, for search-based agents
(MCTS), custom tooling or a new backend:

```python
from polygym import EngineConfig, make_engine

engine = make_engine(EngineConfig(tribes=("imperius", "bardur", "oumaji"),
                                  controllers=("agent", "bot:hard", "agent"), max_turns=50))
engine.reset(seed=123)                    # one seed drives everything
while not (engine.is_terminal() or engine.is_truncated()):
    pid = engine.current_player()         # always an agent seat; bot seats play inside the engine
    obs = engine.observe(pid)             # {"map": (H, W, C), "global": (G,)}
    legal = engine.get_legal_actions()    # int64 action ids; engine.action_mask() gives the bool mask
    engine.step(int(legal[0]))

snapshot = engine.get_state()             # bytes; engine.set_state(snapshot) restores it
sim = engine.clone()                      # an independent copy, for lookahead search
print(engine.describe_action(int(legal[0])), engine.score(1), engine.winner())
```

Everything that crosses this boundary is an `int`, `str`, `bytes` or NumPy array. `make_engine(config,
backend="auto")` returns the C++ engine (`CppEngine`) when it is built and the Python one (`PyEngine`) otherwise;
the envs, `play_game` and `play_bot_game` take `backend=` too. Snapshots from `get_state` belong to the backend
that made them. `engine._state` gives the game as Python objects on both backends (a read-only copy on C++),
and command listeners (`add_command_listener`, used by the replay recorder) work on both.

**Determinism.** `reset(seed)` derives every random stream from that one integer with xxHash32: the map
generator, the game's own hash (ruins, scouts, bot noise), the random tribe draw and opponent policy seeds. The
same config, seed and actions give the same game, byte for byte.

---

## How correctness is checked

The rules were rebuilt from a detailed specification of the game's compiled logic, and are checked at four
levels:

- **Binary vectors** ([`tests/test_binary_vectors.py`](https://github.com/ChinmoyGitPy/PolyGym/blob/main/tests/test_binary_vectors.py)): 2,523 input/output
  vectors recorded by emulating the game's own functions must match bit for bit. They cover hashing, the
  legacy .NET RNG, map-size rules, battle rounding, the capital placement tables, ocean generation and the
  scout's fog score.
- **Spec-cited rule tests** (`tests/test_spec_*.py`): each test names the spec section and function it checks.
  They cover combat and retaliation, defence bonuses, movement and zone of control, roads and ports, tech
  prices, city growth, rewards, income, building, capture, turn order, victory and the special abilities.
- **Whole-game invariants and determinism** (`tests/test_playthrough.py`, `tests/test_bot.py`, plus a fuzzer
  used during development): hundreds of random and bot games across every preset, mode and player count.
  Units stay on their tiles with valid HP, stars never go negative, illegal actions are rejected without side
  effects, and replays, `clone()` and `get_state`/`set_state` reproduce games exactly.
- **External cross-check:** unit stats, and the damage of every pair of regular units at several health levels
  and defence bonuses (1,280 attacks), match the community wiki's published stats and damage formula exactly.
- **C++ against Python** ([`tests/test_cpp_parity.py`](https://github.com/ChinmoyGitPy/PolyGym/blob/main/tests/test_cpp_parity.py),
  [`scripts/cpp_parity.py`](https://github.com/ChinmoyGitPy/PolyGym/blob/main/scripts/cpp_parity.py)): the C++ engine is a line-by-line port, including .NET's
  unstable sort and every float32 rounding step, and is checked by playing both engines side by side and
  comparing the whole game after every step: every tile, unit and player, diplomacy, the bot's opinion caches,
  the action mask, both observation formats and the rendered map. During development this covered 700 games
  and 153,000 compared steps with random configs, special tribes, every preset and mode and bot seats at all
  four difficulties, plus 36 whole bot-vs-bot games, with no divergence. The C++ map generator was also compared with the
  Python one on 5,014 maps ([`cpp/tests/compare_mapgen.py`](https://github.com/ChinmoyGitPy/PolyGym/blob/main/cpp/tests/compare_mapgen.py)). Replays recorded on
  either engine are identical.

---

## Project layout

```
polygym/
  engine/            the rules engine
    api.py           EngineConfig, PyEngine, make_engine: the interface the envs use
    cpp_backend.py   CppEngine: the same interface on the C++ engine (polygym._core)
    rules.py ...     combat, movement, economy, diplomacy, victory; actions and commands
    legal.py         legal-command enumeration
    codec.py         the integer action space and masks
    observation.py   observation encoders
    bot.py           the game's built-in AI
    mapgen.py        the map generator (all six presets)
    data/            game balance tables (GameLogicData v28) and enums
  envs/              Gymnasium env "PolyGym-v0" (gym_env.py) and PettingZoo AEC env (aec.py)
  policies.py        baselines and adapters: RandomPolicy, PassivePolicy, ObservationPolicy, SB3Policy, OpponentPool
  llm/               the game as text, LLMPolicy and the Claude adapter; `python -m polygym.llm`
  arena.py           play_game, evaluate, tournament; `python -m polygym.arena`
  viz/               ReplayRecorder and the HTML viewer; `python -m polygym.viz`
cpp/
  src/               the engine and the bot in C++17 (one file per Python module) and the pybind11 bindings
  src/generated/     enums and game data tables, generated by tools/gen_tables.py from the Python tables
  tests/             map-generator comparison and a profiling driver
examples/            quickstart, MaskablePPO training, self-play, PettingZoo, a recorded demo game
scripts/             sanity_check.py (crash / loop / memory / throughput), cpp_parity.py, benchmark.py
tests/               binary vectors, spec-cited rules, bot, envs, arena, viewer, C++ against Python
setup.py             builds the optional C++ extension
```

---

## Status and limitations

**Implemented:**

- setup, the turn loop and income;
- movement with fog, zone of control, roads, ports and embarking;
- combat with every unit skill;
- capture, city growth, level-up rewards and building, including adjacency bonuses and monuments;
- research, ruins, the explorer, routes, peace and embassies;
- scoring and all victory rules;
- every special-tribe mechanic: freezing and ice, flooding, tentacles, explosions, swarm, poison and spores,
  and the centipede;
- the full built-in AI, including its opinion model.

**Known gaps:**

- `UnitData.movementTerrain` is filled outside the decompiled code. For most units it is derived from the
  land and water abilities.
- The bot keeps some scores at float64 where the game uses float32, so near-ties can break differently in
  rare cases.
- The A* heap's tie order and the bridge-direction rule are approximations.
- The Aquarion lost city does not seed resources around itself. `EndMatchCommand` is not modelled.
- Whole generated maps and bot decisions have not yet been compared with recordings from a real client.

---

## Development

```bash
pip install -e ".[all]"                            # also builds the C++ engine
python -m pytest                                   # the full suite, about a minute
python scripts/sanity_check.py --episodes 1000     # crashes, runaway episodes, memory, speed
python scripts/cpp_parity.py --games 200           # C++ against Python, game by game
python scripts/benchmark.py                        # engine throughput, both backends
```

`scripts/sanity_check.py --replay <index>` replays any failing episode exactly.

The Python engine is the reference: a rules change goes into `polygym/engine` first, then into the matching file
in `cpp/src`, and `scripts/cpp_parity.py` must report no divergence. If you change the game data or enums, run
`python cpp/tools/gen_tables.py` to regenerate the C++ tables (a test fails until you do), then rebuild with
`python setup.py build_ext --inplace`.

---

## Legal

**This is an unofficial fan project, not developed by Midjiwan AB. All intellectual property rights to The Battle of Polytopia® belong to Midjiwan AB.**

PolyGym is an independent, non-commercial project made for research and education. It is not affiliated
with, endorsed by or sponsored by Midjiwan AB. _The Battle of Polytopia_ and its tribe and unit names are
trademarks of Midjiwan AB.

- The engine is an original re-implementation of the game's rules.
- It ships the game's balance tables (`polygym/engine/data/`) so that the rules can be reproduced faithfully.
- No game code, art or audio is included, and the viewer's sprites are original.
- The reverse-engineering specification the engine was built from is not distributed with this repository.

The code is released under the [MIT License](https://github.com/ChinmoyGitPy/PolyGym/blob/main/LICENSE).
