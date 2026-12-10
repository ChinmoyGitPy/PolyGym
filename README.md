# PolyGym

A headless Python rules engine for a turn-based 4X strategy game, rebuilt from the binary-derived
specification in `Polytopia RE 0.1 (Alpha).zip` (game version 124, GameLogicData v28). It is meant as the
reference implementation for a reinforcement-learning environment: correct first, fast later.

## Quick start

```python
from polygym import Game, GameSettings, TribeType
from polygym.enums import MapPreset

g = Game.new([TribeType.Imperius, TribeType.Bardur], map_seed=12345, seed=7,
             settings=GameSettings(map_preset=MapPreset.Lakes, map_width=11))
while not g.is_over:
    cmds = g.legal_commands()      # action mask for the current player (spec 10 §5)
    g.step(cmds[0])                # validate, execute, drain the LIFO action stack
```

### As an RL environment

```python
import gymnasium as gym
import polygym.env                          # registers "PolyGym-v0"

env = gym.make("PolyGym-v0", tribes=("imperius", "bardur"), map_width=11, max_turns=50)
obs, info = env.reset(seed=0)
done = False
while not done:
    action = env.unwrapped.sample_legal_action()       # or your policy, masked with info["action_mask"]
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

- **One step is one command** (move a unit, train, research, end turn, ...). After the learner's command
  the opponents act until it is the learner's turn again.
- **Action space**: `Discrete(n)` with a legality mask in `info["action_mask"]` and `env.action_masks()`
  (works with sb3-contrib `MaskablePPO`). Layout in `polygym/codec.py`: move and attack as
  (source tile x target offset within 8 tiles), per-tile unit actions / upgrade / train / build / destroy,
  then research, diplomacy, city reward, peace response and end turn. 93,037 actions on an 11 x 11 map.
- **Observation** (`polygym/observation.py`), from the learner's view with fog: `tiles` (18 x W x W int16
  planes: terrain, resource, improvement, owner, city, unit type / owner / health / flags, ...), `self`
  (stars, score, cities, income, pending trigger, ...), `techs` (50 bits), `opponents` (score, cities,
  diplomacy, embassies for met players). Owners are relative: 1 = me, 2.. = the next seats.
- **Opponents**: `opponents=` takes any `policy(game, player_id) -> Command`; `RandomPolicy` (default) and
  `PassivePolicy` are in `polygym/policies.py`.
- **Rewards**: `reward_mode="score"` (score change / 1000 per step, +1 / -1 at the end) or `"win"`.
- **Options**: `tribes=("imperius", ...)` or `"random"` / `"random_regular"` with `n_players`,
  `map_preset`, `game_mode`, `learner_seat`, `max_turns`, `invalid_action="raise" | "end_turn" | "penalty"`.

For self-play, `polygym.pz_env.env(tribes=...)` is a PettingZoo AEC env where every seat is an agent
(observation = `{"observation": ..., "action_mask": ...}`). Both envs pass Gymnasium's `check_env` and
PettingZoo's `api_test`.

`map_seed` drives the map generator (`System.Random`) and `seed` becomes `GameState.Seed` (the xxHash
behind ruins rewards and scouts). Both are needed for a reproducible game (spec 09 §7). The Nature player's
turn is played automatically.

```
pip install -e .[test,rl]
python -m pytest            # 94 tests
```

## Layout

| Module | Contents | Spec |
|---|---|---|
| `primitives.py` | legacy .NET `System.Random`, xxHash32 / `HashFunction`, rounding, damage maths, tech price | 01 §7.1, 03 §2 |
| `mapgen.py` | `MapGenerator.GenerateInternal`, all six presets | 01 §7, 12 |
| `enums.py`, `gamedata.py` | enums and balance tables from `enums.json` / `game_logic_data_v28.json`, unlock queries | 01, 05 §1 |
| `state.py` | `GameState`, `PlayerState`, `TileData`, `UnitState`, `ImprovementState` | 01 §2–§6 |
| `rules.py` | read-only rules: diplomacy, unit stats, combat, movement cost, pathfinding, economy, building, victory | 03, 04, 05, 06, 07, 10 |
| `actions.py` | state-changing actions on the LIFO stack | 02, 11 |
| `commands.py` | commands with `is_valid` / `execute` | 02 §3 |
| `legal.py` | legal-command enumeration | 10 |
| `scout.py` | explorer scout target choice and fog score | 11 §9 |
| `setup.py`, `game.py` | match creation (`CreateLocalGame` + `StartMatch`) and the driver | 01 §8, 09 §8 |
| `codec.py`, `observation.py` | integer action space with masks; fog-aware observations | 10 §5 |
| `env.py`, `pz_env.py`, `policies.py` | Gymnasium env, PettingZoo AEC env, scripted opponents | |

## How correctness is checked

- **Binary vectors** (`tests/test_binary_vectors.py`): all 2,523 input/output vectors recorded by
  emulating the game's own ARM64 functions must match bit for bit (xxHash32, `HashFunction`,
  `System.Random`, `DomainSize`, `MinCapitalDistance`, `GetMinimumMapSize`, `BattleHelpers.Round`, the
  capital probability tables, `MakeOcean` and the scout fog score).
- **Spec-cited rule tests** (`tests/test_spec_*.py`): each test names the spec section and binary address
  it checks: combat and retaliation, defence bonuses, movement costs and zone of control, roads, ports,
  tech prices, city growth, rewards and triggers, income, building, capture, turn order and victory.
- **Whole-game checks** (`tests/test_playthrough.py`): random legal play on several presets keeps the state
  consistent (city counts, unit positions, health bounds, no negative stars) and is deterministic.

## Status and known gaps

Implemented: setup, turn loop with Nature, income and turn-start effects, movement with fog, ZoC, roads,
ports and embarking, combat (retaliation, Persist, Escape, Splash, Stomp, Convert), capture, city growth,
level-up rewards and triggers, building (including adjacency levels and monuments), research and the tech
tree with tribe overrides, ruins, the explorer scout, routes and capital connections, peace, embassies,
tasks, scoring and every victory rule.

Not yet ported, or simplified (all documented in the code):

- Special-tribe mechanics: freezing and ice breaking, flooding and algae, tentacles, explode, boost and
  swarm, the centipede (eat and segments), spore poisoning, and the Aquarion lost city. Units with these
  abilities still move and fight with their base stats.
- The built-in bot (spec 08). Every seat is agent-controlled (`AutoPlay = false`).
- `UnitData.movementTerrain` is filled by code outside the decompiled assembly. Five units list it in the
  data; for the rest it is derived from the `land` / `water` abilities (`gamedata.py`, `LAND_TERRAIN`).
- Exact tie order of .NET's unstable sorts (`GetAreaSorted`, A* heap ties) and the bridge-direction rule are
  approximations.
- Whole generated maps have not been compared with a real client (the spec says the same of its own
  map-generator port).
- Speed: `legal_commands()` is pure Python and unoptimised (about 4.5 ms per env step on 11 x 11 with
  random opponents; more on bigger maps and with more units).
