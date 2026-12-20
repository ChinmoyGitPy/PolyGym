# Changelog

All notable changes to PolyGym are listed here. The project follows [Semantic Versioning](https://semver.org);
until 1.0, a minor version may change the API.

## 0.4.0 (2026-12-21)

### Baselines moved to baselines.md

The baselines and test results no longer live in the README: [baselines.md](baselines.md) records them per
release. Its v0.3.0 section holds everything measured on 0.3.0 (the reinforcement-learning baselines, formerly
`docs/rl_baselines.md`, which is removed; the built-in opponents against each other; Claude against the bots; and
the speed and sanity tests). Those results were made with 0.3.0's slower engine and envs and an observation that
also showed things the game hides from a player, so they do not carry over; the 0.4.0 baselines will be run and
added there. Its 0.4.0 section has this release's correctness and speed tests.

### Changed: the rules now follow a reference engine

An independent engine that replays 1,097 recorded online games decision by decision is now the reference for the
rules. Playing the same games in both engines move by move found these differences,
now fixed on both PolyGym engines, each with a test in `tests/test_reference_engine.py`. A seed now gives a different
game than before, and agents see a different economy: models trained on 0.3.0 should be retrained.

- **Seeding:** `reset(seed)` builds the reference engine's game for the same seed: `System.Random(seed)` gives the game's
  hash seed and the candidate map seeds of the game's fairness loop, which keeps the first map fairer than 1.01 (or
  the fairest of 50). Before, one map was generated from an xxHash-derived seed. Resets take longer in Python.
- **Handicap:** an agent seat plays with the player default handicap, 1 (its capital earns 2 stars a turn at the
  start, not 1), like a human player; bots keep their difficulty's (easy 0, normal 1, hard 2, crazy 4). The default
  settings difficulty is Easy, so Nature's handicap is 0.
- **Map generation:** every tribe's continent starts Aquacrop at 0.3, and the starfish amount is tiles × wetness / 25
  (before: no Aquacrop except for Aquarion, and richness × tiles / 25), which changed water resources on almost every
  map. The four lighthouse corners start unexplored, so a lighthouse near a capital still gives its discovery reward.
  A tile's climate is its tribe's id; Nature learns its starting techs.
- **Movement:** a unit whose data names no movement terrain may enter every terrain its owner has unlocked: loaded
  boats land on the shore and Aquarion's amphibious units walk on land (each ends its move there). A boat stops on a
  flooded tile. A land unit needs a port for every step onto water. Bridges take their axes from their neighbours
  when crossed and accept diagonal steps.
- **Turn start:** a player meets every unknown player whose unit or city it can see, and the sender of a diplomacy
  message; capital vision (Diplomacy) reveals known capitals every turn and when researched; Polaris climate on land
  a non-Polaris player owns reverts.
- **Pending choices pause:** while the player to move has a city reward or a peace reply to make, the rest of the
  command (or the turn start) waits and runs after the answer. C++ snapshots carry the waiting actions.
- **Economy and score:** a starving city's score is clamped at 0 and an unowned improvement scores nothing; the
  embassy price counts the buyer's own embassies; Literacy multiplies by 0.66666f; a Fungi's growth reaches the
  Microbes level; adjacency improvements (Sawmill, Windmill, Forge...) re-level after a destroy, a resource change or
  a neighbour's level change, and claimed tiles score their improvement as it was before the claim.
- **Units:** a push leaves the pushed unit free to move; a unit made outside a city (ruins, pushes) has no home city;
  an upgrade needs own or peaceful territory, is never offered to a growing unit, and gives a fresh unit (no
  promotion, no kills) that looks around with its own sight.
- **Ruins:** the Battleship needs Ocean movement, the Explorer a passable neighbour, and the Swordsman counts Nature as
  alive.
- **Commands:** Hide and Destroy Embassy are no longer offered (a Cloak hides as it moves; embassies fall to
  attacks). Their action ids stay in the action space, so trained models keep their shapes.
- **City connections:** the search is the game's own: a first-in-first-out queue that re-queues tiles and stops after
  10,000 steps, so a dense road network can leave a far city unconnected; a connection may pass from an unowned road
  into its owner's territory; a capital never counts as connected.
- **Facing and pushes:** a new unit faces the map's centre by the game's weighted best of eight directions, and
  attacks turn units the same way; a unit trained onto an occupied tile (a city reward, Enchant Animal) pushes the
  occupant aside or kills it, so pushed units now land where the game puts them.
- **Infiltration:** the cloak dies first (its tile can take a dagger), the city's defender takes the cloak's hit,
  daggers go to the tiles the game's rebellion weight picks, become Pirates on water with Water movement, and a
  capital is robbed of its full production.
- **Tasks and monuments:** Wealth completes the moment stars reach 100, any task is checked when it is enabled, and
  three conversions complete the Convert task (Rituals).
- **Polaris, Aquarion, Cymanti:** Break Ice also breaks the breaker's own tile, keeps the tile's climate and resets
  its skin; Freeze Area freezes unseen enemies but spares players in cool-down; an Ice Bank counts Polaris land as
  well as ice; a Canal floods its tile; Algae replaces a resource its builder cannot see; a Jelly strikes as it is
  trained and as it moves; a flooded or algae tile is wetland for movement, a forest included; a passenger lands
  with its boat's effects (a hidden Cloak boat lands a hidden Cloak) and an egg older than two turns lands grown;
  clearing a tile effect also drops the unit's double-attack and boost.
- **Diplomacy:** an embassy makes its host meet the builder (first-meeting stars, capital vision) and explores the
  eight tiles around the host's capital; a unit entering another player's city is an attack on its owner, so their
  embassies fall.
- **Game end:** reaching the score limit ends a Glory match at once.
- **Combat and units:** a converting unit (the Cymanti Shaman) still deals its damage before the target joins it; a
  Cloak cannot infiltrate a city of a player in cool-down; an Aquapult can attack units on water and still floods a drenched tile that holds a friendly unit; a Centipede's new
  segment has no home city, explores and scores like a new unit; disbanding a chain's head disbands its body and
  refreshes Jelly tentacles; a unit of a player in cool-down cannot be frozen; an invisible unit that examines ruins
  is revealed; a Lost City floods only its four cardinal neighbours.
- **Embassy income:** a capital occupied by any other player's unit pays no embassy income.
- **Smaller rules:** a Sanctuary needs a forest of its own owner beside it; healing others heals 40; exploring
  happens through queued actions, which matters when a pending choice pauses the queue (the Explorer reward's
  scout now walks where the game's does).

### Added

- **`VecEngine`** (`from polygym import VecEngine`): many games of one config stepped together in C++ on a thread
  pool, with the GIL released. One call steps every game and works out each game's next legal actions in the same
  parallel pass; `observe()` gives the whole batch's compact observations with a game axis. Its games are
  `CppEngine` games: the same config, seed and actions give the same game (`tests/test_vec_engine.py`).

### Faster C++ engine (the same games)

- **Legal actions** are listed without re-validating every candidate: moves come from the unit's reachability
  search (a unit without movement, or a very large search, keeps the full path check), attacks from the attack
  options, and trains and builds from checks done once per decision plus a terrain and resource filter, so most
  impossible builds are never tried. `_core.set_legal_check(True)` compares every list with the
  validate-every-candidate enumeration; 8 million decisions of random games matched (`tests/test_cpp_legal_fast.py`
  runs it on a few).
- **A move's path** is searched once, by its check, instead of again when it runs. `legal_actions()` sorts once
  per state. The city-connection search reuses flat buffers.
- **Resets:** the map generator no longer builds a new list for every neighbourhood it looks at, and the fairness
  loop's queue uses one 64-bit key. Every generated game is byte-identical to before (2,400 checked over every
  preset, five map sizes from 11 to 22, two to six players).
- On one core (`scripts/benchmark.py`): about 55,000 random-play steps per second (was 43,000), 45,000 with a
  one-hot observation each step (was 33,000). An 11×11 reset, which now runs the fairness loop's up to 50
  candidate maps (see Seeding above), takes about 2.1 ms.

### Faster envs (the same episodes)

- **Gymnasium env:** the action mask (over 150,000 entries on a 14×14 map) is built from the legal action ids
  instead of copied from the engine, the game's state is checked once per opponent move, and the `random` and
  `passive` opponents pick from a Python list instead of tiny NumPy arrays. A learner step against random
  opponents takes about 13% less time (25% more learner steps per core in `scripts/sanity_check.py`).
- **`env.unwrapped.legal_actions()`**: the learner's legal action ids, sorted. An agent that needs only those
  saves the pass over the mask (`np.flatnonzero(info["action_mask"])`, about 20 µs on a 14×14 map); with it a
  learner step against passive opponents takes about 41 µs, a third less than before. `sample_legal_action()`
  uses it.
- **PettingZoo env:** each observation's int8 mask is set from the legal ids (3 µs instead of 18 µs), and agent
  names are mapped to player ids once.
- Recorded episodes of both envs on both backends (rewards, observations, infos and masks at every step) are
  unchanged.

### Changed

- **Observations show only what the player's own screen shows** (both formats, both engines, and the LLM text
  view). Before, they also showed things the game hides from a player:
  - resources the player's technologies have not revealed yet, and resources under a building. A resource now
    shows as the game's own `TileData.GetResource` gives it;
  - whether another player's unit has moved or attacked, and its double-attack readiness (`DoubleReady`);
  - which unit another player's ship carries (the compact `unit_passenger` plane and the text view; the one-hot
    "carries a unit" flag stays, since the ship's type implies it);
  - whether another player's city is connected to its capital (one-hot `city_connected`).

  Other players' city population progress and production, and their units' status effects, still show: the
  game's screen shows them. The layout is unchanged, but models trained on 0.3.0 observations see a different
  input and should be retrained.

## 0.3.0 (2026-12-16)

First release on PyPI.

- Rules engine reconstructed from the game's specification (game version 124, GameLogicData v28), in Python and
  in C++ (`polygym._core`), with identical games on both.
- Gymnasium (`PolyGym-v0`) and PettingZoo AEC environments with a flat action space and a legality mask.
- The game's built-in AI at four difficulties, plus random and passive baselines.
- Arena for matches, evaluation and round robins (`polygym-arena`).
- Replay recorder and self-contained HTML viewer (`polygym-replay`).
- Text interface and LLM players, with Claude built in (`python -m polygym.llm`).
- Prebuilt wheels with the C++ engine for Windows, macOS and Linux.
