# Baselines and tests

Baseline results and test measurements for each PolyGym release. A result belongs to the release it was measured
on: a change to the rules, the observation or the engine can change it, so each release gets its own runs.

- [v0.4.0](#v040): the current release. **Its baselines are not run yet and will be added here.** The tests of the
  release are below.
- [v0.3.0](#v030): the baselines and tests of the previous release, kept for the record.

---

## v0.4.0

### Baselines

**Not run yet.** The v0.3.0 baselines do not carry over to v0.4.0, for two reasons:

- **The engine and envs were slow.** v0.3.0's C++ engine re-validated every candidate command when it listed the
  legal actions, and its envs copied the full action mask several times per step. v0.4.0 lists legal actions about
  three times faster, does less work per env step and adds `VecEngine` for many games on threads (see the tests
  below), which changes what a training budget buys.
- **The observation was not faithful to a human player's.** v0.3.0 also showed agents things the game hides from a
  player: resources the player's technologies had not revealed and resources under buildings, whether another
  player's unit had moved or attacked, the unit another player's ship carries, and whether another player's city was
  connected to its capital. v0.4.0 shows only what the player's own screen shows.

v0.4.0 also changes the rules in ways an agent feels: an agent seat now plays with a human player's handicap (one
more star a turn at its capital), a seed builds a different map, and several rules changed (see the
[changelog](CHANGELOG.md)). The v0.4.0 baselines will be trained and evaluated on this engine and observation and
added to this section, with the same tables as v0.3.0's below.

### Tests

All on one Windows machine with a Ryzen 5 5600G (6 cores, 12 threads).

**Correctness.**

| Check | Result |
|---|---|
| Test suite (`pytest tests`) | 339 passed |
| C++ against Python, random configs, the whole game compared after every step (`scripts/cpp_parity.py`) | 340 games, 72,431 steps, no divergence |
| C++ fast legal-action enumeration against the validate-every-candidate one (`_core.set_legal_check(True)`) | 16,753 random games, 8,008,936 decisions, no difference |
| New games before and after the map-generator speed-up | 2,400 games (6 presets, 5 map sizes, 2 to 6 players, 20 seeds each), byte-identical |
| Gymnasium and PettingZoo env episodes before and after the env speed-up | 10 configurations, both backends: every observation, reward, flag, info and mask identical |
| Against the reference engine whose rules v0.4.0 follows: the same games side by side with the same random legal moves, comparing legal moves, prices, attack previews, both seats' views, stars and income after every decision | 80 games in 16 settings, 154,820 decisions: 77 games never differed; the other 3 differ only in the resources an Aquarion Lost City seeds, which PolyGym does not model |

**Speed, the sanity check.** `python scripts/sanity_check.py --episodes 1000 --special-tribes`: episodes mix 2 to 4
players, special tribes, all six presets, 11×11 and 14×14 maps, and a 30-turn cut-off; the learner plays uniformly
random legal actions. A learner step includes everything the other seats do before the learner acts again.

| Opponents | Engine | Episodes | Crashes | Learner steps/s per core | Engine commands/s per core | Learner steps/s, all workers |
|---|---|---:|---:|---:|---:|---:|
| random | C++ | 1,000 | 0 | 5,640 | 16,507 | 34,770 (11 workers) |
| random | Python | 1,000 | 0 | 51 | 148 | 516 (11 workers) |
| `bot:normal` | C++ | 120 | 0 | 2,130 | 10,507 | 6,186 (11 workers) |
| `bot:normal` | Python | 120 | 0 | 17 | 85 | 156 (11 workers) |

The Python engine's resets now run the 50-candidate map fairness loop, which dominates its short episodes.

**Speed, the bare engine.** `python scripts/benchmark.py` (one core):

| | C++ | Python |
|---|---:|---:|
| Resets per second (11×11, 2 players) | 481 | 3.2 |
| Random-play steps per second (legal actions + step) | 54,964 | 229 |
| The same with a one-hot observation each step | 45,007 | 241 |
| Bot-vs-bot game turns per second (2 players, 14×14) | 575 | 3.2 |
| Bot game turns per second (4 players, 14×14) | 389 | 2.9 |

`VecEngine`, 256 games stepped together, random legal actions (resets included):

| Map | 1 thread | 6 threads | 12 threads |
|---|---:|---:|---:|
| 11×11, 2 players | 74,396 | 256,826 | 405,097 |
| 16×16, 4 players | 64,280 | 186,260 | 335,944 |

**Speed, the env.** Time per learner step of the Gymnasium env on one core (60 episodes, 2 to 4 players, 11×11 and
14×14, 30 turns), for a learner that reads `info["action_mask"]` and for one that calls `env.unwrapped.legal_actions()`:

| Opponents | Mask | `legal_actions()` |
|---|---:|---:|
| random | 81 µs | 63 µs |
| passive | 56 µs | 41 µs |
| `bot:normal` | 344 µs | (the bots' own decisions are about 85% of it) |

---

## v0.3.0

> These results were made with PolyGym 0.3.0's engine and envs: slower than v0.4.0's, with an observation that also
> showed things the game hides from a human player, an agent seat with handicap 0 (one star a turn less at its
> capital than a human player), PolyGym's own map seeding and some rules that v0.4.0 changed. They are not
> comparable with v0.4.0 results. The reinforcement-learning baselines were run with the sources of commit
> `3bfee72` (the v0.3.0 engine plus the baseline tooling).

### Reinforcement-learning baselines

All trained on one 6-core laptop CPU (no GPU) with `scripts/ppo_baselines.py`. Every number comes from that
script's evaluation files.

**The task.**

- 2 players, Imperius vs Bardur, 11×11 Lakes map, Domination, cut off at turn 30.
- The agent plays both seats during training (half the parallel games each) and alternates seats in evaluation.
- Evaluation: 50 games against each opponent, seeds 100000–100049, which training and checkpoint selection never
  use. Checkpoints are chosen on separate seeds (200000+, 30 games each against easy, normal and hard).
- Bot opponents keep their difficulty bonus (`bot:normal` +1 star per turn at the capital, more for hard and
  crazy). The learned agents never get one.

**Results.** Each cell: **won or led on score at the cut-off / lost** (eliminated, or the opponent won), over 50
games. Rows over several training seeds give the mean, with the range of the won-or-led rate in brackets; each
seed's checkpoint (at most 1M steps) is chosen on the selection seeds.

| Agent | random | bot:easy | bot:normal | bot:hard | bot:crazy |
|---|---:|---:|---:|---:|---:|
| Random legal moves | 46% / 0% | 0% / 58% | 0% / 96% | 0% / 98% | 0% / 100% |
| Passive (always ends turn) | 0% / 0% | 0% / 0% | 0% / 8% | 0% / 94% | 0% / 96% |
| PPO, no action mask (150k steps) | 0% / 0% | 0% / 0% | 0% / 8% | 0% / 92% | 0% / 96% |
| MaskablePPO, self-play (1M) | 80% / 0% | 4% / 14% | 0% / 42% | 0% / 100% | 0% / 100% |
| MaskablePPO vs bots, relative reward (1.25M) | 100% / 0% | 36% / 8% | 16% / 36% | 0% / 100% | 2% / 94% |
| MaskablePPO vs bots (≤1M; mean of 2 seeds) | 98% / 1% | 29% (20–38) / 0% | 14% (8–20) / 25% | 0% / 92% | 0% / 98% |
| Behaviour cloning of the expert (2M samples) | 98% / 0% | 40% / 8% | 10% / 20% | 8% / 40% | 2% / 72% |
| Cloning + MaskablePPO (≤1M; mean of 3 seeds) | 99% / 1% | 75% (72–76) / 9% | 50% (44–60) / 23% | 28% (16–36) / 51% | 11% (2–16) / 73% |
| **Cloning + MaskablePPO (2.5M; best of 3M; 1 seed)** | **100% / 0%** | **88% / 6%** | **70% / 14%** | **38% / 46%** | **16% / 64%** |
| Expert: the bot's decisions, no bonus stars | 100% / 0% | 66% / 2% | 42% / 12% | 24% / 18% | 6% / 48% |
| bot:easy | 100% / 0% | 50% / 22% | 34% / 30% | 16% / 36% | 4% / 64% |
| bot:normal | 100% / 0% | 74% / 6% | 56% / 8% | 30% / 20% | 6% / 46% |
| bot:hard | 100% / 0% | 94% / 0% | 74% / 6% | 40% / 10% | 20% / 28% |
| bot:crazy | 100% / 0% | 98% / 2% | 90% / 0% | 74% / 2% | 56% / 14% |

Per seed (won or led / lost, 50 games per cell):

| Run | random | bot:easy | bot:normal | bot:hard | bot:crazy |
|---|---:|---:|---:|---:|---:|
| MaskablePPO vs bots, seed 0 (1M of 3M) | 98% / 0% | 38% / 0% | 20% / 38% | 0% / 96% | 0% / 98% |
| MaskablePPO vs bots, seed 1 (1M) | 98% / 2% | 20% / 0% | 8% / 12% | 0% / 88% | 0% / 98% |
| Cloning + MaskablePPO, seed 0 (1M) | 98% / 2% | 76% / 14% | 60% / 24% | 36% / 50% | 14% / 66% |
| Cloning + MaskablePPO, seed 1 (1M) | 100% / 0% | 76% / 2% | 46% / 22% | 16% / 62% | 2% / 86% |
| Cloning + MaskablePPO, seed 2 (750k) | 98% / 0% | 72% / 10% | 44% / 24% | 32% / 42% | 16% / 66% |

Seeds agree against random and `bot:easy` and spread widely against the stronger bots (16–36% won or led against
`bot:hard` for cloning + PPO), so single runs should be read with that spread in mind.

**What we learned.**

1. **The action mask is essential.** Without it, only about 100 of the 94,142 action ids are legal at any time,
   so the agent ends its turn almost every step and plays like the passive baseline.
2. **PPO from scratch learns an economy but not war.** Against a mix of bots it improves until about 1M steps and
   then plateaus below `bot:easy`'s level (won or led in 29% of games against `bot:easy` over two seeds, where
   `bot:easy` against itself manages 50%). Another 2M steps at a lower learning rate did not help, and with the
   original learning rate it regressed (the 1.25M checkpoint lost badly to bots it had beaten). It almost never
   conquers anyone (1 outright win in 250 games) and is overrun by `bot:hard`.
3. **Rewarding damage to the opponent did not fix that.** A relative reward (my score change minus the
   opponent's, ±5 for a win or loss, ±1 for leading at the cut-off) made the agent no better and, with longer
   training, worse.
4. **Self-play is weaker than playing the bots** at this budget: its own past selves never attack the way the
   bots do.
5. **Imitation first, then RL, works best.** Cloning the bot's decisions gives an agent that fights and conquers
   (28 outright wins against random) but builds less economy. PPO starting from that clone reaches about
   `bot:normal`'s level on won-or-led rates after 1M steps (75 / 50 / 28% against easy / normal / hard over three
   seeds, where `bot:normal` scores 74 / 56 / 30%) and beats the expert it was cloned from (66 / 42 / 24%).
   Continued to 3M steps (learning rate 1e-4), its best checkpoint (2.5M, chosen on held-out seeds) is close to
   `bot:hard` on won-or-led rates (88 / 70 / 38% against easy / normal / hard, where `bot:hard` scores 94 / 74 /
   40%), although it is eliminated more often than `bot:hard` is. It plays without the bonus stars every bot
   opponent gets. The training reward swung between about 4.7 and 6.9 over those 2M steps, and the final
   checkpoint was worse than the 2.5M one, so checkpoint selection matters.
6. **It still does not conquer.** After PPO the agent plays for the lead at turn 30 rather than for elimination: 0
   outright wins against the bots. The reward pays for score growth; a win bonus that matters, or longer games, is
   the obvious next experiment.

**How it was trained on a CPU.** The default `MultiInputPolicy` ends in a fully connected layer with one output per
action id: about 35M weights, nearly all of them in that layer, training at about 15 steps per second on this CPU.
`polygym.rl.MapPolicy` keeps the board's shape instead (0.26M weights):

- a small residual CNN over the map, with dilations 1, 2, 4, 1 so that every tile sees the 8-tile action reach,
  and the global features added to every tile;
- each per-tile action block (move, attack, unit actions, upgrade, train, build, destroy) is a 1×1 convolution;
  moves and attacks also add a learned value of the target tile; the rest (research, diplomacy, city rewards, peace
  answers, end turn) comes from a pooled summary;
- it is **sparse**: it computes logits, sampling, log-probabilities and entropy over the legal ids only, never the
  full 94,142-wide vector. `SparseMaskDictRolloutBuffer` stores each step's legal ids instead of a float mask
  (376 KB per step in sb3-contrib's buffer).

Training then ran at 250–300 steps per second: about an hour per million steps. Behaviour cloning
(`ppo_baselines.py bc`) asks the engine what the built-in bot would play in each state (`bot_command`) and trains
MapPolicy to pick that action among the legal ones, plus its value head on the game's return. The demonstrator
("expert") is the bot's decision logic in an ordinary seat: no bonus stars and no deliberate mistakes.
Demonstration games are generated on the fly by worker processes (about 0.2 s per game), so nothing is stored.
After 2M samples the clone picked the expert's exact action 58% of the time.

**Reproducing** (with the sources of commit `3bfee72`):

```bash
pip install -e ".[train]"
python scripts/ppo_baselines.py eval bot:normal --games 50                     # a reference row
python scripts/ppo_baselines.py train ppo_mask_bots --timesteps 1000000        # MaskablePPO vs the bot mix
python scripts/ppo_baselines.py bc bc_expert --samples 2000000                 # behaviour cloning
python scripts/ppo_baselines.py train bc_ppo --init runs/baselines/bc_expert/model.zip --timesteps 1000000 --lr 1e-4
python scripts/ppo_baselines.py train bc_ppo_long --init runs/baselines/bc_ppo/model.zip --timesteps 2000000 --lr 1e-4
python scripts/ppo_baselines.py eval runs/baselines/bc_ppo_long/checkpoints/ppo_2501472_steps.zip --games 50
python scripts/ppo_baselines.py table
```

Other runs: `--selfplay`, `--no-mask`, `--reward relative`. Checkpoints were saved every 250k steps and runs resume
with `--init <checkpoint>`. A checkpoint is picked with `eval <checkpoint> --tag sel --seed 200000` for each
candidate, then `select <run dir>`.

**Caveats.**

- Two or three training seeds for the headline methods and one for the other rows, 50 games per cell: a difference
  of a few games is noise, and seeds differ a lot against the stronger bots. Checkpoint selection (30 games against
  each of three bots) is noisy too: two checkpoints of the cloning + PPO run 1,500 steps apart scored 0.34 and 0.42.
- One map size, one tribe pair, two players, 30 turns. Other settings need their own runs.
- All of this is CPU-sized: a 0.26M-weight network and 1–3M steps. Larger networks and far more games need a GPU.

### The built-in opponents against each other

The arena's defaults: 2 players, Imperius vs Bardur, 11×11 Lakes, domination, 30-turn cut-off, seats alternating,
10 games per pairing. Each cell is the share of games the row player won or led at the cut-off.

| row vs column | bot:crazy | bot:hard | bot:normal | bot:easy | random | passive |
|---|---:|---:|---:|---:|---:|---:|
| **bot:crazy** | – | 80% | 90% | 90% | 100% | 100% |
| **bot:hard** | 20% | – | 80% | 100% | 100% | 100% |
| **bot:normal** | 10% | 20% | – | 80% | 100% | 100% |
| **bot:easy** | 10% | 0% | 20% | – | 100% | 100% |
| **random** | 0% | 0% | 0% | 0% | – | 100% |
| **passive** | 0% | 0% | 0% | 0% | 0% | – |

Every bot beat random play outright most of the time within 30 turns: `crazy` 10/10, `hard` 10/10, `normal` 9/10,
`easy` 4/10. Made with:

```bash
polygym-arena bot:crazy bot:hard bot:normal bot:easy random passive --games 10 --turns 30
```

### Claude against the built-in bots

Claude models played through the shell interface (`python -m polygym.llm.session`), each deciding every move
itself from what the commands show (no scripts, no hidden information). All games: 4 tribes, 14×14 Lakes,
Domination, cut off at turn 30, the same map (seed 7), with Claude as Imperius moving first. One game per row, so
these are anecdotes, not measurements.

**One Claude model against three `bot:normal` AIs.**

| Model | Place | Score | Cities | Kills | Best bot |
|---|---|---:|---:|---:|---|
| Claude Opus 5.5 | **1st** | 13,640 | 8 | 47 | 3,650 (2 bots eliminated by Opus) |
| Claude Sonnet 5.5 | **1st** | 6,165 | 4 | 33 | 5,755 |
| Claude Haiku 5.5 | 2nd | 4,380 | 1 | 10 | 8,500 |

**Opus, Sonnet, Haiku and one `bot:normal` in the same game.** Opus won by Domination on turn 28 (10,475 points,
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

A fairly experienced human Polytopia player beats the crazy bots most of the time; the strongest language model of
the time, at its highest effort, did not survive them. `bot:crazy` and `bot:normal` are the baselines to beat: an
agent that shows clear dominance over them, across seeds and tribes, is a real result.

### Performance and sanity tests

`python scripts/sanity_check.py --episodes 1000` on a 12-thread Windows machine, with episodes that mix 2 to 4
players, special tribes, all six presets, 11×11 and 14×14 maps, and a 30-turn cut-off:

| Opponents | Engine | Episodes | Crashes | Learner steps/s per core | Engine commands/s per core | Learner steps/s, all workers |
|---|---|---:|---:|---:|---:|---:|
| random | C++ | 1,000 | 0 | 3,808 | 11,383 | 29,209 (12 workers) |
| random | Python | 1,000 | 0 | 92 | 275 | 1,021 (12 workers) |
| `bot:normal` | C++ | 120 | 0 | 1,773 | 10,400 | 6,356 (11 workers) |
| `bot:normal` | Python | 120 | 0 | 15 | 88 | 107 (11 workers) |

On the bare engine API (`python scripts/benchmark.py`), one core ran about 43,000 random-play steps per second
(33,000 with an observation each step) and about 600 turns of bot-vs-bot play per second on a 14×14 map, against
440 steps and 4 turns per second in Python.
