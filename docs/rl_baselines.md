# Reinforcement-learning baselines

First baselines for PolyGym's standard task, all trained on one 6-core laptop CPU (no GPU), with
`scripts/ppo_baselines.py`. Every number below comes from that script's evaluation files.

> These runs used the observation of PolyGym 0.3.0, which also showed some things the game hides from a player:
> resources not yet revealed by the player's technologies or under a building, other players' units' moved and
> attacked flags and the unit a ship carries, and whether other players' cities are connected to their capital.
> The observation now shows only what the player's screen shows (see the changelog); the agents have not been
> retrained on it yet, and models trained before the change see a different input after it.

## The task

- 2 players, Imperius vs Bardur, 11×11 Lakes map, Domination, cut off at turn 30.
- The agent plays both seats during training (half the parallel games each) and alternates seats in evaluation.
- Evaluation: 50 games against each opponent, seeds 100000–100049, which training and checkpoint selection never
  use. Checkpoints are chosen on separate seeds (200000+, 30 games each against easy, normal and hard).
- Bot opponents keep their difficulty bonus (`bot:normal` +1 star per turn at the capital, more for hard and
  crazy). The learned agents never get one.

## Results

Each cell: **won or led on score at the cut-off / lost** (eliminated, or the opponent won), over 50 games. Rows
over several training seeds give the mean, with the range of the won-or-led rate in brackets; each seed's
checkpoint (at most 1M steps) is chosen on the selection seeds. The per-seed results are below.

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

### Per seed

Won or led / lost, 50 games per cell.

| Run | random | bot:easy | bot:normal | bot:hard | bot:crazy |
|---|---:|---:|---:|---:|---:|
| MaskablePPO vs bots, seed 0 (1M of 3M) | 98% / 0% | 38% / 0% | 20% / 38% | 0% / 96% | 0% / 98% |
| MaskablePPO vs bots, seed 1 (1M) | 98% / 2% | 20% / 0% | 8% / 12% | 0% / 88% | 0% / 98% |
| Cloning + MaskablePPO, seed 0 (1M) | 98% / 2% | 76% / 14% | 60% / 24% | 36% / 50% | 14% / 66% |
| Cloning + MaskablePPO, seed 1 (1M) | 100% / 0% | 76% / 2% | 46% / 22% | 16% / 62% | 2% / 86% |
| Cloning + MaskablePPO, seed 2 (750k) | 98% / 0% | 72% / 10% | 44% / 24% | 32% / 42% | 16% / 66% |

Seeds agree against random and `bot:easy` and spread widely against the stronger bots (16–36 % won or led against
`bot:hard` for cloning + PPO), so single runs should be read with that spread in mind.

## What we learned

1. **The action mask is essential.** Without it, only about 100 of the 94,142 action ids are legal at any time,
   so the agent ends its turn almost every step and plays like the passive baseline.
2. **PPO from scratch learns an economy but not war.** Against a mix of bots it improves until about 1M steps and
   then plateaus below `bot:easy`'s level (won or led in 29 % of games against `bot:easy` over two seeds, where
   `bot:easy` against itself manages 50 %). Another 2M steps at a lower learning rate did not help, and with the original
   learning rate it regressed (the 1.25M checkpoint lost badly to bots it had beaten). It almost never
   conquers anyone (1 outright win in 250 games) and is overrun by `bot:hard`.
3. **Rewarding damage to the opponent did not fix that.** A relative reward (my score change minus the
   opponent's, ±5 for a win or loss, ±1 for leading at the cut-off) made the agent no better and, with longer
   training, worse.
4. **Self-play is weaker than playing the bots** at this budget: its own past selves never attack the way the
   bots do.
5. **Imitation first, then RL, works best.** Cloning the bot's decisions gives an agent that fights and
   conquers (28 outright wins against random) but builds less economy. PPO starting from that clone
   reaches about `bot:normal`'s level on won-or-led rates after 1M steps (75 / 50 / 28 % against easy / normal /
   hard over three seeds, where `bot:normal` scores 74 / 56 / 30 %) and beats the expert it was cloned from
   (66 / 42 / 24 %). Continued to 3M steps (learning rate 1e-4), its best checkpoint (2.5M, chosen on held-out seeds) is
   close to `bot:hard` on won-or-led rates (88 / 70 / 38 % against easy / normal / hard, where `bot:hard` scores
   94 / 74 / 40 %), although it is eliminated more often than `bot:hard` is. It plays without the bonus stars
   every bot opponent gets. The training reward swung between about 4.7 and 6.9 over those 2M steps, and the
   final checkpoint was worse than the 2.5M one, so checkpoint selection matters.
6. **It still does not conquer.** After PPO the agent plays for the lead at turn 30 rather than for
   elimination: 0 outright wins against the bots. The reward pays for score growth; a win bonus that
   matters, or longer games, is the obvious next experiment.

## How it is trained on a CPU

The default `MultiInputPolicy` ends in a fully connected layer with one output per action id: about 35M
weights, nearly all of them in that layer. It trains at about 15 steps per second on this CPU.
`polygym.rl.MapPolicy` keeps the board's shape instead (0.26M weights):

- a small residual CNN over the map, with dilations 1, 2, 4, 1 so that every tile sees the 8-tile action
  reach, and the global features added to every tile;
- each per-tile action block (move, attack, unit actions, upgrade, train, build, destroy) is a 1×1 convolution;
  moves and attacks also add a learned value of the target tile; the rest (research, diplomacy, city rewards,
  peace answers, end turn) comes from a pooled summary;
- it is **sparse**: it computes logits, sampling, log-probabilities and entropy over the legal ids only, never the
  full 94,142-wide vector. `SparseMaskDictRolloutBuffer` stores each step's legal ids instead of a float mask
  (376 KB per step in sb3-contrib's buffer).

Training then runs at 250–300 steps per second: about an hour per million steps.

Behaviour cloning (`ppo_baselines.py bc`) asks the engine what the built-in bot would play in each state
(`bot_command`) and trains MapPolicy to pick that action among the legal ones, plus its value head on the
game's return. The demonstrator ("expert") is the bot's decision logic in an ordinary seat: no bonus stars and
no deliberate mistakes. Demonstration games are generated on the fly by worker processes (about 0.2 s per game),
so nothing is stored. After 2M samples the clone picks the expert's exact action 58% of the time.

## Reproducing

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

Other runs: `--selfplay`, `--no-mask`, `--reward relative`. Checkpoints are saved every 250k steps and runs resume
with `--init <checkpoint>`. Pick a checkpoint with `eval <checkpoint> --tag sel --seed 200000` for each
candidate, then `select <run dir>`.

## Caveats

- Two or three training seeds for the headline methods and one for the other rows, 50 games per cell: a difference
  of a few games is noise, and seeds differ a lot against the stronger bots. Checkpoint selection
  (30 games against each of three bots) is noisy too: two checkpoints of the cloning + PPO run 1,500 steps apart
  scored 0.34 and 0.42.
- One map size, one tribe pair, two players, 30 turns. Other settings need their own runs.
- All of this is CPU-sized: a 0.26M-weight network and 1–3M steps. Larger networks and far more games need a
  GPU.
