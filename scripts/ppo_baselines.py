"""PPO baselines on PolyGym's standard task, trained on a CPU with the map-shaped policy (polygym.rl.MapPolicy).

Standard task: 2 players, Imperius vs Bardur, 11x11 Lakes, Domination, cut off at turn 30. Default reward = score
change / 1000 per step plus +1 / -1 for winning / losing (--reward relative: see _relative_reward). The learner plays both seats (half the parallel games
each), and every evaluation alternates seats.

    python scripts/ppo_baselines.py train ppo_mask_bots  --opponents random bot:easy bot:normal bot:hard --timesteps 3000000
    python scripts/ppo_baselines.py train ppo_selfplay   --selfplay --timesteps 2000000
    python scripts/ppo_baselines.py train ppo_no_mask    --opponents random bot:easy bot:normal bot:hard --no-mask --timesteps 300000
    python scripts/ppo_baselines.py eval  runs/baselines/ppo_mask_bots/model.zip --games 50
    python scripts/ppo_baselines.py eval  bot:normal --games 50          # a reference row
    python scripts/ppo_baselines.py table

Runs go under runs/baselines/<name>/: model.zip, checkpoints, progress.csv (SB3 logger), config.json; evaluations
write eval_<name>.json there (or under runs/baselines/reference/ for bots and simple policies).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TASK = dict(tribes=("imperius", "bardur"), map_width=11, map_preset="lakes", game_mode="domination", max_turns=30)
EVAL_OPPONENTS = ("random", "bot:easy", "bot:normal", "bot:hard", "bot:crazy")
ROOT = os.path.join("runs", "baselines")


# ---- training ---------------------------------------------------------------------------------------
def _relative_reward(env, win_bonus=5.0, cutoff_bonus=1.0):
    """Reward = (my score change - best opponent's score change) / 1000 per step, so taking an opponent's city
    pays twice and losing one costs twice; at the end +-win_bonus for a win / loss and +-cutoff_bonus for leading
    / trailing at the turn cut-off (the env's own reward gives nothing at the cut-off)."""
    import gymnasium as gym

    class RelativeReward(gym.Wrapper):
        def _scores(self):
            e = self.env.unwrapped.engine
            me = self.env.unwrapped.learner_id
            others = [e.score(p) for p in range(1, e.n_players + 1) if p != me]
            return e.score(me), max(others)

        def reset(self, **kw):
            out = self.env.reset(**kw)
            self._last = self._scores()
            return out

        def step(self, action):
            obs, _, term, trunc, info = self.env.step(action)
            mine, theirs = self._scores()
            r = ((mine - self._last[0]) - (theirs - self._last[1])) / 1000.0
            self._last = (mine, theirs)
            if term:
                e, me = self.env.unwrapped.engine, self.env.unwrapped.learner_id
                r += win_bonus if e.winner() == me and e.is_alive(me) else -win_bonus
            elif trunc:
                r += cutoff_bonus if mine > theirs else -cutoff_bonus
            return obs, r, term, trunc, info

    return RelativeReward(env)


def _env_fn(opponent, seat, masked, reward="score"):
    def make():
        from stable_baselines3.common.monitor import Monitor
        from polygym.envs.gym_env import PolytopiaEnv
        env = PolytopiaEnv(tribes=TASK["tribes"], map_width=TASK["map_width"], map_preset=TASK["map_preset"],
                           game_mode=TASK["game_mode"], max_turns=TASK["max_turns"], learner_seat=seat,
                           opponents=opponent, reward_mode="score",
                           invalid_action="raise" if masked else "end_turn", render_mode=None)
        if reward == "relative":
            env = _relative_reward(env)
        return Monitor(env)
    return make


def train(args):
    import torch as th
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv
    from polygym.policies import OpponentPool, SB3Policy, load_policy
    from polygym.rl import MapPolicy, SparseMaskDictRolloutBuffer

    out = os.path.join(ROOT, args.name)
    os.makedirs(out, exist_ok=True)
    th.set_num_threads(args.threads)
    masked = not args.no_mask

    pool = None
    if args.selfplay:
        pool = OpponentPool(["random"], seed=args.seed, latest_weight=args.latest_weight)
        opponents = [pool.spawn(seed=args.seed + i) for i in range(args.n_envs)]
    else:
        opponents = [args.opponents[i % len(args.opponents)] for i in range(args.n_envs)]
    # every opponent meets the learner from both seats: seat alternates with each pass over the opponent list
    k = 1 if args.selfplay else len(args.opponents)
    fns = [_env_fn(opponents[i], (i // k) % 2, masked, args.reward) for i in range(args.n_envs)]
    venv = DummyVecEnv(fns)
    venv.seed(args.seed)

    kw = dict(n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs, learning_rate=args.lr,
              gamma=args.gamma, gae_lambda=0.95, ent_coef=args.ent_coef, clip_range=0.2, target_kl=args.target_kl,
              seed=args.seed, device="cpu", verbose=1,
              policy_kwargs=dict(channels=args.channels, hidden=args.hidden))
    if masked:
        kw["rollout_buffer_class"] = SparseMaskDictRolloutBuffer
    if args.init:
        model = MaskablePPO.load(args.init, env=venv, device="cpu", **{k: v for k, v in kw.items()
                                                                       if k not in ("policy_kwargs", "seed", "device")})
    else:
        model = MaskablePPO(MapPolicy, venv, **kw)
    csv = os.path.join(out, "progress.csv")
    if args.init and os.path.exists(csv):                     # resuming: keep the earlier part of the curve
        part = 1
        while os.path.exists(os.path.join(out, f"progress_part{part}.csv")):
            part += 1
        os.replace(csv, os.path.join(out, f"progress_part{part}.csv"))
    model.set_logger(configure(out, ["stdout", "csv"]))
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(dict({k: v for k, v in vars(args).items() if k != "fn"}, task=TASK, opponents_per_env=[str(o) if isinstance(o, str) else "self-play pool"
                                                                   for o in opponents]), fh, indent=1)

    class Snapshots(BaseCallback):
        """Self-play: every `every` steps, save the policy and add it to the opponent pool."""

        def __init__(self, every):
            super().__init__()
            self.every, self.next = every, every

        def _on_step(self):
            if pool is not None and self.num_timesteps >= self.next:
                self.next += self.every
                path = os.path.join(out, "pool", f"snap_{self.num_timesteps}.zip")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                self.model.save(path)
                pool.add(SB3Policy.load(path, deterministic=False))
                if len(pool.policies) > 1 + args.pool_size:          # keep "random" and the newest snapshots
                    del pool.policies[1]
                print(f"self-play pool: {len(pool.policies)} members (added {os.path.basename(path)})", flush=True)
            return True

    callbacks = [CheckpointCallback(save_freq=max(args.checkpoint_every // args.n_envs, 1),
                                    save_path=os.path.join(out, "checkpoints"), name_prefix="ppo")]
    if args.selfplay:
        callbacks.append(Snapshots(args.snapshot_every))
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=CallbackList(callbacks), use_masking=masked,
                reset_num_timesteps=args.init is None)
    model.save(os.path.join(out, "model.zip"))
    print(f"saved {out}/model.zip after {(time.time() - t0) / 3600:.2f} h", flush=True)
    venv.close()


# ---- evaluation -------------------------------------------------------------------------------------
class ExpertPolicy:
    """The built-in bot's decisions for any seat, played as action ids: with the seat's own handicap (an agent seat
    has the player default, 1; the v0.3.0 baselines in baselines.md were run when it was 0) and without noise.
    Commands outside the action space (StayCommand: a unit holds still) are
    applied directly. This is the demonstrator for behaviour cloning ("expert" in the tables)."""
    name = "expert"

    def __init__(self):
        from polygym.engine.codec import ActionCodec
        self.codecs = {}
        self.ActionCodec = ActionCodec

    def seed(self, seed):
        pass

    def command(self, engine, pid):
        """-> the action id the bot plays next, after applying any commands it plays outside the action space."""
        from polygym.engine.cpp_backend import command_from_tuple
        codec = self.codecs.setdefault(engine.map_width, self.ActionCodec(engine.map_width))
        for _ in range(1000):
            cmd = command_from_tuple(engine._e.bot_command(pid))
            try:
                return codec.encode(cmd)
            except ValueError:                                  # StayCommand
                engine.step_bot()
                if engine.is_terminal() or engine.is_truncated() or engine.current_player() != pid:
                    return None
        raise RuntimeError("the bot kept issuing commands outside the action space")

    def __call__(self, engine, pid):
        a = self.command(engine, pid)
        if a is None:                                           # cannot happen mid-turn; end the turn to be safe
            return int(engine.end_turn_action)
        return int(a)


def _agent(spec, masked):
    """A seat spec for arena.evaluate: bots and simple policies as given, models loaded (unmasked models get
    no mask, so an illegal choice becomes end turn, as in their training)."""
    if spec == "expert":
        return ExpertPolicy()
    if not spec.endswith(".zip"):
        return spec
    from sb3_contrib import MaskablePPO
    from polygym.policies import ObservationPolicy, SB3Policy
    model = MaskablePPO.load(spec, device="cpu")
    if masked:
        return SB3Policy(model, deterministic=True)
    return ObservationPolicy(lambda obs, mask: int(model.predict(obs, deterministic=True)[0]))


def _eval_one(job):
    spec, opponent, n_games, seed, masked = job
    import torch as th
    th.set_num_threads(1)
    from polygym.arena import evaluate
    t0 = time.time()
    res = evaluate(_agent(spec, masked), opponent, n_games=n_games, seed=seed, **TASK)
    return opponent, dict(games=res["games"], wins=res["wins"], leads=res["leads"], losses=res["losses"],
                          mean_score=res["mean_score"], mean_best_opponent_score=res["mean_best_opponent_score"],
                          truncated=sum(r.truncated for r in res["results"]), seconds=time.time() - t0)


def evaluate_spec(args):
    spec = args.spec
    masked = True
    if spec.endswith(".zip"):
        run_dir = os.path.dirname(os.path.abspath(spec))
        if os.path.basename(run_dir) in ("checkpoints", "pool"):   # a checkpoint: name it after its run
            run_dir = os.path.dirname(run_dir)
        cfg = os.path.join(run_dir, "config.json")
        if os.path.exists(cfg):
            masked = not json.load(open(cfg)).get("no_mask", False)
        stem = os.path.splitext(os.path.basename(spec))[0]
        name = os.path.basename(run_dir) + ("" if stem == "model" else "@" + stem.replace("ppo_", ""))
        out_dir = run_dir
    else:
        name = spec
        out_dir = os.path.join(ROOT, "reference")
    os.makedirs(out_dir, exist_ok=True)
    # split every opponent's games into chunks over worker processes (seeds stay those of one long run)
    chunk = max(args.games // args.chunks, 2) if args.chunks > 1 else args.games
    jobs = []
    for opp in args.opponents:
        for start in range(0, args.games, chunk):
            jobs.append((spec, opp, min(chunk, args.games - start), args.seed + start, masked))
    t0 = time.time()
    with Pool(args.workers) as p:
        parts = p.map(_eval_one, jobs)
    results = {}
    for opp, r in parts:
        acc = results.setdefault(opp, dict(games=0, wins=0, leads=0, losses=0, score_sum=0.0, opp_sum=0.0,
                                           truncated=0))
        for k in ("games", "wins", "leads", "losses", "truncated"):
            acc[k] += r[k]
        acc["score_sum"] += r["mean_score"] * r["games"]
        acc["opp_sum"] += r["mean_best_opponent_score"] * r["games"]
    for opp, acc in results.items():
        n = acc["games"]
        acc["mean_score"] = acc.pop("score_sum") / n
        acc["mean_best_opponent_score"] = acc.pop("opp_sum") / n
        acc["win_rate"], acc["lead_rate"], acc["loss_rate"] = acc["wins"] / n, acc["leads"] / n, acc["losses"] / n
        print(f"{name:>28s} vs {opp:<11s} won {acc['wins']:3d}/{n}  won or led {acc['leads']:3d}/{n}  "
              f"lost {acc['losses']:3d}  score {acc['mean_score']:6.0f} vs {acc['mean_best_opponent_score']:6.0f}")
    tag = f"_{args.tag}" if args.tag else ""
    path = os.path.join(out_dir, f"eval_{name.replace(':', '_')}{tag}.json")
    with open(path, "w") as fh:
        json.dump(dict(agent=name, spec=spec, masked=masked, task=TASK, seed=args.seed, tag=args.tag, results=results,
                       seconds=time.time() - t0), fh, indent=1)
    print(f"wrote {path} ({(time.time() - t0) / 60:.1f} min)")


# ---- behaviour cloning -------------------------------------------------------------------------------
BC_OPPONENTS = ("expert", "bot:easy", "bot:normal", "bot:hard", "bot:crazy")


def _demo_game(job):
    """Play one game with the expert in seat `seat` against `opponent` ("expert" = an expert in that seat too,
    recorded as well) and return samples: (sparse map, global, legal ids, action, return) per expert decision.
    Returns use the training reward (score change / 1000 per decision, +-1 at a win / loss) with gamma."""
    seed, seat, opponent, gamma = job
    from polygym.engine.api import EngineConfig, make_engine
    ctrl = ["agent", "agent"]
    if opponent != "expert":
        ctrl[1 - seat] = opponent
    e = make_engine(EngineConfig(tribes=TASK["tribes"], map_width=TASK["map_width"], map_preset=TASK["map_preset"],
                                 game_mode=TASK["game_mode"], max_turns=TASK["max_turns"], controllers=ctrl), "cpp")
    e.reset(seed)
    expert = ExpertPolicy()
    recorded = [seat + 1] if opponent != "expert" else [1, 2]
    traj = {p: [] for p in recorded}
    prev = {p: e.score(p) for p in recorded}
    while not e.is_terminal() and not e.is_truncated():
        pid = e.current_player()
        a = expert.command(e, pid)
        if a is None:
            continue
        o = e.observe(pid)
        m = o["map"]
        nz = np.flatnonzero(m)
        traj[pid].append([nz.astype(np.int32), m.ravel()[nz].astype(np.float16), o["global"].astype(np.float32),
                          e.get_legal_actions().astype(np.int32), int(a), 0.0])
        e.step(a)
        for p in recorded:                                      # credit score changes to the last decision
            sc = e.score(p)
            if traj[p] and sc != prev[p]:
                traj[p][-1][5] += (sc - prev[p]) / 1000.0
            prev[p] = sc
    out = []
    for p, t in traj.items():
        if not t:
            continue
        if e.is_terminal():
            t[-1][5] += 1.0 if (e.winner() == p and e.is_alive(p)) else -1.0
        g = 0.0
        for row in reversed(t):
            g = row[5] + gamma * g
            row[5] = g
        out.extend(tuple(r) for r in t)
    return out


def bc(args):
    """Behaviour cloning: MapPolicy learns to pick the expert's action among the legal ones (cross-entropy) and
    its value head the discounted return, from demonstration games generated on the fly by worker processes.
    Saves a MaskablePPO model.zip that `train --init` can fine-tune and `eval` can evaluate."""
    import random
    import torch as th
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from polygym.rl import MapPolicy

    out = os.path.join(ROOT, args.name)
    os.makedirs(out, exist_ok=True)
    th.set_num_threads(args.threads)
    th.manual_seed(args.seed)
    env = DummyVecEnv([_env_fn("random", 0, True)])
    model = MaskablePPO(MapPolicy, env, device="cpu", seed=args.seed, policy_kwargs=dict(channels=args.channels,
                                                                                           hidden=args.hidden))
    pol = model.policy
    opt = th.optim.Adam(pol.parameters(), lr=args.lr)
    shape = env.observation_space["map"].shape
    rng = random.Random(args.seed)
    def job(i):
        return (args.seed * 1_000_003 + i, i % 2, BC_OPPONENTS[(i // 2) % len(BC_OPPONENTS)], args.gamma)

    def demo_games(pool):
        """Results of demonstration games, at most 2 per worker in flight (Pool.imap would read the endless job
        list ahead and queue every finished game in memory while training falls behind)."""
        from collections import deque
        pending, i = deque(), 0
        while True:
            while len(pending) < 2 * args.workers:
                pending.append(pool.apply_async(_demo_game, (job(i),)))
                i += 1
            yield pending.popleft().get()
    buf, seen, step, t0 = [], 0, 0, time.time()
    log = open(os.path.join(out, "bc_progress.csv"), "w")
    log.write("samples,games,loss_pi,loss_v,accuracy,seconds\n")
    stats = []
    games = 0
    with Pool(args.workers) as pool:
        for samples in demo_games(pool):
            games += 1
            buf.extend(samples)
            if len(buf) > args.buffer:                       # keep a shuffled window of recent samples
                rng.shuffle(buf)
                del buf[:len(buf) - args.buffer]
            if len(buf) < args.batch_size * 8:
                continue
            for _ in range(max(1, len(samples) // args.batch_size)):     # roughly one pass per new sample
                batch = rng.sample(buf, args.batch_size)
                maps = np.zeros((len(batch), int(np.prod(shape))), dtype=np.float32)
                for i, b in enumerate(batch):
                    maps[i, b[0]] = b[1]
                width = max(len(b[3]) for b in batch)
                ids = np.full((len(batch), width), -1, dtype=np.int64)
                for i, b in enumerate(batch):
                    ids[i, :len(b[3])] = b[3]
                obs = {"map": th.as_tensor(maps.reshape(len(batch), *shape)),
                       "global": th.as_tensor(np.stack([b[2] for b in batch]))}
                acts = th.as_tensor([b[4] for b in batch])
                rets = th.as_tensor([b[5] for b in batch], dtype=th.float32)
                values, logp, _ = pol.evaluate_actions(obs, acts, th.as_tensor(ids))
                loss_pi = -logp.mean()
                loss_v = th.nn.functional.mse_loss(values.flatten(), rets)
                loss = loss_pi + args.vf_coef * loss_v
                opt.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                opt.step()
                with th.no_grad():                          # accuracy: does the argmax pick the expert's action?
                    heads, _ = pol._run(obs)
                    pred = pol._dist(heads, th.as_tensor(ids)).sample(deterministic=True)[0]
                stats.append((loss_pi.item(), loss_v.item(), (pred == acts).float().mean().item()))
                seen += len(batch)
                step += 1
                if step % 200 == 0:
                    lp, lv, acc = (float(np.mean([x[k] for x in stats])) for k in range(3))
                    stats = []
                    log.write(f"{seen},{games},{lp:.4f},{lv:.4f},{acc:.4f},{time.time() - t0:.0f}\n")
                    log.flush()
                    print(f"samples {seen:9d}  games {games:6d}  loss_pi {lp:.3f}  loss_v {lv:.3f}  "
                          f"accuracy {acc:.3f}  ({time.time() - t0:.0f}s)", flush=True)
                if step % 2000 == 0:
                    model.save(os.path.join(out, "checkpoints", f"bc_{seen}_samples.zip"))
            if seen >= args.samples:
                pool.terminate()
                break
    model.save(os.path.join(out, "model.zip"))
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(dict({k: v for k, v in vars(args).items() if k != "fn"}, task=TASK, demonstrator="expert",
                       opponents=BC_OPPONENTS), fh, indent=1)
    print(f"saved {out}/model.zip after {seen} samples from {games} games ({(time.time() - t0) / 60:.1f} min)")


# ---- checkpoint selection ----------------------------------------------------------------------------
def select(args):
    """Pick the checkpoint with the highest mean 'won or led' rate over the selection evaluations (eval --tag
    sel, on seeds the reported evaluation never uses) and print its path."""
    best = None
    for f in sorted(os.listdir(args.run_dir)):
        if f.startswith("eval_") and f.endswith(f"_{args.tag}.json"):
            r = json.load(open(os.path.join(args.run_dir, f)))
            rate = float(np.mean([x["lead_rate"] - 0.5 * x["loss_rate"] for x in r["results"].values()]))
            print(f"{r['agent']:>36s}  selection score {rate:.3f}", file=sys.stderr)
            if best is None or rate > best[0]:
                best = (rate, r["spec"])
    print(best[1])


# ---- table -------------------------------------------------------------------------------------------
def table(args):
    rows = []
    for d, _, files in os.walk(ROOT):
        for f in files:
            if f.startswith("eval_") and f.endswith(".json"):
                r = json.load(open(os.path.join(d, f)))
                if not r.get("tag"):                       # tagged runs (checkpoint selection) stay out of the table
                    rows.append(r)
    order = {"random": 0, "passive": 1, "bot:easy": 2, "bot:normal": 3, "bot:hard": 4, "bot:crazy": 5, "expert": 6}
    rows.sort(key=lambda r: (order.get(r["agent"], 10), r["agent"]))
    opps = [o for o in EVAL_OPPONENTS if any(o in r["results"] for r in rows)]
    head = "| Agent | " + " | ".join(f"vs {o}" for o in opps) + " |"
    lines = [head, "|---|" + "---:|" * len(opps)]
    for r in rows:
        cells = []
        for o in opps:
            x = r["results"].get(o)
            cells.append("" if x is None else f"{100 * x['win_rate']:.0f}% / {100 * x['lead_rate']:.0f}%")
        lines.append(f"| {r['agent']} | " + " | ".join(cells) + " |")
    print("Each cell: games won outright / won or leading on score at the turn-30 cut-off.\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("name")
    t.add_argument("--opponents", nargs="+", default=["random", "bot:easy", "bot:normal", "bot:hard"],
                   help="one per parallel env, cycled")
    t.add_argument("--selfplay", action="store_true", help="opponents: a pool of the agent's own past snapshots")
    t.add_argument("--snapshot-every", type=int, default=100_000)
    t.add_argument("--pool-size", type=int, default=10)
    t.add_argument("--latest-weight", type=float, default=0.5)
    t.add_argument("--reward", default="score", choices=["score", "relative"],
                   help="score: the env's own (score change, +-1 on a win / loss); relative: see _relative_reward")
    t.add_argument("--no-mask", action="store_true", help="ablation: no action mask; illegal picks end the turn")
    t.add_argument("--timesteps", type=int, default=1_000_000)
    t.add_argument("--n-envs", type=int, default=16)
    t.add_argument("--n-steps", type=int, default=192)
    t.add_argument("--batch-size", type=int, default=512)
    t.add_argument("--n-epochs", type=int, default=4)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--gamma", type=float, default=0.997)
    t.add_argument("--ent-coef", type=float, default=0.01)
    t.add_argument("--target-kl", type=float, default=0.05)
    t.add_argument("--channels", type=int, default=32)
    t.add_argument("--hidden", type=int, default=256)
    t.add_argument("--threads", type=int, default=6)
    t.add_argument("--checkpoint-every", type=int, default=250_000)
    t.add_argument("--init", default=None, help="continue from a model.zip or checkpoint (--timesteps = steps to add)")
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(fn=train)
    e = sub.add_parser("eval")
    e.add_argument("spec", help="a model.zip, or a seat spec such as random / passive / bot:normal")
    e.add_argument("--opponents", nargs="+", default=list(EVAL_OPPONENTS))
    e.add_argument("--games", type=int, default=50)
    e.add_argument("--seed", type=int, default=100_000, help="evaluation seeds start here (training never uses them)")
    e.add_argument("--workers", type=int, default=6)
    e.add_argument("--chunks", type=int, default=5, help="split each opponent's games into this many jobs")
    e.add_argument("--tag", default="", help="suffix for the result file; tagged results stay out of the table")
    e.set_defaults(fn=evaluate_spec)
    b = sub.add_parser("bc", help="behaviour cloning of the built-in bot's decisions")
    b.add_argument("name")
    b.add_argument("--samples", type=int, default=2_000_000)
    b.add_argument("--batch-size", type=int, default=256)
    b.add_argument("--buffer", type=int, default=100_000)
    b.add_argument("--lr", type=float, default=3e-4)
    b.add_argument("--vf-coef", type=float, default=0.5)
    b.add_argument("--gamma", type=float, default=0.997)
    b.add_argument("--channels", type=int, default=32)
    b.add_argument("--hidden", type=int, default=256)
    b.add_argument("--workers", type=int, default=3)
    b.add_argument("--threads", type=int, default=3)
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(fn=bc)
    se = sub.add_parser("select")
    se.add_argument("run_dir")
    se.add_argument("--tag", default="sel")
    se.set_defaults(fn=select)
    tb = sub.add_parser("table")
    tb.set_defaults(fn=table)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
