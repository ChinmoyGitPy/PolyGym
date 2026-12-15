"""Helpers to compare the Python and C++ engines state by state (used by tests/test_cpp_parity.py and
scripts/cpp_parity.py)."""
import random

import numpy as np


def _xy(c):
    return None if c is None else (int(c[0]), int(c[1]))


def _unit(u):
    if u is None:
        return None
    return dict(id=u.id, owner=int(u.owner), type=int(u.type), coordinates=_xy(u.coordinates), home=_xy(u.home),
                health=u.health, promotion_level=u.promotion_level, xp=u.xp, moved=bool(u.moved),
                attacked=bool(u.attacked), direction=int(u.direction), created_turn=u.created_turn,
                effects=sorted({int(e) for e in u.effects}), leader=u.leader, follower=u.follower,
                passenger=_unit(u.passenger), prev=_xy(u.previous_turn_end_coordinates))


def _improvement(i):
    if i is None:
        return None
    return dict(type=int(i.type), owner=i.owner, founder=i.founder, level=i.level, founded=i.founded, xp=i.xp,
                population=i.population, production=i.production, base_score=i.base_score,
                border_size=i.border_size, upgrade=i.upgrade, connected=i.connected_to_capital_of,
                rewards=sorted(int(r) for r in i.rewards), effects=sorted({int(e) for e in i.effects}))


def _opinions(p):
    mgr = getattr(p, "opinion_manager", None)
    if mgr is None:
        return None
    ops = [(int(oid), float(op.total), {k: float(v) for k, v in op.reasons.items()}) for oid, op in mgr.opinions.items()]
    return dict(clean_at=None if mgr.clean_at is None else tuple(mgr.clean_at), opinions=ops)


def canonical(st):
    """A plain, order-normalised description of a GameState (sets sorted, caches the C++ engine does not keep
    dropped) that two equal games produce identically."""
    tiles = []
    for t in st.map.tiles:
        tiles.append(dict(x=t.x, y=t.y, terrain=int(t.terrain), climate=int(t.climate), skin=int(t.skin),
                          effects=sorted({int(e) for e in t.effects}), altitude=t.altitude, owner=t.owner,
                          capital_of=t.capital_of, explorers=sorted(set(t.explorers)), ruling=_xy(t.ruling_city),
                          imp=_improvement(t.improvement), resource=int(t.resource) if t.resource else 0,
                          unit=_unit(t.unit), road=bool(t.has_road), route=bool(t.has_route),
                          had_route=bool(t.had_route), bridge_h=bool(t.bridge_horizontal),
                          lpc=t.last_population_check, ap=t.available_population))
    players = []
    for p in st.players:
        players.append(dict(id=p.id, tribe=int(p.tribe), auto_play=bool(p.auto_play), start=_xy(p.start_tile),
                            climate=p.climate, skin=p.skin, handicap=p.handicap,
                            techs=[int(x) for x in p.available_tech],
                            tasks=[(int(k.type), bool(k.started), bool(k.completed), k.counter) for k in p.tasks],
                            known=list(p.known_players),
                            unique=sorted({int(x) for x in p.built_unique_improvements}),
                            relations={int(k): (int(r.state), r.last_attack_turn, r.embassy_level,
                                                r.last_peace_broken_turn, r.first_meet, r.embassy_build_turn,
                                                r.previous_attack_turn) for k, r in p.relations.items()},
                            messages=[(int(m.type), m.sender) for m in p.messages], currency=p.currency,
                            score=p.score, cities=p.cities, kills=p.kills, casualties=p.casualties,
                            wipe_outs=p.wipe_outs, killer=p.killer_id, killed_turn=p.killed_turn,
                            wiped_at=p.wiped_at_command_index, opinions=_opinions(p)))
    return dict(version=st.version, seed=st.seed, turn=st.current_turn, cpi=st.current_player_index,
                unit_id=st.current_unit_id, state=int(st.state), width=st.map.width, height=st.map.height,
                current_command=st.current_command, commands=len(st.command_stack),
                triggers=[(t.player_id, int(t.type), _xy(t.coordinates), t.opponent_id) for t in st.pending_triggers],
                flag=bool(st.flag_update_routes), winner=getattr(st, "winner_id", None), tiles=tiles,
                players=players)


def first_difference(a, b, path="state"):
    """Path and values of the first difference between two canonical dumps, or None."""
    if type(a) != type(b):
        return f"{path}: {a!r} != {b!r}"
    if isinstance(a, dict):
        for k in a:
            if k not in b:
                return f"{path}.{k}: missing on the right"
            d = first_difference(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        for k in b:
            if k not in a:
                return f"{path}.{k}: missing on the left"
        return None
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}: {a!r} != {b!r}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if a != b and not (isinstance(a, float) and a != a and b != b):
        return f"{path}: {a!r} != {b!r}"
    return None


def state_difference(py_engine, cpp_engine):
    from polygym.engine.cpp_backend import state_from_dump
    return first_difference(canonical(py_engine._state), canonical(state_from_dump(cpp_engine._e.dump_state())))


def engine_difference(py_engine, cpp_engine, observe=True):
    """First difference in anything the engine API exposes (and the full state), or None."""
    for name in ("current_player", "turn", "is_terminal", "is_truncated", "winner"):
        a, b = getattr(py_engine, name)(), getattr(cpp_engine, name)()
        if a != b:
            return f"{name}: {a!r} != {b!r}"
    for pid in py_engine.player_ids:
        for name in ("is_alive", "score", "stars"):
            a, b = getattr(py_engine, name)(pid), getattr(cpp_engine, name)(pid)
            if a != b:
                return f"{name}({pid}): {a!r} != {b!r}"
    d = state_difference(py_engine, cpp_engine)
    if d:
        return d
    ma, mb = py_engine.action_mask(), cpp_engine.action_mask()
    if not np.array_equal(ma, mb):
        only_py = [py_engine.describe_action(int(i)) for i in np.flatnonzero(ma & ~mb)[:5]]
        only_cpp = [cpp_engine.describe_action(int(i)) for i in np.flatnonzero(mb & ~ma)[:5]]
        return f"action mask differs: python only {only_py}, cpp only {only_cpp}"
    if observe:
        for pid in py_engine.player_ids:
            oa, ob = py_engine.observe(pid), cpp_engine.observe(pid)
            for k in oa:
                if oa[k].dtype != ob[k].dtype or oa[k].shape != ob[k].shape or not np.array_equal(oa[k], ob[k]):
                    return f"observe({pid})[{k!r}] differs"
        for pid in py_engine.player_ids:
            if py_engine.render(pid) != cpp_engine.render(pid):
                return f"render({pid}) differs"
    return None


def play_both(config, seed, n_steps, policy_seed=0, check_every=1, observe=True, bot_share=0.0):
    """Reset both engines with `seed`, play `n_steps` random legal actions (or, with probability `bot_share`,
    the built-in bot's move), comparing after every `check_every` steps. Returns (steps played, difference)."""
    from polygym.engine.api import PyEngine
    from polygym.engine.cpp_backend import CppEngine
    py, cpp = PyEngine(config), CppEngine(config)
    py.reset(seed)
    cpp.reset(seed)
    d = engine_difference(py, cpp, observe)
    if d:
        return 0, f"after reset: {d}"
    rng = random.Random(policy_seed)
    for i in range(n_steps):
        if py.is_terminal() or py.is_truncated():
            return i, None
        if bot_share and rng.random() < bot_share:
            a_cmd, b_cmd = py.bot_action_command(), cpp.bot_action_command()
            if a_cmd != b_cmd:
                return i, f"bot command: {a_cmd} != {b_cmd}"
            py.step_bot()
            cpp.step_bot()
            what = a_cmd
        else:
            legal = py.get_legal_actions()
            a = int(legal[rng.randrange(len(legal))])
            what = py.describe_action(a)
            py.step(a)
            cpp.step(a)
        if (i + 1) % check_every == 0:
            d = engine_difference(py, cpp, observe)
            if d:
                return i + 1, f"after step {i + 1} ({what}): {d}"
    return n_steps, None
