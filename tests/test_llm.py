"""LLM play (polygym.llm): the text interface, LLMPolicy and the Claude adapter, with fake models (no API calls)."""
import json
import random
import re
from types import SimpleNamespace

import pytest

from polygym import EngineConfig, make_engine
from polygym.arena import play_game
from polygym.llm import (AnthropicLLM, LLMPolicy, LLMRefusal, build_prompt, describe_action, describe_state,
                         format_actions, legal_actions, parse_reply)
from polygym.llm.agent import REPLY_SCHEMA


def _random_steps(engine, rng, n):
    for _ in range(n):
        if engine.is_terminal() or engine.is_truncated():
            return
        legal = engine.get_legal_actions()
        yield legal
        others = [a for a in legal if a != engine.end_turn_action]
        engine.step(int(rng.choice(others)) if others and rng.random() < 0.85 else int(engine.end_turn_action)
                    if engine.end_turn_action in legal else int(legal[0]))


@pytest.mark.parametrize("tribes", [("imperius", "bardur"), ("polaris", "aquarion", "cymanti"),
                                    ("xinxi", "elyrion", "luxidoor", "kickoo")])
def test_every_legal_action_has_a_description(tribes, backend):
    e = make_engine(EngineConfig(tribes=tribes, map_width=12), backend)
    e.reset(7)
    rng = random.Random(3)
    for legal in _random_steps(e, rng, 120):
        st = e._state
        pid = e.current_player()
        pairs = legal_actions(e, pid, st)
        assert [a for a, _ in pairs] == [int(a) for a in legal]
        assert all(text and not text.startswith(("MoveCommand", "AttackCommand")) for _, text in pairs)
        listed = [int(x) for x in re.findall(r"\[(\d+)\]", format_actions(e, pid, st))]
        assert sorted(listed) == sorted(int(a) for a in legal)
        assert describe_action(e, int(legal[0]), pid, st)
        text = describe_state(e, pid, st)
        assert f"You are player {pid}" in text and "Map (" in text


def test_text_is_the_same_on_both_backends():
    from polygym.engine.api import cpp_available
    if not cpp_available():
        pytest.skip("C++ engine not built")
    cfg = EngineConfig(tribes=("oumaji", "hoodrick"), controllers=("agent", "bot:normal"))
    a, b = make_engine(cfg, "python"), make_engine(cfg, "cpp")
    a.reset(2)
    b.reset(2)
    rng = random.Random(0)
    for _ in range(30):
        assert build_prompt(a, 1, "plan", ["x"]) == build_prompt(b, 1, "plan", ["x"])
        legal = a.get_legal_actions()
        act = int(rng.choice(legal))
        a.step(act)
        b.step(act)


def test_parse_reply():
    assert parse_reply('{"action": 12, "notes": "go north"}') == (12, "go north")
    assert parse_reply('Sure! {"action": 7, "notes": ""} ok') == (7, "")
    assert parse_reply("42") == (42, "")
    assert parse_reply("I pick action 99.") == (99, "")
    assert parse_reply("no idea") == (None, "")
    assert parse_reply(None) == (None, "")


class GreedyFakeLLM:
    """Reads the ids from the prompt and prefers capturing, then training, building, research, moves."""
    model = "fake"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.prompts = []

    def __call__(self, system, prompt):
        assert "Answer with JSON only" in system
        self.prompts.append(prompt)
        lines = re.findall(r"\[(\d+)\] (.*)", prompt)
        for word in ("capture", "examine", "train", "build", "research", "attack", "move"):
            options = [int(a) for a, text in lines if text.startswith(word) or f": {word}" in text]
            if options and self.rng.random() < 0.8:
                return json.dumps({"action": self.rng.choice(options), "notes": f"doing {word}"})
        return json.dumps({"action": int(lines[-1][0]), "notes": "ending"})


def test_llm_policy_plays_a_whole_game_against_the_bot():
    llm = GreedyFakeLLM()
    pol = LLMPolicy(llm, max_actions_per_turn=15)
    r = play_game([pol, "bot:easy"], seed=1, max_turns=6)
    assert r.turns >= 6 or r.winner
    assert pol.calls >= 6 and pol.illegal == 0 and pol.errors == 0
    assert pol.log and all(d.legal for d in pol.log)
    assert any("Your notes from your previous decision: doing" in p for p in llm.prompts)
    assert any("Your recent actions" in p for p in llm.prompts)


def test_bad_replies_are_retried_then_the_turn_ends():
    e = make_engine(EngineConfig(controllers=("agent", "bot:easy")))
    e.reset(0)
    replies = iter(["nonsense", '{"action": -5, "notes": ""}'])
    pol = LLMPolicy(lambda s, p: next(replies), retries=1)
    a = pol(e, 1)
    assert a == e.end_turn_action and pol.illegal == 1 and pol.calls == 2

    legal = [int(x) for x in e.get_legal_actions() if x != e.end_turn_action]
    replies2 = iter(["nonsense", json.dumps({"action": legal[0], "notes": "second try"})])
    pol2 = LLMPolicy(lambda s, p: next(replies2), retries=1)
    assert pol2(e, 1) == legal[0] and pol2.illegal == 0 and pol2.notes == "second try"

    def broken(system, prompt):
        raise ConnectionError("offline")
    pol3 = LLMPolicy(broken)
    assert pol3(e, 1) == e.end_turn_action and pol3.errors == 1


def test_action_cap_ends_the_turn_without_asking():
    e = make_engine(EngineConfig())
    e.reset(0)
    calls = []

    def llm(system, prompt):
        calls.append(1)
        ids = [int(x) for x in re.findall(r"\[(\d+)\] (?!end your turn)", prompt)]
        return json.dumps({"action": ids[0], "notes": ""})
    pol = LLMPolicy(llm, max_actions_per_turn=2)
    for _ in range(3):
        a = pol(e, 1)
        e.step(a)
        if e.current_player() != 1:
            break
    assert len(calls) <= 2


# ---- the Claude adapter, with a stand-in client --------------------------------------------------------------
class FakeMessages:
    def __init__(self, text='{"action": 3, "notes": "hi"}', stop_reason="end_turn"):
        self.text, self.stop_reason, self.calls = text, stop_reason, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self.text)]
        usage = SimpleNamespace(input_tokens=900, output_tokens=40, cache_read_input_tokens=0)
        return SimpleNamespace(content=content, stop_reason=self.stop_reason, stop_details=None, usage=usage)


def _fake_client(**kw):
    m = FakeMessages(**kw)
    return SimpleNamespace(messages=m, beta=SimpleNamespace(messages=m)), m


def test_anthropic_adapter_request():
    client, m = _fake_client()
    llm = AnthropicLLM(client=client, effort="low")
    assert llm("SYSTEM", "PROMPT") == '{"action": 3, "notes": "hi"}'
    req = m.calls[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": REPLY_SCHEMA}}
    assert req["messages"] == [{"role": "user", "content": "PROMPT"}]
    assert req["system"][0]["text"] == "SYSTEM"
    assert req["betas"] == ["server-side-fallback-2026-07-01"] and req["extra_body"] == {"fallbacks": "default"}
    assert llm.usage["requests"] == 1 and llm.usage["input_tokens"] == 900

    client2, m2 = _fake_client()
    AnthropicLLM(client=client2, fallbacks=None)("S", "P")
    assert "betas" not in m2.calls[0] and "extra_body" not in m2.calls[0]


def test_refusals_fall_back_to_ending_the_turn():
    client, _ = _fake_client(stop_reason="refusal")
    llm = AnthropicLLM(client=client)
    with pytest.raises(LLMRefusal):
        llm("S", "P")
    e = make_engine(EngineConfig())
    e.reset(0)
    pol = LLMPolicy(llm)
    assert pol(e, 1) == e.end_turn_action and pol.errors == 1


def test_llm_spec(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: _fake_client()[0])
    from polygym.policies import load_policy
    pol = load_policy("llm:claude-sonnet-5-5:low")
    assert isinstance(pol, LLMPolicy) and pol.llm.model == "claude-sonnet-5-5" and pol.llm.effort == "low"
    assert load_policy("llm").llm.model == "claude-opus-5-5"
