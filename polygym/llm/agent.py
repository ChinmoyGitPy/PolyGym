"""An LLM that plays a seat: each decision, the model reads the game as text and picks one legal action id.

    from polygym.llm import LLMPolicy, AnthropicLLM
    from polygym.arena import play_game

    play_game([LLMPolicy(AnthropicLLM()), "bot:normal"], max_turns=20, replay="llm_game.html")

`LLMPolicy` works with any model: pass `llm`, a callable `llm(system: str, prompt: str) -> str`. The reply should
be JSON `{"action": <id>, "notes": "<plan for later>"}`; a bare id also works. `AnthropicLLM` is the built-in
adapter for Claude (pip install "polygym[llm]").
"""
import json
import re
from dataclasses import dataclass
from typing import Callable, List, Optional

from .text import describe_action, describe_state, format_actions

SYSTEM_PROMPT = """You are playing a turn-based 4X strategy game (a re-implementation of The Battle of Polytopia) \
against other players. You play one action at a time: each message shows the game from your side and the list \
of your legal actions, and you answer with the id of the action to take next. After it is applied you are asked \
again, until you end your turn.

How the game works:
- Stars are the currency. Each city produces stars at the start of your turn; spend them on units, buildings \
and technologies.
- Each unit can move and attack once per turn (a few unit types can attack after moving or move after \
attacking). Units that start their turn in a city or on your land can recover health instead of acting.
- Cities grow: population from buildings (farms, fishing, hunting, mines, ...) and connections levels them up, \
and each level gives a reward choice, more production and support for more units. A city supports level + 1 \
units.
- To take a city or an unclaimed village, move a unit into it and use "capture" on your next turn (the unit \
must not have moved or attacked). Enemy units next to a tile stop movement (zone of control).
- Technologies unlock units, buildings and movement (e.g. climbing for mountains, sailing for ocean). Tech \
costs grow with your number of cities.
- Combat damage depends on attack, defence, health and terrain/city defence bonuses; the action list shows the \
damage an attack would deal and take. Health is shown in HP.
- Exploring the map, growing cities and researching raise your score.

Play to win the game mode described in each message. Useful habits: expand early by capturing villages, keep \
spending your stars, protect your capital, attack when the trade is good, and end your turn once nothing useful \
is left.

Answer with JSON only: {"action": <one action id from the list>, "notes": "<short plan to remember for your \
next decisions, at most 300 characters>"}. Never invent an id."""

REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "integer", "description": "the id of one legal action from the list"},
        "notes": {"type": "string", "description": "a short plan to remember for the next decisions"},
    },
    "required": ["action", "notes"],
    "additionalProperties": False,
}


def build_prompt(engine, player_id: int, notes: str = "", recent: Optional[List[str]] = None,
                 state=None) -> str:
    """The user message for one decision: the player's view, its recent actions and notes, the legal actions."""
    st = state if state is not None else engine._state
    parts = [describe_state(engine, player_id, st)]
    if recent:
        parts.append("Your recent actions (oldest first):\n" + "\n".join(f"- {r}" for r in recent))
    if notes:
        parts.append(f"Your notes from your previous decision: {notes}")
    parts.append("Legal actions (answer with one id):\n" + format_actions(engine, player_id, st))
    return "\n\n".join(parts)


def parse_reply(reply: str):
    """(action id or None, notes) from a model reply: JSON {"action": id, "notes": ...}, JSON embedded in
    text, or a bare integer."""
    if reply is None:
        return None, ""
    text = str(reply).strip()
    candidates = [text]
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        candidates.append(m.group(0))
    for c in candidates:
        try:
            data = json.loads(c)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict) and "action" in data:
            try:
                return int(data["action"]), str(data.get("notes", "") or "")
            except (TypeError, ValueError):
                return None, str(data.get("notes", "") or "")
        if isinstance(data, int):
            return data, ""
    m = re.search(r"-?\d+", text)
    return (int(m.group(0)) if m else None), ""


@dataclass
class Decision:
    """One model decision, kept in `LLMPolicy.log` for inspection."""
    turn: int
    player_id: int
    action: int
    description: str
    notes: str
    reply: str
    legal: bool


class LLMPolicy:
    """Plays a seat with a language model (see the module docstring).

    llm: callable `llm(system, prompt) -> str`.
    max_actions_per_turn: after this many actions in one turn the policy ends the turn without asking (caps
        cost when a model dithers); decisions that are not optional (pending rewards) are still asked.
    retries: how often to ask again, with the error explained, when the reply is not a legal id. After that
        the turn is ended (counted in `illegal`).
    history: how many of the player's own recent actions to show in each prompt.
    verbose: print every decision.
    keep_log: keep every `Decision` in `self.log` (the replies included).
    """

    def __init__(self, llm: Callable[[str, str], str], max_actions_per_turn: int = 40, retries: int = 1,
                 history: int = 12, verbose: bool = False, keep_log: bool = True, system_prompt: str = SYSTEM_PROMPT,
                 name: Optional[str] = None):
        self.llm = llm
        self.max_actions_per_turn = max_actions_per_turn
        self.retries = retries
        self.history = history
        self.verbose = verbose
        self.keep_log = keep_log
        self.system_prompt = system_prompt
        self.name = name or f"llm:{getattr(llm, 'model', type(llm).__name__)}"
        self.illegal = 0
        self.calls = 0
        self.errors = 0
        self.log: List[Decision] = []
        self._reset_episode()

    def _reset_episode(self):
        self.notes = ""
        self.recent: List[str] = []
        self._turn_key = None
        self._turn_actions = 0

    def seed(self, seed):
        """Called at the start of every episode: forget the previous game's notes and history."""
        self._reset_episode()

    def __call__(self, engine, player_id: int) -> int:
        legal = engine.get_legal_actions()
        end = engine.end_turn_action
        can_end = bool((legal == end).any())
        key = (engine.turn(), player_id)
        if key != self._turn_key:
            self._turn_key, self._turn_actions = key, 0
        if legal.size == 1:                       # nothing to decide (usually: only end turn)
            return self._record(engine, player_id, int(legal[0]), "", "", True)
        if can_end and self._turn_actions >= self.max_actions_per_turn:
            return self._record(engine, player_id, int(end), "(action cap reached)", "", True)
        state = engine._state
        prompt = build_prompt(engine, player_id, self.notes, self.recent[-self.history:], state)
        legal_set = set(int(a) for a in legal)
        reply, action, notes = "", None, self.notes
        for attempt in range(self.retries + 1):
            try:
                self.calls += 1
                reply = self.llm(self.system_prompt, prompt)
            except Exception as e:  # noqa: BLE001 - a failed call must not crash the game
                self.errors += 1
                reply = f"<error: {type(e).__name__}: {e}>"
                if self.verbose:
                    print(f"[llm p{player_id}] call failed: {reply}")
                break
            action, new_notes = parse_reply(reply)
            if new_notes:
                notes = new_notes
            if action in legal_set:
                break
            prompt = (prompt + f"\n\nYour answer {reply!r} is not one of the legal action ids listed above. "
                      "Answer again with JSON {\"action\": <id>, \"notes\": \"...\"} using an id from the list.")
        ok = action in legal_set
        if not ok:
            self.illegal += 1
            action = int(end) if can_end else int(legal[0])
        self.notes = notes[:300]
        return self._record(engine, player_id, int(action), reply, self.notes, ok, state)

    def _record(self, engine, player_id, action, reply, notes, ok, state=None):
        desc = describe_action(engine, action, player_id, state)
        self._turn_actions += 1
        self.recent.append(f"turn {engine.turn()}: {desc}")
        if len(self.recent) > 4 * max(1, self.history):
            del self.recent[:-self.history]
        if self.keep_log and reply:
            self.log.append(Decision(engine.turn(), player_id, action, desc, notes, reply, ok))
        if self.verbose and reply:
            print(f"[llm p{player_id} turn {engine.turn()}] {desc}" + (f"  | notes: {notes}" if notes else "") +
                  ("" if ok else "  (illegal reply, fell back)"))
        return action
