"""Let language models play PolyGym.

    polygym.llm.text     the game as text: describe_state, legal_actions, describe_action, format_actions
    polygym.llm.agent    LLMPolicy: a seat played by any `llm(system, prompt) -> str`
    polygym.llm.claude   AnthropicLLM: Claude through the Anthropic SDK (pip install "polygym[llm]")

An LLM seat works everywhere a policy does: `play_game(["llm", "bot:normal"])`, the arena command line
(`polygym-arena llm bot:normal`), env opponents, and `python -m polygym.llm` to watch one game.
"""
from .agent import SYSTEM_PROMPT, Decision, LLMPolicy, build_prompt, parse_reply
from .claude import DEFAULT_MODEL, AnthropicLLM, LLMRefusal
from .text import describe_action, describe_state, format_actions, legal_actions

__all__ = ["LLMPolicy", "AnthropicLLM", "LLMRefusal", "Decision", "SYSTEM_PROMPT", "DEFAULT_MODEL", "build_prompt",
           "parse_reply", "describe_state", "describe_action", "legal_actions", "format_actions"]
