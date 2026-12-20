"""PolyGym: a headless rules engine reconstructed from the binary-derived specification of game version 124
(GameLogicData v28), with Gymnasium and PettingZoo wrappers.

    polygym.engine    the rules engine, the built-in bot and the backend-neutral API (engine/api.py); the same
                      engine in C++ (cpp/src, built as polygym._core) is used automatically when it is built
    polygym.envs      RL environments built only on that API ("PolyGym-v0", PettingZoo AEC)
    polygym.policies  baselines and adapters (trained models, opponent pools) that can play a seat
    polygym.arena     matches, evaluation and round robins between agents and bots
    polygym.llm       the game as text and LLM players (Claude built in)
    polygym.viz       replay recorder and the HTML viewer
"""
__version__ = "0.4.0"

from .engine.api import EngineConfig, IllegalAction, PyEngine, cpp_available, derive_seed, make_engine
from .engine.enums import GAME_VERSION, TribeType
from .engine.game import Game, InvalidCommand
from .engine.setup import create_game
from .engine.state import GameRules, GameSettings, GameState
from .engine.vec import VecEngine

__all__ = ["__version__", "EngineConfig", "PyEngine", "make_engine", "VecEngine", "cpp_available", "derive_seed", "IllegalAction", "Game", "InvalidCommand",
           "GameState", "GameSettings", "GameRules", "create_game", "TribeType", "GAME_VERSION"]
