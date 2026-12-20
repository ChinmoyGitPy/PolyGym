# Changelog

All notable changes to PolyGym are listed here. The project follows [Semantic Versioning](https://semver.org);
until 1.0, a minor version may change the API.

## Unreleased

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
