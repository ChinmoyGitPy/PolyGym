# Changelog

All notable changes to PolyGym are listed here. The project follows [Semantic Versioning](https://semver.org);
until 1.0, a minor version may change the API.

## 0.3.0 (unreleased)

First release on PyPI.

- Rules engine reconstructed from the game's specification (game version 124, GameLogicData v28), in Python and
  in C++ (`polygym._core`), with identical games on both.
- Gymnasium (`PolyGym-v0`) and PettingZoo AEC environments with a flat action space and a legality mask.
- The game's built-in AI at four difficulties, plus random and passive baselines.
- Arena for matches, evaluation and round robins (`polygym-arena`).
- Replay recorder and self-contained HTML viewer (`polygym-replay`).
- Text interface and LLM players, with Claude built in (`python -m polygym.llm`).
- Prebuilt wheels with the C++ engine for Windows, macOS and Linux.
