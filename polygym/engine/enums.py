"""Game enums, built verbatim from spec/data/enums.json (GameLogicAssembly + PolytopiaBackendBase).

Values are exactly the binary's, so state can be compared field by field with a real client.
"""
import json
import os
from enum import IntEnum

_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_HERE, "data", "enums.json"), encoding="utf-8") as _fh:
    _RAW = json.load(_fh)


def _make(name, key):
    return IntEnum(name, {k: int(v) for k, v in _RAW[key].items()})


BotDifficulty = _make("BotDifficulty", "PolytopiaBackendBase.Game.BotDifficulty")
GameMode = _make("GameMode", "PolytopiaBackendBase.Game.GameMode")
GameType = _make("GameType", "PolytopiaBackendBase.Game.GameType")
MapPreset = _make("MapPreset", "PolytopiaBackendBase.Game.MapPreset")
MapSize = _make("MapSize", "PolytopiaBackendBase.Game.MapSize")
SkinType = _make("SkinType", "PolytopiaBackendBase.Common.SkinType")
TribeType = _make("TribeType", "PolytopiaBackendBase.Common.TribeType")
CommandType = _make("CommandType", "CommandType")
CityReward = _make("CityReward", "CityReward")
RuinsReward = _make("RuinsReward", "RuinsReward")
TileEffect = _make("TileEffect", "TileData.EffectType")
GridDirection = _make("GridDirection", "GridDirection")
DeathCondition = _make("DeathCondition", "GameRules.DeathCondition")
CommandTriggerType = _make("CommandTriggerType", "CommandTriggerType")
DiplomacyMessageType = _make("DiplomacyMessageType", "DiplomacyMessageType")
DiplomacyRelationState = _make("DiplomacyRelationState", "DiplomacyRelationState")
GameStateState = _make("GameStateState", "GameState.State")
ImprovementEffect = _make("ImprovementEffect", "ImprovementEffect")
UnitEffect = _make("UnitEffect", "UnitEffect")
MoveReason = _make("MoveReason", "MoveAction.MoveReason")
ImprovementAbility = _make("ImprovementAbility", "ImprovementAbility.Type")
ImprovementType = _make("ImprovementType", "ImprovementData.Type")
PlayerAbility = _make("PlayerAbility", "PlayerAbility.Type")
ResourceType = _make("ResourceType", "ResourceData.Type")
TaskType = _make("TaskType", "TaskData.Type")
TechType = _make("TechType", "TechData.Type")
Terrain = _make("Terrain", "TerrainData.Type")
TribeAbility = _make("TribeAbility", "TribeAbility.Type")
UnitAbility = _make("UnitAbility", "UnitAbility.Type")
UnitType = _make("UnitType", "UnitData.Type")

NO_PLAYER_ID = 0
NATURE_PLAYER_ID = 255
GAME_VERSION = 124


def by_lower_name(enum_cls, name):
    """Resolve a GameLogicData JSON key (lower-case enum name) to the enum member."""
    key = name.lower()
    for m in enum_cls:
        if m.name.lower() == key:
            return m
    raise KeyError(f"{enum_cls.__name__} has no member named {name!r}")
