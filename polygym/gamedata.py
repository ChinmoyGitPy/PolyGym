"""GameLogicData v28: typed static balance tables plus the tech/unit/improvement unlock queries.

Source: spec/data/game_logic_data_v28.json (extracted from data.unity3d) and the GameLogicData methods in
spec/reference/gamelogic_pseudocode/GameLogicData.c. List orders follow the JSON, which is the order the
game's parser inserts them in.
"""
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .enums import (ImprovementAbility, ImprovementType, PlayerAbility, ResourceType, TaskType, TechType,
                    Terrain, TileEffect, TribeAbility, TribeType, UnitAbility, UnitType, by_lower_name)

_HERE = os.path.dirname(os.path.abspath(__file__))

# ASSUMPTION (not in GameLogicAssembly): UnitData.movementTerrain is filled by the JSON converter in another
# assembly. Five units list it explicitly (all water + ocean + wetland). For the rest we derive it from the
# `land` / `water` abilities. Movement is still gated by GetUnlockedMovements (tech), so this only decides
# which terrain family a unit belongs to.
LAND_TERRAIN = (Terrain.Field, Terrain.Forest, Terrain.Mountain, Terrain.Ice, Terrain.Wetland, Terrain.Mangrove)
WATER_TERRAIN = (Terrain.Water, Terrain.Ocean)


@dataclass
class TechData:
    type: TechType
    cost: int                                   # tier (TechData +0x14)
    tech_unlocks: List[TechType] = field(default_factory=list)
    unit_unlocks: List[UnitType] = field(default_factory=list)
    improvement_unlocks: List[ImprovementType] = field(default_factory=list)
    movement_unlocks: Dict[Terrain, int] = field(default_factory=dict)
    defence_bonus_unlocks: Dict[Terrain, int] = field(default_factory=dict)
    ability_unlocks: List[PlayerAbility] = field(default_factory=list)
    task_unlocks: List[TaskType] = field(default_factory=list)


@dataclass
class UnitData:
    type: UnitType
    hidden: bool
    cost: int
    health: int
    defence: int
    movement: int
    range: int
    attack: int
    promotion_limit: int
    abilities: Tuple[UnitAbility, ...]
    movement_terrain: Tuple[Terrain, ...]
    upgrades_from: Optional[UnitType] = None
    promotes_to: Optional[UnitType] = None
    growth_rate: int = 0

    def has(self, ability) -> bool:
        return ability in self.abilities

    @property
    def is_vehicle(self) -> bool:            # UnitDataExtensions.IsVehicle 0x027ef668: Carry
        return UnitAbility.Carry in self.abilities

    @property
    def is_aquatic(self) -> bool:            # IsAquatic 0x027e4588: Swim
        return UnitAbility.Swim in self.abilities

    @property
    def is_land_bound(self) -> bool:         # IsLandBound 0x027ef670: !Swim
        return UnitAbility.Swim not in self.abilities

    @property
    def is_water_bound(self) -> bool:        # IsWaterBound 0x027ef68c: Swim && !Carry && movementTerrain
        return self.has(UnitAbility.Swim) and not self.has(UnitAbility.Carry) and len(self.movement_terrain) > 0

    @property
    def sight_range(self) -> int:            # GetSightRange 0x027ef558
        return 2 if UnitAbility.Scout in self.abilities else 1


@dataclass
class Rewards:
    population: int = 0
    currency: int = 0
    score: int = 0


@dataclass
class Creates:
    terrain: Terrain = Terrain(0)
    resource: ResourceType = ResourceType(0)
    unit: UnitType = UnitType(0)
    effect: TileEffect = TileEffect(0)


@dataclass
class Requirement:                          # TerrainRequirements / AdjacencyRequirements / AdjacencyImprovements
    terrain: Terrain = Terrain(0)
    resource: ResourceType = ResourceType(0)
    improvement: ImprovementType = ImprovementType(0)


@dataclass
class ImprovementData:
    type: ImprovementType
    hidden: bool
    cost: int
    work: int
    border_size: int
    max_level: int
    range: int
    growth_rate: int
    abilities: Tuple[ImprovementAbility, ...]
    terrain_requirements: List[Requirement]
    adjacency_requirements: List[Requirement]
    adjacency_improvements: List[Requirement]
    rewards: List[Rewards]
    growth_rewards: List[Rewards]
    routes: List[Terrain]
    creates: List[Creates]

    def has(self, ability) -> bool:
        return ability in self.abilities

    @property
    def is_route_opener(self) -> bool:      # ImprovementDataExtensions.IsRouteOpener 0x027b6cac
        return len(self.routes) > 0

    @property
    def score_reward(self) -> int:          # ResourceDataUtils.GetScoreReward: sum max(0, score)
        return sum(max(0, r.score) for r in self.rewards)

    @property
    def population_reward(self) -> int:     # GetPopulationReward
        return sum(r.population for r in self.rewards)

    @property
    def currency_reward(self) -> int:       # GetCurrencyReward
        return sum(r.currency for r in self.rewards)


@dataclass
class TribeData:
    type: TribeType
    climate: int
    bonus: int
    starting_unit: UnitType
    starting_stars: int
    starting_tech: List[TechType]
    starting_resource: List[ResourceType]
    abilities: Tuple[TribeAbility, ...]
    unit_overrides: Dict[UnitType, UnitType]
    tech_overrides: Dict[TechType, TechType]
    improvement_overrides: Dict[ImprovementType, ImprovementType]
    skins: List[str]
    category: int
    key: str

    def has(self, ability) -> bool:
        return ability in self.abilities


def _terrain(name):
    return by_lower_name(Terrain, name)


def _req(e):
    r = Requirement()
    if "terrain" in e:
        r.terrain = _terrain(e["terrain"])
    if "resource" in e:
        r.resource = by_lower_name(ResourceType, e["resource"])
    if "resources" in e:                     # adjacencyImprovements uses the plural key
        r.resource = by_lower_name(ResourceType, e["resources"])
    if "improvement" in e:
        r.improvement = by_lower_name(ImprovementType, e["improvement"])
    return r


class GameLogicData:
    def __init__(self, path=None):
        path = path or os.path.join(_HERE, "data", "game_logic_data_v28.json")
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        self.raw = raw
        self.techs: Dict[TechType, TechData] = {}
        for k, v in raw["techData"].items():
            t = TechType(v["idx"])
            self.techs[t] = TechData(
                type=t, cost=v.get("cost", 0),
                tech_unlocks=[by_lower_name(TechType, x) for x in v.get("techUnlocks", [])],
                unit_unlocks=[by_lower_name(UnitType, x) for x in v.get("unitUnlocks", [])],
                improvement_unlocks=[by_lower_name(ImprovementType, x) for x in v.get("improvementUnlocks", [])],
                movement_unlocks={_terrain(a): b for a, b in v.get("movementUnlocks", {}).items()},
                defence_bonus_unlocks={_terrain(a): b for a, b in v.get("defenceBonusUnlocks", {}).items()},
                ability_unlocks=[by_lower_name(PlayerAbility, x) for x in v.get("abilityUnlocks", [])],
                task_unlocks=[by_lower_name(TaskType, x) for x in v.get("taskUnlocks", [])],
            )
        self.units: Dict[UnitType, UnitData] = {}
        for k, v in raw["unitData"].items():
            u = UnitType(v["idx"])
            abilities = tuple(by_lower_name(UnitAbility, x) for x in v.get("unitAbilities", []))
            if "movementTerrain" in v:
                mt = tuple(_terrain(x) for x in v["movementTerrain"])
            else:
                mt = ()
                if UnitAbility.Land in abilities:
                    mt += LAND_TERRAIN
                if UnitAbility.Water in abilities:
                    mt += WATER_TERRAIN
            self.units[u] = UnitData(
                type=u, hidden=v.get("hidden", False), cost=v.get("cost", 0), health=v.get("health", 0),
                defence=v.get("defence", 0), movement=v.get("movement", 0), range=v.get("range", 0),
                attack=v.get("attack", 0), promotion_limit=v.get("promotionLimit", 0), abilities=abilities,
                movement_terrain=mt,
                upgrades_from=by_lower_name(UnitType, v["upgradesFrom"]) if "upgradesFrom" in v else None,
                promotes_to=by_lower_name(UnitType, v["promotesTo"]) if "promotesTo" in v else None,
                growth_rate=v.get("growthRate", 0))
        self.improvements: Dict[ImprovementType, ImprovementData] = {}
        for k, v in raw["improvementData"].items():
            i = ImprovementType(v["idx"])
            creates = []
            for c in v.get("creates", []):
                cr = Creates()
                if "terrain" in c:
                    cr.terrain = _terrain(c["terrain"])
                if "resource" in c:
                    cr.resource = by_lower_name(ResourceType, c["resource"])
                if "unit" in c:
                    cr.unit = by_lower_name(UnitType, c["unit"])
                if "effect" in c:
                    cr.effect = by_lower_name(TileEffect, c["effect"])
                creates.append(cr)
            self.improvements[i] = ImprovementData(
                type=i, hidden=v.get("hidden", False), cost=v.get("cost", 0), work=v.get("work", 0),
                border_size=v.get("borderSize", 0), max_level=v.get("maxLevel", 0), range=v.get("range", 0),
                growth_rate=v.get("growthRate", 0),
                abilities=tuple(by_lower_name(ImprovementAbility, x) for x in v.get("improvementAbilities", [])),
                terrain_requirements=[_req(e) for e in v.get("terrainRequirements", [])],
                adjacency_requirements=[_req(e) for e in v.get("adjacencyRequirements", [])],
                adjacency_improvements=[_req(e) for e in v.get("adjacencyImprovements", [])],
                rewards=[Rewards(**e) for e in v.get("rewards", [])],
                growth_rewards=[Rewards(**e) for e in v.get("growthRewards", [])],
                routes=[_terrain(x) for x in v.get("routes", [])],
                creates=creates)
        self.tribes: Dict[TribeType, TribeData] = {}
        for k, v in raw["tribeData"].items():
            t = TribeType(v["idx"])
            self.tribes[t] = TribeData(
                type=t, climate=v.get("climate", 0), bonus=v.get("bonus", 0),
                starting_unit=by_lower_name(UnitType, v.get("startingUnit", "none")),
                starting_stars=v.get("startingStars", 5),          # TribeData..ctor default 5
                starting_tech=[by_lower_name(TechType, x) for x in v.get("startingTech", [])],
                starting_resource=[by_lower_name(ResourceType, x) for x in v.get("startingResource", [])],
                abilities=tuple(by_lower_name(TribeAbility, x) for x in v.get("tribeAbilities", [])),
                unit_overrides={by_lower_name(UnitType, a): by_lower_name(UnitType, b)
                                for a, b in v.get("unitOverrides", {}).items()},
                tech_overrides={by_lower_name(TechType, a): by_lower_name(TechType, b)
                                for a, b in v.get("techOverrides", {}).items()},
                improvement_overrides={by_lower_name(ImprovementType, a): by_lower_name(ImprovementType, b)
                                       for a, b in v.get("improvementOverrides", {}).items()},
                skins=list(v.get("skins", [])), category=v.get("category", 0), key=k)
        self.resource_terrain = {by_lower_name(ResourceType, k): [_terrain(x) for x in v.get("resourceTerrainRequirements", [])]
                                 for k, v in raw["resourceData"].items()}
        self.task_improvements = {by_lower_name(TaskType, k): [by_lower_name(ImprovementType, x) for x in v.get("improvementUnlocks", [])]
                                  for k, v in raw["taskData"].items()}
        self.diplomacy = dict(raw["diplomacyData"])
        self._all_tech_cache = {}

    # ---- overrides (GameLogicData.GetOverride 0x02804cd0 / _2 / _3) -------------------------------
    def tech_override(self, tech: TechType, tribe: TribeType) -> TechType:
        return self.tribes[tribe].tech_overrides.get(tech, tech)

    def unit_override(self, unit: UnitType, tribe: TribeType) -> UnitType:
        return self.tribes[tribe].unit_overrides.get(unit, unit)

    def improvement_override(self, imp: ImprovementType, tribe: TribeType) -> ImprovementType:
        return self.tribes[tribe].improvement_overrides.get(imp, imp)

    # ---- tech tree ------------------------------------------------------------------------------
    def all_tech_for_tribe(self, tribe: TribeType) -> List[TechType]:
        """GetAllTechForTribe(TribeData) 0x02804a10: BFS from Basic over the raw techUnlocks, applying the
        tribe override when a tech is dequeued; first occurrence wins; at most 200 dequeues."""
        if tribe in self._all_tech_cache:
            return self._all_tech_cache[tribe]
        queue = [TechType.Basic]
        out = []
        n = 0
        while queue and n < 200:
            n += 1
            t = self.tech_override(queue.pop(0), tribe)
            if t not in out:
                out.append(t)
                queue.extend(self.techs[t].tech_unlocks)
        self._all_tech_cache[tribe] = out
        return out

    def unlocked_tech(self, player) -> List[TechData]:
        """GetUnlockedTech 0x02805cac: availableTech in order (types are already overridden)."""
        return [self.techs[t] for t in player.available_tech if t in self.techs]

    def unlockable_tech(self, player) -> List[TechType]:
        """GetUnlockableTect_default (v >= 114): walk GetAllTechForTribe; an owned tech offers each overridden
        child the player lacks; an un-owned tech is offered when the player owns any of its overridden
        children. No duplicates, first insertion order."""
        out = []
        tribe = player.tribe
        for t in self.all_tech_for_tribe(tribe):
            data = self.techs[t]
            if t in player.available_tech:
                for c in data.tech_unlocks:
                    c = self.tech_override(c, tribe)
                    if c not in player.available_tech and c not in out:
                        out.append(c)
            else:
                for c in data.tech_unlocks:
                    c = self.tech_override(c, tribe)
                    if c in player.available_tech and t not in out:
                        out.append(t)
                        break
        return out

    def unlocked_movements(self, player) -> List[Terrain]:
        """GetUnlockedMovements 0x02806ebc: keys of movementUnlocks of each unlocked tech (duplicates kept);
        if Ocean is unlocked without Water, Water is appended."""
        out = []
        for td in self.unlocked_tech(player):
            out.extend(td.movement_unlocks.keys())
        if Terrain.Ocean in out and Terrain.Water not in out:
            out.append(Terrain.Water)
        return out

    def unlocked_abilities(self, player) -> List[PlayerAbility]:
        out = []
        for td in self.unlocked_tech(player):
            out.extend(td.ability_unlocks)
        return out

    def has_player_ability(self, player, ability) -> bool:
        """GameLogicData.HasAbility / PlayerExtensions.HasAbility: any unlocked tech grants it."""
        return any(ability in td.ability_unlocks for td in self.unlocked_tech(player))

    def terrain_defence_bonus(self, player, terrain) -> int:
        """PlayerExtensions.GetDefenceBonus 0x027e72a0: first unlocked tech listing the terrain, else 1."""
        for td in self.unlocked_tech(player):
            if terrain in td.defence_bonus_unlocks:
                return td.defence_bonus_unlocks[terrain]
        return 1

    def unlocked_units(self, player, state, include_hidden=False) -> List[UnitType]:
        """GetUnlockedUnits 0x02805f20: unitUnlocks of each unlocked tech, tribe-overridden; hidden units
        skipped unless asked; a `Unique` unit is skipped while the player already has one on the map."""
        out = []
        for td in self.unlocked_tech(player):
            for u in td.unit_unlocks:
                u = self.unit_override(u, player.tribe)
                ud = self.units[u]
                if not include_hidden and ud.hidden:
                    continue
                if ud.has(UnitAbility.Unique) and any(
                        t.unit is not None and t.unit.owner == player.id and t.unit.type == u for t in state.map.tiles):
                    continue
                out.append(u)
        return out

    def unlocked_improvements(self, player) -> List[ImprovementType]:
        """GetUnlockedImprovements 0x02806764: GetImprovementsFromTech for each unlocked tech (overridden,
        hidden skipped) plus the improvements of every task with IsCompleted (TaskBase +0x11). The game keeps
        duplicates; they are dropped here because callers only test membership or enumerate commands."""
        out = []
        for td in self.unlocked_tech(player):
            for i in td.improvement_unlocks:
                i = self.improvement_override(i, player.tribe)
                if not self.improvements[i].hidden and i not in out:
                    out.append(i)
        for task in player.tasks:
            if task.completed:
                for i in self.task_improvements.get(task.type, []):
                    if i not in out:
                        out.append(i)
        return out

    def unlocked_upgrades_for_unit(self, player, state, base: UnitType) -> List[UnitType]:
        """GetUnlockedUpgradesForUnit: unlocked (hidden included) units whose upgradesFrom is `base`."""
        return [u for u in self.unlocked_units(player, state, include_hidden=True)
                if self.units[u].upgrades_from == base]

    def tech_price(self, tech: TechType, player) -> int:
        """GameLogicData.GetTechPrice 0x0280a094 (spec 05 §1)."""
        from .primitives import tech_price
        tier = self.techs[tech].cost
        if tier == 0:
            return 0
        return tech_price(tier, player.cities, self.has_player_ability(player, PlayerAbility.Literacy))


DATA = GameLogicData()
