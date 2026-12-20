"""Game state: GameState, PlayerState, TileData, UnitState, ImprovementState (spec 01 §2-§6).

Field names follow the IL2CPP classes (snake_case). Coordinates are `(x, y)` tuples; `None` stands for
WorldCoordinates.NULL. Player and unit references are ids, as in the binary.
"""
import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .enums import (GAME_VERSION, NATURE_PLAYER_ID, BotDifficulty, CityReward, CommandTriggerType, DeathCondition,
                    DiplomacyRelationState, GameMode, GameStateState, GameType, GridDirection, ImprovementEffect,
                    ImprovementType, MapPreset, ResourceType, TaskType, TechType, Terrain, TileEffect, TribeType,
                    UnitEffect, UnitType)
from .gamedata import DATA
from .primitives import XXHash

Coords = Tuple[int, int]

# GridDirection offsets (dx, dy) for SW, W, NW, N, NE, E, SE, S (spec 01 §1; y grows "north").
DIRECTION_OFFSETS = {
    GridDirection.SW: (-1, -1), GridDirection.W: (-1, 0), GridDirection.NW: (-1, 1), GridDirection.N: (0, 1),
    GridDirection.NE: (1, 1), GridDirection.E: (1, 0), GridDirection.SE: (1, -1), GridDirection.S: (0, -1),
}


def chebyshev(a: Coords, b: Coords) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _weighted_facing(dx: int, dy: int):
    """The direction (of the eight, in GridDirection order) with the best dot product with (dx, dy), straight ones
    weighted 1393 and diagonal ones 985; the first best wins, and SW when none scores above 0."""
    best, score = 0, 0
    for d in range(8):
        x, y = DIRECTION_OFFSETS[GridDirection(d)]
        candidate = (x * dx + y * dy) * (1393 if x * x + y * y == 1 else 985)
        if score < candidate:
            best, score = d, candidate
    return GridDirection(best)


def facing_direction(a: Coords, b: Coords):
    """The reference engine's step.rs facing_direction: from `a` toward `b`, the exact vector when adjacent (NONE on the same
    tile), else the weighted best of the eight directions."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    if max(abs(dx), abs(dy)) <= 1:
        for d, off in DIRECTION_OFFSETS.items():
            if off == (dx, dy):
                return d
        return GridDirection.NONE
    return _weighted_facing(dx, dy)


def facing_centre(width: int, height: int, c: Coords):
    """The reference engine's units.rs facing: a new unit faces the map's centre (width // 2, height // 2)."""
    return _weighted_facing(width // 2 - c[0], height // 2 - c[1])


@dataclass
class GameRules:                                   # spec 01 §3, presets in spec 09 §2
    turn_limit: int = 0
    score_limit: int = 0
    win_by_capital: bool = False
    win_by_extermination: bool = False
    allow_mirror_pick: bool = False
    allow_special_tribes: bool = True
    allow_tech_sharing: bool = True
    death_condition: DeathCondition = DeathCondition.Cities

    @staticmethod
    def preset(mode: GameMode) -> "GameRules":
        """GameRules.LoadPreset 0x027a9cfc."""
        r = GameRules()
        if mode in (GameMode.Perfection, GameMode.Tutorial):
            r.turn_limit = 30
        elif mode == GameMode.Domination:
            r.win_by_extermination = True
        elif mode == GameMode.Glory:
            r.score_limit = 10000
        elif mode == GameMode.Might:
            r.win_by_capital = True
            r.win_by_extermination = True
        return r


@dataclass
class GameSettings:
    game_mode: GameMode = GameMode.Domination
    game_type: GameType = GameType.SinglePlayer
    map_preset: MapPreset = MapPreset.Lakes
    map_width: int = 11
    difficulty: BotDifficulty = BotDifficulty.Easy    # the game's default; Nature plays with its handicap (0)
    rules: GameRules = None

    def __post_init__(self):
        if self.rules is None:
            self.rules = GameRules.preset(self.game_mode)

    @property
    def handicap(self) -> int:
        """GameSettings.HandicapFromDifficulty (table 0x00f82e84)."""
        return {BotDifficulty.Easy: 0, BotDifficulty.Normal: 1, BotDifficulty.Hard: 2,
                BotDifficulty.Crazy: 4, BotDifficulty.Frozen: -1}[self.difficulty]


@dataclass
class DiplomacyRelation:                           # spec 06 §1; defaults: every turn field -100
    state: DiplomacyRelationState = DiplomacyRelationState.Neutral
    last_attack_turn: int = -100
    embassy_level: int = 0
    last_peace_broken_turn: int = -100
    first_meet: int = -100
    embassy_build_turn: int = -100
    previous_attack_turn: int = -100


@dataclass
class DiplomacyMessage:
    type: int
    sender: int


@dataclass
class Task:                                        # TaskBase: IsStarted +0x10, IsCompleted +0x11
    type: TaskType
    started: bool = False
    completed: bool = False
    counter: int = 0                               # Pacifist.Turns / Explorer.ExploredTiles / Convert count


@dataclass
class CommandTrigger:                              # spec 02 §1
    player_id: int
    type: CommandTriggerType
    coordinates: Optional[Coords] = None
    opponent_id: int = 0


@dataclass
class ImprovementState:
    type: ImprovementType
    owner: int = 0
    founder: int = 0
    level: int = 0
    founded: int = 0
    xp: int = 0
    population: int = 0
    production: int = 1
    base_score: int = 0
    border_size: int = 1
    upgrade: int = 0
    name: str = ""
    connected_to_capital_of: int = 0
    rewards: List[CityReward] = field(default_factory=list)
    effects: List[ImprovementEffect] = field(default_factory=list)

    @property
    def data(self):
        return DATA.improvements[self.type]

    # ImprovementExtensions / ImprovementDataExtensions
    def should_level_up(self) -> bool:             # ShouldLevelUp 0x027b70e4
        return self.xp > self.level

    def level_up(self):                            # LevelUp 0x027b7104
        self.level += 1
        self.xp -= self.level
        self.upgrade -= 1

    def add_population(self, n: int):              # AddPopulation 0x027b76a4
        self.population += n
        self.xp += n

    def has_reward(self, r) -> bool:
        return r in self.rewards


@dataclass
class UnitState:
    id: int
    owner: int
    type: UnitType
    coordinates: Coords
    home: Optional[Coords] = None
    health: int = 0
    promotion_level: int = 0
    xp: int = 0
    moved: bool = True
    attacked: bool = True
    direction: GridDirection = GridDirection.NONE
    created_turn: int = 0
    effects: List[UnitEffect] = field(default_factory=list)
    leader: int = 0
    follower: int = 0
    passenger: Optional["UnitState"] = None
    previous_turn_end_coordinates: Optional[Coords] = None
    is_temporary_explorer: bool = False

    @property
    def data(self):
        return DATA.units[self.type]

    def has(self, ability) -> bool:                # UnitDataExtensions.HasAbility(UnitState) = UnitData
        return ability in DATA.units[self.type].abilities

    def has_effect(self, e) -> bool:
        return e in self.effects

    def add_effect(self, e):
        if e not in self.effects:
            self.effects.append(e)

    def remove_effect(self, e):
        while e in self.effects:
            self.effects.remove(e)

    @property
    def has_leader(self) -> bool:
        return self.leader != 0

    @property
    def has_follower(self) -> bool:
        return self.follower != 0

    def can_move(self) -> bool:                    # UnitState.CanMove 0x027b9178
        return not self.moved and not self.has_effect(UnitEffect.Frozen)

    def can_attack(self) -> bool:                  # UnitState.CanAttack (spec 03 §3 Dash)
        if self.attacked or self.has_effect(UnitEffect.Frozen):
            return False
        if self.moved:
            from .enums import UnitAbility
            return self.has(UnitAbility.Dash)
        return True

    def make_exhausted(self):                      # MakeExhauseted
        self.moved = True
        self.attacked = True


@dataclass
class TileData:
    x: int
    y: int
    terrain: Terrain = Terrain.Water
    climate: int = 0
    skin: int = 0
    effects: List[TileEffect] = field(default_factory=list)
    altitude: int = -1
    owner: int = 0
    capital_of: int = 0
    explorers: List[int] = field(default_factory=list)
    ruling_city: Optional[Coords] = None
    improvement: Optional[ImprovementState] = None
    resource: Optional[ResourceType] = None
    unit: Optional[UnitState] = None
    has_road: bool = False
    has_route: bool = False
    had_route: bool = False
    continent: int = 0
    bridge_horizontal: bool = False
    # Non-serialized caches the game keeps on TileData (read by the bot; see TileData.CanCityBeUpgraded and
    # AddUpgradeTech). They are part of observable bot behaviour, so they are kept with the state.
    upgrade_tech: dict = field(default_factory=dict)
    last_population_check: int = 0
    available_population: int = 0

    @property
    def coordinates(self) -> Coords:
        return (self.x, self.y)

    @property
    def road_present(self) -> bool:
        """TileData.get_HasRoad 0x027a702c: hasRoad, or a City or Bridge improvement."""
        return self.has_road or (self.improvement is not None and
                                 self.improvement.type in (ImprovementType.City, ImprovementType.Bridge))

    def population_needed_to_upgrade(self) -> int:  # PopulationNeededToUpgradeCity 0x027a7704
        return self.improvement.level - self.improvement.xp + 1

    @property
    def is_water(self) -> bool:                    # TileData.get_IsWater 0x027a5020
        return self.terrain in (Terrain.Water, Terrain.Ocean)

    @property
    def is_land(self) -> bool:
        return not self.is_water

    def has_effect(self, e) -> bool:
        return e in self.effects

    def add_effect(self, e):
        if e not in self.effects:
            self.effects.append(e)

    def remove_effect(self, e):
        while e in self.effects:
            self.effects.remove(e)

    def is_wet(self) -> bool:
        """The reference engine's aquarion.rs wetland, what movement, embarking and the menus use: Flooded or Algae, a
        forest included (only a build's wetland requirement leaves forests out: `is_wetland`)."""
        return self.has_effect(TileEffect.Flooded) or self.has_effect(TileEffect.Algae)

    def is_wetland(self) -> bool:                  # spec 05 §2.1: Flooded or Algae, and not Forest
        return (self.has_effect(TileEffect.Flooded) or self.has_effect(TileEffect.Algae)) and \
            self.terrain != Terrain.Forest

    def has_improvement(self, t) -> bool:
        return self.improvement is not None and self.improvement.type == t

    @property
    def is_city(self) -> bool:
        return self.has_improvement(ImprovementType.City)

    def get_explored(self, player_id: int) -> bool:   # spec 04 §5.1
        return player_id == NATURE_PLAYER_ID or player_id in self.explorers

    def set_explored(self, player_id: int):
        if player_id not in self.explorers:
            self.explorers.append(player_id)

    def matches_terrain(self, terrains) -> bool:   # TileData.matchesAnyTerrain
        for t in terrains:
            if t == self.terrain:
                return True
            if t == Terrain.Wetland and self.is_wetland():
                return True
            if t == Terrain.Mangrove and self.has_effect(TileEffect.Flooded) and self.terrain == Terrain.Forest:
                return True
        return False

    def flood(self):
        self.add_effect(TileEffect.Flooded)

    def drain(self):
        self.remove_effect(TileEffect.Flooded)
        self.remove_effect(TileEffect.Swamped)

    def update_altitude(self):                     # TileData.updateAltitude (table 0xf82e5c)
        alt = {Terrain.Water: -1, Terrain.Ocean: -2, Terrain.Field: 1, Terrain.Mountain: 2, Terrain.Forest: 1}
        if self.terrain in alt:
            self.altitude = alt[self.terrain]


@dataclass
class PlayerState:
    id: int
    tribe: TribeType
    auto_play: bool = False
    start_tile: Optional[Coords] = None
    climate: int = 0
    skin: int = 0
    handicap: int = 0
    resigned_turn: int = -1
    available_tech: List[TechType] = field(default_factory=list)
    tasks: List[Task] = field(default_factory=list)
    known_players: List[int] = field(default_factory=list)
    built_unique_improvements: List[ImprovementType] = field(default_factory=list)
    relations: Dict[int, DiplomacyRelation] = field(default_factory=dict)
    messages: List[DiplomacyMessage] = field(default_factory=list)
    currency: int = 0
    score: int = 0
    end_score: int = 0
    cities: int = 0
    kills: int = 0
    casualties: int = 0
    wipe_outs: int = 0
    killer_id: int = 0
    killed_turn: int = 0
    resigned_at_command_index: int = -1
    wiped_at_command_index: int = -1

    def relation(self, other_id: int) -> DiplomacyRelation:
        """GetRelation: creates and stores a default entry on first read (spec 06 §1)."""
        if other_id not in self.relations:
            self.relations[other_id] = DiplomacyRelation()
        return self.relations[other_id]

    def has_tech(self, t) -> bool:
        return t in self.available_tech

    def get_task(self, t) -> Optional[Task]:
        for task in self.tasks:
            if task.type == t:
                return task
        return None

    def knows(self, pid: int) -> bool:
        return pid in self.known_players

    def has_message(self, mtype, sender) -> bool:
        return any(m.type == mtype and m.sender == sender for m in self.messages)


@dataclass
class MapData:
    width: int
    height: int
    tiles: List[TileData]


class GameState:
    def __init__(self, settings: GameSettings, seed: int = 0, version: int = GAME_VERSION):
        self.version = version
        self.seed = seed
        self.random_hash = XXHash(seed)
        self.current_turn = 0
        self.current_player_index = 0
        self.current_unit_id = 0
        self.state = GameStateState.Lobby
        self.settings = settings
        self.map: Optional[MapData] = None
        self.players: List[PlayerState] = []
        self.current_command = 0
        self.command_stack: list = []
        self.action_stack: list = []
        self.pending_triggers: List[CommandTrigger] = []
        self.flag_update_routes = False

    # ---- copying ----------------------------------------------------------------------------------
    def clone(self) -> "GameState":
        return copy.deepcopy(self)

    # ---- players ----------------------------------------------------------------------------------
    @property
    def player_count(self) -> int:                 # GameState.PlayerCount 0x027aedac (Nature excluded)
        return len(self.players) - 1

    @property
    def current_player(self) -> PlayerState:
        return self.players[self.current_player_index]

    def player(self, pid: int) -> Optional[PlayerState]:
        for p in self.players:
            if p.id == pid:
                return p
        return None

    def index_of_player(self, pid: int) -> int:
        for i, p in enumerate(self.players):
            if p.id == pid:
                return i
        return -1

    def next_unit_id(self) -> int:                 # GameState.GetNextUnitId
        self.current_unit_id += 1
        return self.current_unit_id

    # ---- map --------------------------------------------------------------------------------------
    def tile(self, c) -> Optional[TileData]:
        if c is None:
            return None
        x, y = c
        if 0 <= x < self.map.width and 0 <= y < self.map.height:
            return self.map.tiles[y * self.map.width + x]
        return None

    def area(self, center: Coords, radius: int, allow_diagonal=True, include_center=False) -> List[TileData]:
        """MapDataExtensions.GetAreaPreallocated 0x027c2930: x outer, y inner, in bounds only."""
        out = []
        cx, cy = center
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if dx == 0 and dy == 0 and not include_center:
                    continue
                if not allow_diagonal and abs(dx) + abs(dy) > radius:
                    continue
                t = self.tile((cx + dx, cy + dy))
                if t is not None:
                    out.append(t)
        return out

    def area_sorted(self, center: Coords, radius: int, allow_diagonal=True, include_center=False) -> List[TileData]:
        """MapDataExtensions.GetAreaSorted 0x027c311c: the area scan (x outer, y inner) sorted by Manhattan
        distance with .NET's unstable Array.Sort(float[] keys, TileData[] items)."""
        from .dotnet_sort import float_compare, introsort
        tiles = self.area(center, radius, allow_diagonal, include_center)
        keys = [float(abs(t.x - center[0]) + abs(t.y - center[1])) for t in tiles]
        introsort(keys, float_compare, values=tiles, capacity=len(keys))
        return tiles

    def neighbors(self, c: Coords) -> List[TileData]:    # GetTileNeighbors 0x027c34bc
        return self.area(c, 1, True, False)

    def units(self, owner: Optional[int] = None):
        for t in self.map.tiles:
            if t.unit is not None and (owner is None or t.unit.owner == owner):
                yield t.unit

    def find_unit(self, unit_id: int) -> Optional[UnitState]:
        for t in self.map.tiles:
            if t.unit is not None and t.unit.id == unit_id:
                return t.unit
        return None
