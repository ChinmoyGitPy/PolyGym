// Actions: the state changes commands push onto GameState::action_stack (port of polygym/engine/actions.py).
//
// The stack is LIFO: push(a) then push(b) runs b first. push_sub({a, b}) models CommitSubActionsToStack (sub-actions
// run in insertion order). drain() is ActionManager.Update: pop the last action, run it if valid, repeat.
//
// Action field use by kind (see Action in state.hpp):
//   IncreaseCurrency/IncreaseScore/DecreaseScore: i0=amount       GameOver: i0=winner
//   Explore/CityLevelUp/ImprovementLevelUp/RuleArea/CaptureCity/ConnectCity/ChangeCityConnection/
//   DisconnectCity/Embark/Disembark/KillUnit/HealOthers/Promote/Reveal/Hide/BuildRoad/DestroyResource/
//   DestroyImprovement/FloodTile/FreezeTile/BreakIce/ExplodeUnit/Boost/BoostOthers/Decompose: a=coords
//   Meet: i0=other, a=coords           IncreasePopulation: a=source, b=target     DecreasePopulation: b=target
//   ModifyProduction: a, i0=amount     CityRewardA: a, i0=reward     ImprovementLevelDown: a, i0=amount
//   UpdateCityConnections: ids         DestroyEmbassy/EstablishEmbassy/PeaceTreaty/BreakPeace: i0=other
//   PeaceRequestResponse: i0=other, f0=accepted        ReceiveDiplomacyMessage: i0=sender
//   Train: i0=unit type, a=coords, i1=cost, f0=home given, b=home
//   Move: i0=unit id, path, i1=reason  Attack: a=origin, b=target, i0=damage, f0=move_to
//   Heal: a, i0=fixed     Upgrade: a, i0=unit type, i1=cost     Convert: a=origin, b=target
//   DisbandUnit: a, f0=get_paid        Build: i0=improvement, a, f0=deduct_cost      CreateResource: a, i0=resource
//   Research: i0=tech, i1=cost         ExamineRuins: a, i0=reward     WipePlayer: i0=victim
//   ScoutMove: i0=unit id, i1=remaining, i2=seed (uint32 bits), a=frm, path
//   PoisonUnit: a=origin, b=target     FreezeUnit: a=origin (may be NULL_XY), b=target, i0=damage
//   FreezeArea: a, i0=radius, f0=freeze_units, f1=only_owned     BreakIceArea: a, i0=radius
//   ClearTileEffect: a, i0=effect      Eat: i0=eater id      ChangeClimate: a, i0=climate
#pragma once

#include <vector>

#include "rules.hpp"

namespace pg {
namespace A {

constexpr int MAX_ACTIONS_PER_DRAIN = 200000;

inline void push(GameState& st, Action&& a) { st.action_stack.push_back(std::move(a)); }
inline void push(GameState& st, const Action& a) { st.action_stack.push_back(a); }
void push_sub(GameState& st, std::vector<Action>& actions);
void drain(GameState& st);
bool choice_pending(const GameState& st);

// Action constructors (Python class names).
Action make(AK kind, int pid);
Action increase_currency(int pid, int amount = 1);
Action increase_score(int pid, int amount);
Action decrease_score(int pid, int amount);
Action at(AK kind, int pid, XY coords);
Action with_i0(AK kind, int pid, int v);
Action at_i0(AK kind, int pid, XY coords, int v);
Action update_city_connections(int pid, const std::vector<int>& ids);
Action run_deferred(int pid);
Action train(int pid, int utype, XY coords, int cost);
Action train_facing(int pid, int utype, XY coords, int cost, XY facing_target);
Action move(int pid, int unit_id, const std::vector<XY>& path, int reason = MoveReason::Command);
Action attack(int pid, XY origin, XY target, int damage, bool move_to = false);
Action build(int pid, int itype, XY coords, bool deduct_cost = true);

// Helpers shared with commands, setup and the bot.
void add_score(GameState& st, int pid, int amount);
void enable_task(GameState& st, Player* player, int ttype);
void check_task(GameState& st, Player* player, int ttype);
void reset_pacifist(GameState& st, Player* player);
void explore_tile(GameState& st, int pid, Tile& tile, bool use_actions = true);
void explore_from_tile(GameState& st, int pid, const Tile& tile, int sight, bool use_actions = true);
void rule_area(GameState& st, int pid, Tile& city, bool use_actions = true);
void modify_relations_from_attack(GameState& st, Player& attacker, int opp_id);
int new_unit(GameState& st, int pid, int utype, XY coords, XY home);          // returns the pool index
int train_unit(GameState& st, int pid, int utype, Tile& tile, XY home);         // returns the pool index
void learn_tech(GameState& st, Player& player, int tech, int cost, bool use_actions = true);
void area_damage(GameState& st, int attacker_index);
void update_tentacles(GameState& st);
int tentacle_owner(GameState& st, const Tile& tile, const Player& player);     // tile index or -1
void push_game_over_if_won(GameState& st, int pid);
Action infiltrate(int pid, XY origin, XY target);   // the reference engine's infiltrate.rs: the Infiltrate action
void train_on_occupied_space(GameState& st, int pid, XY coords, int utype);
void make_exhausted(GameState& st, Unit& unit);   // the reference engine's units.rs make_exhausted

}  // namespace A
}  // namespace pg
