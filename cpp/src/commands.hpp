// Commands (port of polygym/engine/commands.py): what a player submits. `is_valid` mirrors CommandBase.IsValid
// and `execute` only pushes actions (the caller drains the stack).
#pragma once

#include <string>
#include <vector>

#include "state.hpp"

namespace pg {

// One struct for every command class. Field use by type:
//   Move: unit_id, a=frm, b=to                 Attack: unit_id, a=origin, b=target
//   Train / Upgrade: arg=unit type, a=coords    Build: arg=improvement, a=coords
//   Research: arg=tech                          Capture: unit_id, a=coords
//   CityReward: arg=reward, a=coords (may be NULL_XY)
//   PeaceTreaty / BreakPeace / EstablishEmbassy / DestroyEmbassy: arg=opponent id, a=coords (capital or NULL_XY)
//   PeaceRequestResponse: arg=opponent id, accepted
//   ClearTileEffect: a=coords, arg=effect
//   Recover HealOthers Promote ExamineRuins Disband Destroy Hide Stay Disembark FreezeArea BreakIce Explode Boost
//   Swarm Decompose: a=coords                   EndTurn: nothing
struct Command {
    int type = CommandType::None;
    int pid = 0;
    int unit_id = -1;
    XY a, b;
    int arg = 0;
    bool accepted = false;

    static Command move(int pid, int unit_id, XY frm, XY to) { return {CommandType::Move, pid, unit_id, frm, to, 0, false}; }
    static Command attack(int pid, int unit_id, XY o, XY t) { return {CommandType::Attack, pid, unit_id, o, t, 0, false}; }
    static Command at(int type, int pid, XY c) { return {type, pid, -1, c, NULL_XY, 0, false}; }
    static Command with_arg(int type, int pid, int arg, XY c) { return {type, pid, -1, c, NULL_XY, arg, false}; }
    static Command capture(int pid, int unit_id, XY c) { return {CommandType::Capture, pid, unit_id, c, NULL_XY, 0, false}; }
    static Command research(int pid, int tech) { return {CommandType::Research, pid, -1, NULL_XY, NULL_XY, tech, false}; }
    static Command end_turn(int pid) { return {CommandType::EndTurn, pid, -1, NULL_XY, NULL_XY, 0, false}; }
    static Command diplomacy(int type, int pid, int opp, XY cap) { return {type, pid, -1, cap, NULL_XY, opp, false}; }
    static Command peace_response(int pid, int opp, bool acc) {
        return {CommandType::PeaceRequestResponse, pid, -1, NULL_XY, NULL_XY, opp, acc};
    }
    static Command clear_effect(int pid, XY c, int effect) {
        return {CommandType::ClearTileEffect, pid, -1, c, NULL_XY, effect, false};
    }
};

namespace C {

// CommandTriggerUtils / GameState.TryGetPendingCommandTrigger: last pending trigger of the player, or nullptr.
const CommandTrigger* pending_trigger(const GameState& st, int pid);
int pending_trigger_index(const GameState& st, int pid);

// The checks every player command starts with: the match is on, it is the player's turn, no choice is pending.
bool passes_basic_validation(const GameState& st, int pid, std::string* err = nullptr);
// `move_path`: for a valid Move, receives the path its check found (execute can take it, as long as nothing has
// changed in between, instead of searching again)
bool is_valid(GameState& st, const Command& cmd, std::string* err = nullptr, std::vector<XY>* move_path = nullptr);
void execute(GameState& st, const Command& cmd, const std::vector<XY>* move_path = nullptr);

int ruins_reward(GameState& st, int pid, const Tile& tile);
// Whether a ruin's reward may be given (the reference engine's ruins.rs select_reward).
bool ruins_reward_valid(GameState& st, const Player& player, const Tile& tile, int r);
bool valid_lost_city_location(const GameState& st, const Tile& tile);

}  // namespace C
}  // namespace pg
