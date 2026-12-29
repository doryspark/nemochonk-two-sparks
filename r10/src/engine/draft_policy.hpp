#pragma once
namespace nc422 {
// Verification only has one penalty history per slot. Decode sequentially
// when the next position needs an updated history.
constexpr bool penalties_active(float repetition, float presence, float frequency) {
    return repetition != 1.0f || presence != 0.0f || frequency != 0.0f;
}
constexpr bool draft_allowed(bool requested, int depth, bool penalties) {
    return requested && depth > 0 && !penalties;
}
}
