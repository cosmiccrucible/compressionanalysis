#pragma once

#include <juce_core/juce_core.h>
#include <map>
#include <vector>
#include "HostedPlugin.h"

// Parameter roles: which plugin parameter is the threshold, ratio, ... Role guessing from
// parameter names, and "set this role to this number" with unit-aware text matching.
// No GUI dependency. Message thread only (calls the plugin).
namespace wizard
{
    // threshold, ratio, attack, release, auto_release, mode, bypass, makeup, mix, input, auto_gain
    const juce::StringArray& roleNames();

    // Roles map to a parameter index (HostedParam::index); absent = not mapped.
    struct RoleMap
    {
        std::map<juce::String, int> index;

        bool has (const juce::String& role) const { return index.count (role) > 0 && index.at (role) >= 0; }
        int get (const juce::String& role) const   { return has (role) ? index.at (role) : -1; }
        void set (const juce::String& role, int paramIndex);   // paramIndex < 0 clears
    };

    RoleMap guessRoles (const std::vector<HostedParam>& params);

    // Persistence: {"role": {"index": n, "id": "...", "name": "..."}}. On load the parameter is
    // found by id, then by name, then by index.
    juce::var rolesToVar (const RoleMap&, const std::vector<HostedParam>&);
    RoleMap rolesFromVar (const juce::var&, const std::vector<HostedParam>&);

    struct SetResult
    {
        bool ok = false;
        juce::String text;      // parameter text actually achieved ("" if the role is not mapped)
        juce::String message;   // empty when ok, else what went wrong
        float normalized = 0.0f;
    };

    // target: a number (attack in ms, release in seconds, ratio, threshold / makeup / input in
    // dB, mix in percent), a bool for the switches (auto_release, bypass: true = on / bypassed),
    // or a string for mode (matched against the parameter text, case-insensitive).
    // Stepped parameters: every step is tried. Continuous: bracketing then bisection on the
    // numeric part of the text (assumes the text is monotonic), then a final check.
    // On a miss the closest value is still set and ok is false with a message.
    SetResult setRoleValue (HostedPlugin&, const RoleMap&, const juce::String& role, const juce::var& target);

    // Same for one explicit parameter.
    SetResult setParamValue (HostedPlugin&, const HostedParam&, const juce::String& role, const juce::var& target);

    // Text of the mapped parameter at its current value ("" if not mapped).
    juce::String roleText (HostedPlugin&, const RoleMap&, const juce::String& role);

    // True when a larger normalized value of the threshold role means a higher threshold
    // (less compression): a parameter named threshold. False for input / peak reduction style.
    bool thresholdHighIsLess (const HostedParam&);
    // Same, decided from the parameter text at normalized 0 and 1 (the name is only the tie-break).
    bool thresholdHighIsLessByText (HostedPlugin&, const HostedParam&);

    // Numeric part of a parameter text in the role's canonical unit (ms for attack / release,
    // the ratio for ratio, otherwise the plain number). False if the text has no number.
    bool parseParamText (const juce::String& text, const juce::String& unitHint, const juce::String& role, double& value);
}
