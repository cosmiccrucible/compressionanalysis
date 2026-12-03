#include "PluginRoles.h"
#include <cmath>
#include <limits>

namespace wizard
{
const juce::StringArray& roleNames()
{
    static const juce::StringArray names { "threshold", "ratio", "attack", "release", "auto_release",
                                           "mode", "bypass", "makeup", "mix", "input", "auto_gain" };
    return names;
}

void RoleMap::set (const juce::String& role, int paramIndex)
{
    if (paramIndex < 0)
        index.erase (role);
    else
        index[role] = paramIndex;
}

//==============================================================================
// Guessing

namespace
{
    juce::StringArray tokens (const juce::String& name)
    {
        juce::StringArray t;
        juce::String cur;
        for (auto c : name.toLowerCase())
        {
            if (juce::CharacterFunctions::isLetterOrDigit (c))
                cur << juce::String::charToString (c);
            else if (cur.isNotEmpty())
            {
                t.add (cur);
                cur.clear();
            }
        }
        if (cur.isNotEmpty())
            t.add (cur);
        return t;
    }

    bool anyToken (const juce::StringArray& t, std::initializer_list<const char*> words)
    {
        for (auto* w : words)
            if (t.contains (w))
                return true;
        return false;
    }

    bool tokenStarts (const juce::StringArray& t, const char* prefix)
    {
        for (auto& s : t)
            if (s.startsWith (prefix))
                return true;
        return false;
    }
}

RoleMap guessRoles (const std::vector<HostedParam>& params)
{
    RoleMap m;
    std::vector<bool> used (params.size(), false);
    auto lowerOf = [&] (size_t i) { return params[i].name.toLowerCase(); };
    auto isRoutingInput = [] (const juce::String& lo)
    {
        return lo.contains ("plug-in") || lo.contains ("plugin") || lo.contains ("side chain") || lo.contains ("side-chain")
               || lo.contains ("sidechain") || lo.contains ("sc input") || lo.contains ("external");
    };

    auto pick = [&] (const char* role, const std::function<bool (size_t, const juce::String&, const juce::StringArray&)>& pred)
    {
        if (m.has (role))
            return;
        for (int pass = 0; pass < 2; ++pass)   // automatable parameters first
            for (size_t i = 0; i < params.size(); ++i)
            {
                if (used[i] || (pass == 0 && ! params[i].automatable))
                    continue;
                const auto lo = lowerOf (i);
                if (pred (i, lo, tokens (params[i].name)))
                {
                    m.set (role, params[i].index);
                    used[i] = true;
                    return;
                }
            }
    };

    pick ("bypass", [&] (size_t i, const juce::String& lo, const juce::StringArray&)
          { return params[i].isBypass || lo.contains ("bypass"); });
    pick ("auto_gain", [&] (size_t, const juce::String& lo, const juce::StringArray&)
          { return lo.contains ("auto gain") || lo.contains ("auto-gain") || lo.contains ("autogain")
                   || lo.contains ("auto makeup") || lo.contains ("auto make-up") || lo.contains ("auto make up")
                   || lo.contains ("auto-makeup") || lo.contains ("automakeup"); });
    pick ("auto_release", [&] (size_t, const juce::String& lo, const juce::StringArray& t)
          { return lo.contains ("auto") && (lo.contains ("rel") || t.contains ("rel")); });
    pick ("auto_release", [&] (size_t, const juce::String& lo, const juce::StringArray& t)
          { return t.contains ("auto") && ! lo.contains ("gain") && ! lo.contains ("make") && ! lo.contains ("level"); });
    pick ("release", [&] (size_t, const juce::String& lo, const juce::StringArray& t)
          { return ! lo.contains ("auto") && (lo.contains ("release") || anyToken (t, { "rel", "rls" })); });
    pick ("attack", [&] (size_t, const juce::String& lo, const juce::StringArray& t)
          { return lo.contains ("attack") || t.contains ("att") || t.contains ("atk"); });
    pick ("ratio", [&] (size_t, const juce::String& lo, const juce::StringArray&) { return lo.contains ("ratio"); });
    pick ("threshold", [&] (size_t, const juce::String& lo, const juce::StringArray&)
          { return lo.contains ("thresh") && ! lo.contains ("gate") && ! lo.contains ("expand"); });
    // LA-2A style: gain into the detector.
    pick ("threshold", [&] (size_t, const juce::String& lo, const juce::StringArray&)
          { return lo.contains ("peak reduction") || lo.contains ("reduction"); });
    pick ("threshold", [&] (size_t, const juce::String& lo, const juce::StringArray&)
          { return lo.contains ("input") && ! isRoutingInput (lo); });
    pick ("mode", [&] (size_t, const juce::String& lo, const juce::StringArray& t)
          { juce::ignoreUnused (t); const auto n = lo.trim(); return n == "mode" || n == "style"; });
    pick ("makeup", [&] (size_t, const juce::String& lo, const juce::StringArray& t)
          { return lo.contains ("makeup") || lo.contains ("make-up") || lo.contains ("make up")
                   || lo.contains ("output gain") || lo.contains ("out gain") || lo.contains ("output level")
                   || (tokenStarts (t, "output") && ! lo.contains ("pan") && ! lo.contains ("meter")); });
    // Mix: an exact Mix / Dry/Wet name first, then a percent parameter named like a mix.
    pick ("mix", [&] (size_t, const juce::String& lo, const juce::StringArray&)
          { const auto n = lo.trim(); return n == "mix" || n == "dry/wet" || n == "dry wet" || n == "dry-wet" || n == "wet"; });
    pick ("mix", [&] (size_t i, const juce::String& lo, const juce::StringArray& t)
          { return (t.contains ("mix") || lo.contains ("dry/wet") || lo.contains ("wet")) && params[i].unit.contains ("%"); });
    pick ("mix", [&] (size_t, const juce::String& lo, const juce::StringArray& t)
          { return t.contains ("mix") || lo.contains ("dry/wet") || lo.contains ("wet"); });
    pick ("input", [&] (size_t, const juce::String& lo, const juce::StringArray&)
          { return lo.contains ("input") && ! lo.contains ("meter") && ! isRoutingInput (lo); });
    return m;
}

juce::var rolesToVar (const RoleMap& m, const std::vector<HostedParam>& params)
{
    auto* o = new juce::DynamicObject();
    for (auto& [role, idx] : m.index)
        for (auto& p : params)
            if (p.index == idx)
            {
                auto* e = new juce::DynamicObject();
                e->setProperty ("index", p.index);
                e->setProperty ("id", p.id);
                e->setProperty ("name", p.name);
                o->setProperty (role, juce::var (e));
            }
    return juce::var (o);
}

RoleMap rolesFromVar (const juce::var& v, const std::vector<HostedParam>& params)
{
    RoleMap m;
    auto* o = v.getDynamicObject();
    if (o == nullptr)
        return m;
    for (auto& nv : o->getProperties())
    {
        const auto role = nv.name.toString();
        const auto id = nv.value["id"].toString();
        const auto name = nv.value["name"].toString();
        const int idx = (int) nv.value["index"];
        int found = -1;
        for (auto& p : params)
            if (id.isNotEmpty() && p.id == id && p.name == name) { found = p.index; break; }
        if (found < 0)
            for (auto& p : params)
                if (id.isNotEmpty() && p.id == id) { found = p.index; break; }
        if (found < 0)
            for (auto& p : params)
                if (name.isNotEmpty() && p.name == name) { found = p.index; break; }
        if (found < 0)
            for (auto& p : params)
                if (p.index == idx && (name.isEmpty() || p.name == name)) { found = p.index; break; }
        if (found >= 0)
            m.set (role, found);
    }
    return m;
}

bool thresholdHighIsLess (const HostedParam& p)
{
    return p.name.containsIgnoreCase ("thresh");
}

bool thresholdHighIsLessByText (HostedPlugin& plug, const HostedParam& p)
{
    double a = 0.0, b = 0.0;
    const bool oa = parseParamText (plug.getParamText (p.index, 0.0f), p.unit, "threshold", a);
    const bool ob = parseParamText (plug.getParamText (p.index, 1.0f), p.unit, "threshold", b);
    if (! oa || ! ob || std::abs (a - b) < 1.0e-9)
        return thresholdHighIsLess (p);
    // A threshold: a higher number is a higher threshold (less compression). A gain into the
    // detector (input, peak reduction): a higher number is more compression.
    const bool numberRises = b > a;
    return thresholdHighIsLess (p) ? numberRises : ! numberRises;
}

//==============================================================================
// Text parsing

bool parseParamText (const juce::String& text, const juce::String& unitHint, const juce::String& role, double& value)
{
    auto t = text.trim().toLowerCase().replace (juce::String::fromUTF8 ("\xe2\x88\x92"), "-");
    if (t.isEmpty())
        return false;
    const bool isRatio = role == "ratio";
    const bool isTime = role == "attack" || role == "release";

    if (t.contains ("inf") || t.contains (juce::String::fromUTF8 ("\xe2\x88\x9e")))
    {
        value = (! isRatio && t.containsChar ('-')) ? -1.0e6 : 1.0e6;
        return true;
    }

    const int n = t.length();
    int start = -1;
    for (int i = 0; i < n; ++i)
    {
        const auto c = t[i];
        const bool digit = c >= '0' && c <= '9';
        const bool dotDigit = c == '.' && i + 1 < n && t[i + 1] >= '0' && t[i + 1] <= '9';
        if (digit || dotDigit)
        {
            start = (i > 0 && (t[i - 1] == '-' || t[i - 1] == '+')) ? i - 1 : i;
            break;
        }
    }
    if (start < 0)
        return false;
    auto readNumber = [&] (int from, int& end) -> double
    {
        int i = from;
        juce::String s;
        if (i < n && (t[i] == '-' || t[i] == '+'))
            s << juce::String::charToString (t[i++]);
        bool dot = false;
        while (i < n)
        {
            const auto c = t[i];
            if (c >= '0' && c <= '9')
                s << juce::String::charToString (c);
            else if ((c == '.' || c == ',') && ! dot && i + 1 < n && t[i + 1] >= '0' && t[i + 1] <= '9')
            {
                dot = true;
                s << ".";
            }
            else
                break;
            ++i;
        }
        end = i;
        return s.getDoubleValue();
    };
    int end = start;
    double d = readNumber (start, end);
    auto rest = t.substring (end).trimStart();

    if (isRatio)
    {
        if (rest.startsWithChar (':'))
        {
            int e2 = 0;
            const auto r2 = rest.substring (1).trimStart();
            // second number
            juce::String s;
            for (auto c : r2)
                if ((c >= '0' && c <= '9') || c == '.')
                    s << juce::String::charToString (c);
                else
                    break;
            juce::ignoreUnused (e2);
            const double b = s.getDoubleValue();
            if (s.isNotEmpty() && b > 0.0)
                d /= b;
        }
        value = d;
        return true;
    }
    if (isTime)
    {
        auto suffix = [] (const juce::String& s)
        {
            juce::String out;
            for (auto c : s)
                if (juce::CharacterFunctions::isLetter (c) || c == 0x00b5 || c == 0x03bc)
                    out << juce::String::charToString (c);
                else
                    break;
            return out;
        };
        auto mult = [] (const juce::String& u) -> double
        {
            if (u == "ms" || u.startsWith ("msec") || u.startsWith ("milli"))
                return 1.0;
            if (u == "us" || u.startsWith (juce::String::fromUTF8 ("\xc2\xb5")) || u.startsWith (juce::String::fromUTF8 ("\xce\xbc")))
                return 0.001;
            if (u == "s" || u.startsWith ("sec"))
                return 1000.0;
            return -1.0;
        };
        double m = mult (suffix (rest));
        if (m < 0.0)
            m = mult (suffix (unitHint.trim().toLowerCase()));
        value = d * (m < 0.0 ? 1.0 : m);
        return true;
    }
    value = d;
    return true;
}

namespace
{
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

    int classifyOnOff (const juce::String& text, bool forBypass)  // 1 on, 0 off, -1 unknown
    {
        const auto t = text.trim().toLowerCase();
        if (t.startsWith ("not "))
        {
            const int inner = classifyOnOff (t.substring (4), forBypass);
            return inner < 0 ? -1 : 1 - inner;
        }
        if (t == "on" || t == "yes" || t == "true" || t == "1" || t == "enabled" || t == "active" || t == "engaged"
            || t.startsWith ("auto"))
            return (forBypass && (t == "enabled" || t == "active" || t == "engaged")) ? -1 : 1;
        if (forBypass && (t.startsWith ("bypass")))
            return 1;
        if (t == "off" || t == "no" || t == "false" || t == "0" || t == "manual" || t == "disabled" || t == "inactive"
            || t == "normal")
            return 0;
        return -1;
    }

    bool numericOk (double got, double want)
    {
        const double err = std::abs (got - want);
        return err <= 0.06 || err <= 0.1 * std::abs (want);
    }
}

juce::String roleText (HostedPlugin& p, const RoleMap& m, const juce::String& role)
{
    if (! m.has (role))
        return {};
    const int idx = m.get (role);
    return p.getParamText (idx, p.getParamNormalized (idx));
}

SetResult setParamValue (HostedPlugin& plug, const HostedParam& prm, const juce::String& role, const juce::var& target)
{
    SetResult r;
    const int idx = prm.index;
    auto textAt = [&] (double x) { return plug.getParamText (idx, (float) x); };
    auto finish = [&] (double x, bool ok, const juce::String& msg)
    {
        plug.setParamNormalized (idx, (float) x);
        const float back = plug.getParamNormalized (idx);
        r.normalized = back;
        r.text = plug.getParamText (idx, back);
        r.ok = ok;
        r.message = ok ? juce::String() : msg;
        return r;
    };

    const bool isSwitch = role == "bypass" || role == "auto_release" || role == "auto_gain";
    // "Auto" as a position of the release / attack knob itself: match the text, like a mode.
    const bool autoText = (role == "release" || role == "attack") && target.isString()
                          && target.toString().trim().equalsIgnoreCase ("auto");
    const bool isMode = role == "mode" || autoText;
    const bool stepped = prm.numSteps >= 1 && prm.numSteps <= 4096;
    std::vector<double> grid;
    if (stepped)
    {
        const int n = prm.numSteps;
        if (n == 1)
            grid.push_back (0.0);
        else
            for (int i = 0; i < n; ++i)
                grid.push_back ((double) i / (double) (n - 1));
    }
    else if (isSwitch || isMode)
        for (int i = 0; i <= 64; ++i)
            grid.push_back ((double) i / 64.0);

    // ---- switches ----
    if (isSwitch)
    {
        const bool wantOn = target.isBool() ? (bool) target : ((double) target != 0.0);
        const bool forBypass = role == "bypass";
        int bestIdx = -1, bestScore = 99;
        for (size_t i = 0; i < grid.size(); ++i)
        {
            const int c = classifyOnOff (textAt (grid[i]), forBypass);
            const int score = c < 0 ? 2 : (c == (wantOn ? 1 : 0) ? 0 : 1);
            const bool better = score < bestScore || (score == bestScore && wantOn && score == 0);   // on: last match
            if (better)
            {
                bestScore = score;
                bestIdx = (int) i;
            }
        }
        if (bestIdx >= 0 && bestScore == 0)
            return finish (grid[(size_t) bestIdx], true, {});
        // Text not recognised: assume the extreme of the parameter range.
        const double x = wantOn ? 1.0 : 0.0;
        auto res = finish (x, true, {});
        res.message = "text '" + res.text + "' not recognised; assumed normalized " + juce::String (wantOn ? 1 : 0)
                      + (wantOn ? " = on" : " = off");
        return res;
    }

    // ---- mode / text match ----
    if (isMode)
    {
        const auto want = target.toString().trim().toLowerCase();
        double wantNum = kNaN;
        if (target.isDouble() || target.isInt() || target.isInt64())
            wantNum = (double) target;
        int bestScore = 99;
        double bestX = 0.0;
        for (auto x : grid)
        {
            const auto txt = textAt (x).trim().toLowerCase();
            int score = 9;
            double v = 0.0;
            if (txt == want)
                score = 0;
            else if (want.isNotEmpty() && (txt.contains (want) || want.contains (txt)) && txt.isNotEmpty())
                score = 1;
            else if (! std::isnan (wantNum) && parseParamText (txt, prm.unit, role, v) && std::abs (v - wantNum) < 1e-6)
                score = 0;
            if (score < bestScore)
            {
                bestScore = score;
                bestX = x;
            }
        }
        const bool ok = bestScore <= 1;
        return finish (bestX, ok, "no mode text matches '" + target.toString() + "'");
    }

    // ---- numeric roles ----
    double T = kNaN;
    if (target.isString())
    {
        double pv = 0.0;
        if (parseParamText (target.toString(), {}, role, pv))
            T = pv;
        else
            return finish (plug.getParamNormalized (idx), false,
                           "target '" + target.toString() + "' is not a number for role " + role);
    }
    else
        T = (double) target;
    if (role == "release" && ! target.isString())
        T *= 1000.0;   // the plan gives seconds; the text parser works in ms

    auto evalAt = [&] (double x, double& f) { return parseParamText (textAt (x), prm.unit, role, f); };

    if (stepped)
    {
        int bestI = -1;
        double bestErr = 1.0e300;
        for (size_t i = 0; i < grid.size(); ++i)
        {
            double f = 0.0;
            if (! evalAt (grid[i], f))
                continue;
            const double e = std::abs (f - T);
            if (e < bestErr)
            {
                bestErr = e;
                bestI = (int) i;
            }
        }
        if (bestI < 0)
            return finish (plug.getParamNormalized (idx), false, "no step of '" + prm.name + "' has numeric text");
        double f = 0.0;
        evalAt (grid[(size_t) bestI], f);
        const bool ok = numericOk (f, T);
        return finish (grid[(size_t) bestI], ok,
                       "closest step of '" + prm.name + "' reads '" + textAt (grid[(size_t) bestI]) + "', wanted "
                           + juce::String (T, 3) + (role == "attack" || role == "release" ? " ms" : ""));
    }

    // Continuous: sample, bracket, bisect.
    std::vector<double> xs, fs;
    for (int i = 0; i <= 64; ++i)
    {
        const double x = (double) i / 64.0;
        double f = 0.0;
        if (evalAt (x, f))
        {
            xs.push_back (x);
            fs.push_back (f);
        }
    }
    if (xs.size() < 2)
        return finish (plug.getParamNormalized (idx), false, "the text of '" + prm.name + "' is not numeric");
    int bracket = -1;
    for (size_t k = 0; k + 1 < xs.size(); ++k)
        if ((fs[k] - T) * (fs[k + 1] - T) <= 0.0)
        {
            bracket = (int) k;
            break;
        }
    if (bracket < 0)
    {
        size_t best = 0;
        for (size_t k = 1; k < xs.size(); ++k)
            if (std::abs (fs[k] - T) < std::abs (fs[best] - T))
                best = k;
        const double lo = *std::min_element (fs.begin(), fs.end()), hi = *std::max_element (fs.begin(), fs.end());
        return finish (xs[best], false, "target " + juce::String (T, 3) + " is outside the range of '" + prm.name
                                            + "' (" + juce::String (lo, 3) + " .. " + juce::String (hi, 3) + ")");
    }
    double lo = xs[(size_t) bracket], hi = xs[(size_t) bracket + 1], flo = fs[(size_t) bracket];
    for (int it = 0; it < 40; ++it)
    {
        const double mid = 0.5 * (lo + hi);
        double fm = 0.0;
        if (! evalAt (mid, fm))
            break;
        if ((flo - T) * (fm - T) <= 0.0)
            hi = mid;
        else
        {
            lo = mid;
            flo = fm;
        }
    }
    double bestX = lo, bestF = 0.0, bestErr = 1.0e300;
    for (double x : { lo, 0.5 * (lo + hi), hi })
    {
        double f = 0.0;
        if (evalAt (x, f) && std::abs (f - T) < bestErr)
        {
            bestErr = std::abs (f - T);
            bestX = x;
            bestF = f;
        }
    }
    const bool ok = std::abs (bestF - T) <= 0.06 || std::abs (bestF - T) <= 0.03 * std::abs (T);
    return finish (bestX, ok, "closest value of '" + prm.name + "' reads '" + textAt (bestX) + "', wanted "
                                  + juce::String (T, 3));
}

SetResult setRoleValue (HostedPlugin& plug, const RoleMap& m, const juce::String& role, const juce::var& target)
{
    if (! m.has (role))
    {
        SetResult r;
        r.message = "role '" + role + "' is not mapped";
        return r;
    }
    for (auto& p : plug.getParameters())
        if (p.index == m.get (role))
            return setParamValue (plug, p, role, target);
    SetResult r;
    r.message = "role '" + role + "' points at a parameter that does not exist";
    return r;
}
}
