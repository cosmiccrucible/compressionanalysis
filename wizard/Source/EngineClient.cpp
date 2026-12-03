#include "EngineClient.h"

// Quote one argument for the Windows command line (MSVCRT rules).
static juce::String quoteArg (const juce::String& a)
{
    if (a.isNotEmpty() && ! a.containsAnyOf (" \t\"'(;)"))
        return a;
    juce::String r = "\"";
    int backslashes = 0;
    for (auto c : a)
    {
        if (c == '\\')
        {
            ++backslashes;
            continue;
        }
        if (c == '"')
        {
            r << juce::String::repeatedString ("\\", backslashes * 2 + 1) << '"';
        }
        else
        {
            r << juce::String::repeatedString ("\\", backslashes) << c;
        }
        backslashes = 0;
    }
    r << juce::String::repeatedString ("\\", backslashes * 2) << '"';
    return r;
}

juce::String EngineClient::buildCommandLine (const EngineConfig& cfg, const juce::StringArray& args)
{
    auto lab = cfg.labdir.trim();
    while (lab.endsWithChar ('\\') || lab.endsWithChar ('/'))
        lab = lab.dropLastCharacters (1);
    const juce::String code = "import sys;sys.path.insert(0,r'" + lab
                              + "');from complens.cli import main;sys.exit(main())";
    juce::String cmd = quoteArg (cfg.python.trim()) + " -u -c " + quoteArg (code);
    for (auto& a : args)
        cmd << ' ' << quoteArg (a);
    return cmd;
}

namespace
{
    // Runs the process to completion, streaming complete lines. If 'lock' is set
    // the process start is guarded so another thread can kill() it safely.
    int runProcess (const EngineConfig& cfg, const juce::StringArray& args,
                    const EngineClient::LineFn& onLine, juce::ChildProcess& proc,
                    juce::CriticalSection* lock, const std::atomic<bool>* cancelled)
    {
        bool started;
        {
            std::unique_ptr<juce::ScopedLock> sl;
            if (lock != nullptr)
                sl = std::make_unique<juce::ScopedLock> (*lock);
            if (cancelled != nullptr && cancelled->load())
                return -1;
            started = proc.start (EngineClient::buildCommandLine (cfg, args),
                                  juce::ChildProcess::wantStdOut | juce::ChildProcess::wantStdErr);
        }
        if (! started)
        {
            if (onLine)
                onLine ("error: cannot start " + cfg.python);
            return -1;
        }

        std::string pending;   // raw bytes; decoded to UTF-8 only at line boundaries
        auto flushLines = [&] (bool all)
        {
            size_t nl;
            while ((nl = pending.find ('\n')) != std::string::npos)
            {
                std::string line = pending.substr (0, nl);
                pending.erase (0, nl + 1);
                if (! line.empty() && line.back() == '\r')
                    line.pop_back();
                if (! line.empty() && onLine)
                    onLine (juce::String::fromUTF8 (line.c_str(), (int) line.size()));
            }
            if (all && ! pending.empty())
            {
                if (onLine)
                    onLine (juce::String::fromUTF8 (pending.c_str(), (int) pending.size()));
                pending.clear();
            }
        };

        // readProcessOutput blocks until the request is filled (JUCE Windows), so read
        // single bytes to stream engine lines live.
        char buf[1];
        for (;;)
        {
            const auto n = proc.readProcessOutput (buf, 1);
            if (n <= 0)
                break;
            pending.append (buf, (size_t) n);
            flushLines (false);
        }
        flushLines (true);
        proc.waitForProcessToFinish (-1);
        if (cancelled != nullptr && cancelled->load())
            return -2;   // killed: TerminateProcess reports exit 0, never treat that as success
        return (int) proc.getExitCode();
    }
}

int EngineClient::runBlocking (const EngineConfig& cfg, const juce::StringArray& args, LineFn onLine)
{
    juce::ChildProcess proc;
    return runProcess (cfg, args, onLine, proc, nullptr, nullptr);
}

struct EngineClient::Job : public juce::Thread
{
    Job (EngineClient& o, EngineConfig c, juce::StringArray a, LineFn l, DoneFn d)
        : juce::Thread ("CompLens engine"), owner (&o), cfg (std::move (c)), args (std::move (a)),
          onLine (std::move (l)), onDone (std::move (d)), aliveFlag (o.alive)
    {}

    // Safe from any thread: kills the child, which unblocks the reader.
    void cancelJob()
    {
        cancelled.store (true);
        const juce::ScopedLock sl (lock);
        proc.kill();
    }

    void run() override
    {
        auto flag = aliveFlag;
        auto lineFn = onLine;
        const int code = runProcess (cfg, args, [flag, lineFn] (const juce::String& line)
        {
            if (lineFn == nullptr)
                return;
            juce::MessageManager::callAsync ([flag, lineFn, line]
            {
                if (flag->load())
                    lineFn (line);
            });
        }, proc, &lock, &cancelled);
        auto doneFn = onDone;
        auto* ownerPtr = owner;
        juce::MessageManager::callAsync ([flag, doneFn, code, ownerPtr]
        {
            if (! flag->load())
                return;
            ownerPtr->busy.store (false);
            if (doneFn)
                doneFn (code);
        });
    }

    EngineClient* owner;
    EngineConfig cfg;
    juce::StringArray args;
    LineFn onLine;
    DoneFn onDone;
    std::shared_ptr<std::atomic<bool>> aliveFlag;
    juce::ChildProcess proc;
    juce::CriticalSection lock;
    std::atomic<bool> cancelled { false };
};

EngineClient::EngineClient() = default;

EngineClient::~EngineClient()
{
    alive->store (false);
    if (worker != nullptr)
    {
        worker->cancelJob();
        worker->stopThread (10000);
    }
}

void EngineClient::cancel()
{
    if (worker != nullptr)
        worker->cancelJob();
}

bool EngineClient::runAsync (const juce::StringArray& args, LineFn onLine, DoneFn onDone)
{
    if (busy.exchange (true))
        return false;
    if (worker != nullptr)
        worker->stopThread (5000);   // previous job already reported done
    worker = std::make_unique<Job> (*this, config, args, std::move (onLine), std::move (onDone));
    worker->startThread();
    return true;
}

juce::var engineResult (const juce::StringArray& lines)
{
    for (int i = lines.size(); --i >= 0;)
        if (lines[i].startsWith ("RESULT "))
        {
            const auto v = juce::JSON::parse (lines[i].substring (7));
            if (! v.isVoid())
                return v;
        }
    return {};
}

EngineQueue::~EngineQueue()
{
    alive->store (false);
}

void EngineQueue::push (const juce::StringArray& args, DoneFn onDone, int tag,
                        std::function<void (const juce::String&)> onLine)
{
    items.push_back ({ args, std::move (onDone), tag, std::move (onLine) });
    pump();
}

void EngineQueue::cancelAll (bool notify)
{
    auto dropped = std::move (items);
    items.clear();
    if (running)
        client.cancel();
    if (notify)
        for (auto& it : dropped)
            if (it.done)
                it.done (-2, {});
}

void EngineQueue::cancelTag (int tag)
{
    std::vector<Item> dropped;
    for (auto it = items.begin(); it != items.end();)
        if (it->tag == tag)
        {
            dropped.push_back (std::move (*it));
            it = items.erase (it);
        }
        else
            ++it;
    if (running && runningTag == tag)
        client.cancel();
    for (auto& it : dropped)
        if (it.done)
            it.done (-2, {});
}

void EngineQueue::pump()
{
    if (running || items.empty())
        return;
    auto item = std::move (items.front());
    items.pop_front();
    running = true;
    runningTag = item.tag;
    auto flag = alive;
    auto lines = std::make_shared<juce::StringArray>();
    auto done = std::make_shared<DoneFn> (std::move (item.done));
    auto lineFn = std::make_shared<std::function<void (const juce::String&)>> (std::move (item.onLine));
    const bool started = client.runAsync (item.args,
        [this, flag, lines, lineFn] (const juce::String& l)
        {
            if (! flag->load())
                return;
            lines->add (l);
            if (log)
                log (l);
            if (*lineFn)
                (*lineFn) (l);
        },
        [this, flag, lines, done] (int code)
        {
            if (! flag->load())
                return;
            running = false;
            if (*done)
                (*done) (code, *lines);
            pump();
        });
    if (! started)
    {
        running = false;
        if (*done)
            (*done) (-1, {});
        pump();
    }
}
