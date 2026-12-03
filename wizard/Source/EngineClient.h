#pragma once

#include <juce_core/juce_core.h>
#include <juce_events/juce_events.h>
#include <atomic>
#include <deque>
#include <functional>
#include <memory>
#include <vector>

// Runs the CompLens Python engine as a child process:
//   <python> -u -c "import sys;sys.path.insert(0,r'<labdir>');from complens.cli import main;sys.exit(main())" <args>
struct EngineConfig
{
    juce::String python = "D:\\Coding\\NAMHISEModule\\.venv\\Scripts\\python.exe";
    juce::String labdir = "D:\\Coding\\NAMHISEModule\\compressionanalysis\\compressor-lab";
};

class EngineClient
{
public:
    using LineFn = std::function<void (const juce::String&)>;   // message thread (async) / caller thread (blocking)
    using DoneFn = std::function<void (int exitCode)>;          // message thread

    EngineClient();
    ~EngineClient();

    EngineConfig config;

    // Background run; onLine and onDone are delivered on the message thread.
    // Returns false if a job is already running.
    bool runAsync (const juce::StringArray& args, LineFn onLine, DoneFn onDone);
    bool isBusy() const noexcept { return busy.load(); }

    // Kill the running child (if any). onDone still fires with a non-zero code.
    void cancel();

    // Blocking run on the calling thread (headless self-test only).
    // Returns the exit code, or -1 if the process could not start.
    static int runBlocking (const EngineConfig& cfg, const juce::StringArray& args, LineFn onLine);

    static juce::String buildCommandLine (const EngineConfig& cfg, const juce::StringArray& args);

private:
    struct Job;
    std::unique_ptr<Job> worker;
    std::atomic<bool> busy { false };
    std::shared_ptr<std::atomic<bool>> alive = std::make_shared<std::atomic<bool>> (true);
};

// Parses the final "RESULT <json>" line the engine prints with --json. Void if there is none.
juce::var engineResult (const juce::StringArray& lines);

// FIFO of engine jobs on one EngineClient. Callbacks run on the message thread.
class EngineQueue
{
public:
    using DoneFn = std::function<void (int exitCode, const juce::StringArray& lines)>;

    explicit EngineQueue (EngineClient& c) : client (c) {}
    ~EngineQueue();

    std::function<void (const juce::String&)> log;   // every output line (optional)

    // Runs when the queue reaches it. exitCode -1 if the process could not start,
    // -2 if it was cancelled.
    // 'tag' names the owner of the job (0 = none) so that one owner can cancel just its own jobs.
    // 'onLine' (optional) gets every output line of this job on the message thread (progress lines).
    void push (const juce::StringArray& args, DoneFn onDone, int tag = 0,
               std::function<void (const juce::String&)> onLine = {});
    bool isBusy() const noexcept { return running || ! items.empty(); }
    int pending() const noexcept { return (int) items.size() + (running ? 1 : 0); }
    // Drops the queued jobs and kills the current one. With 'notify' every dropped job's callback gets
    // exit code -2 (the killed one gets it from the client); without, they are discarded silently
    // (use that when the owners are being destroyed).
    void cancelAll (bool notify = true);
    // The same, only for jobs pushed with this tag.
    void cancelTag (int tag);

private:
    struct Item
    {
        juce::StringArray args;
        DoneFn done;
        int tag = 0;
        std::function<void (const juce::String&)> onLine;
    };
    void pump();

    EngineClient& client;
    std::deque<Item> items;
    bool running = false;
    int runningTag = 0;
    std::shared_ptr<std::atomic<bool>> alive = std::make_shared<std::atomic<bool>> (true);
};
