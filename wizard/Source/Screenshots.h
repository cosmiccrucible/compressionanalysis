#pragma once

#include <juce_gui_basics/juce_gui_basics.h>
#include <functional>

namespace wizard
{
    // --screenshot-pages: builds the main component offscreen (1280x800), walks the pages and writes
    // PNGs. Asynchronous (needs the message loop); 'finished' gets the exit code. Deletes itself.
    //   <outDir>\empty_*.png   an empty new project, every page
    //   <outDir>\demo_*.png    the given project (if any), every page
    //   <outDir>\settings.png, hwcard_*.png (hardware session card), plugin_session_*.png (mid-run)
    void startScreenshots (const juce::File& outDir, const juce::File& demoProject, const juce::String& pluginPath,
                           std::function<void (const juce::String&)> print, std::function<void (int)> finished);
}
