#pragma once

// Minimal CLAP plugin host for the CompLens Capture Wizard. Implements the
// HostedPlugin interface for CLAP plugins (class ClapPlugin lives in ClapHost.cpp).
// Threading: everything is called on the message thread, processing is offline.

#include <juce_audio_basics/juce_audio_basics.h>
#include "HostedPlugin.h"

namespace wizard
{

// Loads the .clap, calls clap_entry.init, lists the plugin factory descriptors
// (format "CLAP", identifier "CLAP-" + descriptor id), then deinit + unload.
std::vector<PluginEntry> scanClapFile (const juce::File& clapFile, juce::String& err);

// C:\Program Files\Common Files\CLAP and %LOCALAPPDATA%\Programs\Common\CLAP (if it exists).
// Search them recursively for *.clap.
juce::Array<juce::File> defaultClapFolders();

// identifier: "CLAP-<descriptor id>" as returned by scanClapFile, or empty for the first plugin.
std::unique_ptr<HostedPlugin> loadClapPlugin (const juce::String& path,
                                              const juce::String& identifier,
                                              juce::String& err);

} // namespace wizard
