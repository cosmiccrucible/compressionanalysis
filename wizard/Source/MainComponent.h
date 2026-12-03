#pragma once

#include "Pages.h"

namespace wizard { class ScreenshotRunner; }

class MainComponent : public juce::Component
{
public:
    MainComponent();
    ~MainComponent() override;
    void resized() override;
    void paint (juce::Graphics&) override;

private:
    friend class wizard::ScreenshotRunner;
    void showPage (int index);
    void refreshNav();
    int neighbour (int from, int dir) const;   // next / previous page that is not skipped, or -1
    void jumpToFirstIncomplete();
    void openSettings();

    AppContext ctx;
    ProjectPage project;
    SourcePage source;
    AudioPage audio;
    QuestionnairePage questionnaire;
    RolesPage roles;
    LoopPage loop;
    SessionPage session;
    ResultsPage results;
    WizardPage* pages[8] {};
    juce::Label stepLabels[8];
    juce::Label banner, titleLabel, instruction;
    juce::TextButton bBack { "Back" }, bNext { "Next" };
    juce::ShapeButton bGear { "settings", juce::Colours::lightgrey, juce::Colours::white, juce::Colours::steelblue };
    juce::TextEditor logView;
    int current = 0;
};
