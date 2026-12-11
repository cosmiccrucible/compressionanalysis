#pragma once

#include "Pages.h"
#include "Skin.h"

namespace wizard { class ScreenshotRunner; }

class MainComponent : public juce::Component
{
public:
    MainComponent();
    ~MainComponent() override;
    void resized() override;
    void paint (juce::Graphics&) override;
    void paintOverChildren (juce::Graphics&) override;
    void mouseUp (const juce::MouseEvent&) override;   // clicks on the step tabs

private:
    friend class wizard::ScreenshotRunner;
    void showPage (int index);
    void refreshNav();
    int neighbour (int from, int dir) const;   // next / previous page that is not skipped, or -1
    void jumpOnResume();                       // a resumed project: the Unit page or an earlier page not done
    bool canGoTo (int index) const;            // a step tab may be clicked: back to any page, forward past done pages
    void goTo (int index);
    static constexpr int kUnitPage = 3;        // the questionnaire: replans and asks about retakes when left forward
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
    skin::StepTab stepTabs[8];
    juce::Label banner, titleLabel, instruction;
    juce::TextButton bBack { "Back" }, bNext { "Next" };
    juce::ShapeButton bGear { "settings", juce::Colours::lightgrey, juce::Colours::white, juce::Colours::steelblue };
    juce::TextEditor logView;
    // The pages sit in a scrolling view: a short window (a laptop) scrolls the page instead of cutting it off.
    juce::Viewport pageView;
    juce::Component pageHolder;
    static constexpr int kPageMinHeight = 510;   // the tallest page (Unit) fits without scrolling
    int current = 0;
};
