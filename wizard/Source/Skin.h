#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

// Outer shell skin of the wizard: wood frame, brushed metal background, step tab buttons.
namespace skin
{
    // Palette
    inline const juce::Colour accent    { 0xffffb347 };   // amber
    inline const juce::Colour selection { 0xff5c3d14 };
    inline const juce::Colour screen    { 0xff0b0b0b };   // recessed panel fill
    inline const juce::Colour bodyText  { 0xffe0dcd6 };
    inline const juce::Colour labelText { 0xffd8d2cc };
    inline const juce::Colour dimText   { 0xff6a6a6a };   // dim / placeholder
    inline const juce::Colour disabledText { 0xff4a4a4a };

    // The display font at nominalHeight, fitted to maxWidth: first squeezed sideways (to 78%), then made
    // smaller (to 65%), so a long label stays readable instead of shrinking to a few pixels.
    juce::Font fitDisplay (const juce::String& text, float nominalHeight, float maxWidth);
    juce::Font display (float height);                                  // Crucible Display (our own face) at that height
    void drawFrame (juce::Graphics&, juce::Rectangle<int> bounds);      // wood frame with the engraved texts
    void drawBrushedMetal (juce::Graphics&, juce::Rectangle<int> bounds);
    void drawBevel (juce::Graphics&, juce::Rectangle<float> bounds, bool pressed);   // film-strip bevel body

    // One step tab: a black bevelled button with the step title.
    class StepTab : public juce::Component
    {
    public:
        StepTab() { setRepaintsOnMouseActivity (true); }   // shows the pressed frame while held
        void setText (const juce::String& title);
        void setState (bool isCurrent, bool isDone, bool isSkipped, bool isReachable);
        void paint (juce::Graphics&) override;

    private:
        juce::String text;
        bool current = false, done = false, skipped = false, reachable = false;
    };

    // Look for every standard widget: bevel buttons, recessed screens, amber accents.
    class WizardLook : public juce::LookAndFeel_V4
    {
    public:
        WizardLook();
        void drawButtonBackground (juce::Graphics&, juce::Button&, const juce::Colour&, bool, bool) override;
        void drawButtonText (juce::Graphics&, juce::TextButton&, bool, bool) override;
        void fillTextEditorBackground (juce::Graphics&, int, int, juce::TextEditor&) override;
        void drawTextEditorOutline (juce::Graphics&, int, int, juce::TextEditor&) override;
        void drawComboBox (juce::Graphics&, int, int, bool, int, int, int, int, juce::ComboBox&) override;
        void drawTickBox (juce::Graphics&, juce::Component&, float, float, float, float, bool, bool, bool, bool) override;
        void drawProgressBar (juce::Graphics&, juce::ProgressBar&, int, int, double, const juce::String&) override;
        void drawScrollbar (juce::Graphics&, juce::ScrollBar&, int, int, int, int, bool, int, int, bool, bool) override;
        void drawPopupMenuBackground (juce::Graphics&, int, int) override;
        void drawTableHeaderBackground (juce::Graphics&, juce::TableHeaderComponent&) override;
        void drawAlertBox (juce::Graphics&, juce::AlertWindow&, const juce::Rectangle<int>& textArea, juce::TextLayout&) override;
    };
}
