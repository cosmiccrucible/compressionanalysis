#include "Skin.h"
#include "BinaryData.h"

#include <map>

namespace skin
{
    namespace
    {
        juce::Typeface::Ptr displayTypeface()
        {
            static juce::Typeface::Ptr tf = juce::Typeface::createSystemTypefaceFor (SkinData::CrucibleDisplay_ttf,
                                                                                    (size_t) SkinData::CrucibleDisplay_ttfSize);
            return tf;
        }

        // Colour from the JPEG, alpha from the grey channel of the PNG.
        const juce::Image& frameImage()
        {
            static juce::Image img = []
            {
                auto rgb = juce::ImageFileFormat::loadFrom (SkinData::frame_rgb_jpg, (size_t) SkinData::frame_rgb_jpgSize);
                auto alpha = juce::ImageFileFormat::loadFrom (SkinData::frame_alpha_png, (size_t) SkinData::frame_alpha_pngSize);
                const int w = rgb.getWidth(), h = rgb.getHeight();
                juce::Image out (juce::Image::ARGB, juce::jmax (1, w), juce::jmax (1, h), true);
                if (w <= 0 || h <= 0 || alpha.getWidth() != w || alpha.getHeight() != h)
                    return out;
                juce::Image::BitmapData dst (out, juce::Image::BitmapData::writeOnly);
                juce::Image::BitmapData sc (rgb, juce::Image::BitmapData::readOnly);
                juce::Image::BitmapData sa (alpha, juce::Image::BitmapData::readOnly);
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x)
                    {
                        const auto c = sc.getPixelColour (x, y);
                        const auto a = sa.getPixelColour (x, y);
                        const auto grey = (juce::uint8) juce::roundToInt ((a.getRed() + a.getGreen() + a.getBlue()) / 3.0f);
                        dst.setPixelColour (x, y, juce::Colour (c.getRed(), c.getGreen(), c.getBlue(), grey));
                    }
                return out;
            }();
            return img;
        }

        // Engraved lettering centred in the bar [barY, barY + barH).
        constexpr float kTextHeight = 40.0f, kTextStretch = 1.0f, kTextStroke = 0.6f;

        // Text cut into the wood: a light lip below, then a bold dark body shaded darker at the top (the
        // recess's upper wall is in shadow). The glyph outline is stroked to thicken the thin face.
        void engravedText (juce::Graphics& g, const juce::String& text, float fontHeight, float kerning,
                           int x, int barY, int barW, int barH)
        {
            // the outline is laid out once per text (paintOverChildren runs on every child repaint)
            static std::map<juce::String, juce::Path> cache;
            auto it = cache.find (text);
            if (it == cache.end())
            {
                const auto f = display (fontHeight).withExtraKerningFactor (kerning).withHorizontalScale (kTextStretch);
                juce::GlyphArrangement ga;
                ga.addLineOfText (f, text, 0.0f, 0.0f);
                juce::Path laid;
                ga.createPath (laid);
                it = cache.emplace (text, laid).first;
            }
            juce::Path p (it->second);
            const auto pb = p.getBounds();
            p.applyTransform (juce::AffineTransform::translation ((float) x + ((float) barW - pb.getWidth()) * 0.5f - pb.getX(),
                                                                  (float) barY + ((float) barH - pb.getHeight()) * 0.5f - pb.getY()));
            const juce::PathStrokeType stroke (kTextStroke, juce::PathStrokeType::mitered);
            const auto lip = juce::AffineTransform::translation (0.0f, 1.2f);
            g.setColour (juce::Colour (0xffd8b48c).withAlpha (0.45f));
            g.fillPath (p, lip);
            g.strokePath (p, stroke, lip);
            const auto r = p.getBounds();
            g.setGradientFill (juce::ColourGradient (juce::Colour (0xff2a1105), 0.0f, r.getY(),
                                                     juce::Colour (0xff4c2410), 0.0f, r.getBottom(), false));
            g.fillPath (p);
            g.strokePath (p, stroke);
            // the floor of the cut catches a little light below the shadowed upper wall
            juce::Graphics::ScopedSaveState save (g);
            g.reduceClipRegion (p);
            g.setColour (juce::Colour (0xff6e4226).withAlpha (0.55f));
            g.fillPath (p, juce::AffineTransform::translation (0.0f, 2.0f));
        }

        const juce::Image& streakTexture()
        {
            static juce::Image img = []
            {
                constexpr int n = 512;
                juce::Image out (juce::Image::ARGB, n, n, true);
                juce::Image::BitmapData d (out, juce::Image::BitmapData::writeOnly);
                juce::Random rnd (0x5eed1234);
                const float twoPi = juce::MathConstants<float>::twoPi;
                for (int y = 0; y < n; ++y)
                {
                    const float base = rnd.nextFloat() * 2.0f - 1.0f;
                    // a few sines with whole periods over 512 px (wavelength 512/k, k = 2..10), so the row tiles in x
                    float phase[3], amp[3];
                    int cyc[3];
                    for (int k = 0; k < 3; ++k)
                    {
                        cyc[k] = 2 + rnd.nextInt (9);
                        phase[k] = rnd.nextFloat() * twoPi;
                        amp[k] = 0.3f + rnd.nextFloat() * 0.4f;
                    }
                    for (int x = 0; x < n; ++x)
                    {
                        float v = base;
                        for (int k = 0; k < 3; ++k)
                            v += amp[k] * std::sin (twoPi * (float) cyc[k] * (float) x / (float) n + phase[k]);
                        v = juce::jlimit (-1.0f, 1.0f, v * 0.6f);
                        const auto a = (juce::uint8) juce::roundToInt (std::abs (v) * 10.0f);
                        d.setPixelColour (x, y, (v >= 0 ? juce::Colours::white : juce::Colours::black).withAlpha (a));
                    }
                }
                return out;
            }();
            return img;
        }
    }

    juce::Font fitDisplay (const juce::String& text, float nominalHeight, float maxWidth)
    {
        auto f = display (nominalHeight);
        const float need = juce::GlyphArrangement::getStringWidth (f, text);
        if (need <= maxWidth || need <= 0.0f || maxWidth <= 0.0f)
            return f;
        const float ratio = maxWidth / need;
        constexpr float minSqueeze = 0.78f, minShrink = 0.65f;
        if (ratio >= minSqueeze)
            return f.withHorizontalScale (ratio);
        const float shrink = juce::jmax (minShrink, ratio / minSqueeze);
        return display (nominalHeight * shrink).withHorizontalScale (minSqueeze);
    }

    juce::Font display (float height)
    {
        return juce::Font (juce::FontOptions (displayTypeface()).withHeight (height));
    }

    void drawFrame (juce::Graphics& g, juce::Rectangle<int> b)
    {
        const auto& img = frameImage();
        const int w = b.getWidth(), h = b.getHeight();
        const int sx[4] = { 0, 40, 1216, 1256 };
        const int sy[6] = { 0, 42, 96, 138, 880, 922 };
        const int dx[4] = { 0, 40, w - 40, w };
        const int dy[6] = { 0, 42, 96, 138, h - 42, h };

        const juce::Graphics::ScopedSaveState state (g);
        g.addTransform (juce::AffineTransform::translation ((float) b.getX(), (float) b.getY()));
        g.setImageResamplingQuality (juce::Graphics::highResamplingQuality);
        for (int r = 0; r < 5; ++r)
            for (int c = 0; c < 3; ++c)
                g.drawImage (img, dx[c], dy[r], dx[c + 1] - dx[c], dy[r + 1] - dy[r],
                             sx[c], sy[r], sx[c + 1] - sx[c], sy[r + 1] - sy[r]);

        engravedText (g, "COMPRESSION LENS", kTextHeight, 0.0f, 0, 0, w, 42);
        engravedText (g, "COSMIC CRUCIBLE ENGINEERING", kTextHeight, 0.0f, 0, h - 42, w, 42);
    }

    void drawBrushedMetal (juce::Graphics& g, juce::Rectangle<int> b)
    {
        static const struct { float at; juce::uint8 r, g, b; } stops[] = {
            { 0.00f, 29, 27, 26 }, { 0.08f, 33, 30, 28 }, { 0.16f, 37, 34, 32 }, { 0.24f, 39, 36, 34 },
            { 0.32f, 41, 38, 36 }, { 0.40f, 45, 41, 39 }, { 0.48f, 50, 45, 43 }, { 0.56f, 46, 42, 40 },
            { 0.64f, 44, 39, 37 }, { 0.72f, 41, 38, 36 }, { 0.80f, 35, 33, 31 }, { 0.88f, 33, 31, 29 },
            { 1.00f, 29, 28, 27 } };
        const auto fb = b.toFloat();
        juce::ColourGradient grad (juce::Colour (stops[0].r, stops[0].g, stops[0].b), fb.getX(), 0.0f,
                                   juce::Colour (stops[12].r, stops[12].g, stops[12].b), fb.getRight(), 0.0f, false);
        for (int i = 1; i < 12; ++i)
            grad.addColour (stops[i].at, juce::Colour (stops[i].r, stops[i].g, stops[i].b));
        g.setGradientFill (grad);
        g.fillRect (b);

        g.setFillType (juce::FillType (streakTexture(), juce::AffineTransform::translation ((float) b.getX(), (float) b.getY())));
        g.fillRect (b);
    }

    // button.png is a two-frame strip (147x52 each): raised on top, pressed below. Both frames share a body of
    // grey 13 with side walls shading 7 -> 13 over the outer 6 px. The raised frame has a light bevel along its
    // top edge and a dark band (grey 6) along its bottom; the pressed frame has the dark band on top and the
    // light lip along its bottom. Bands are 6 of 52 rows; the light profile below runs outer edge -> inner edge.
    void drawBevel (juce::Graphics& g, juce::Rectangle<float> bounds, bool pressed)
    {
        const float w = bounds.getWidth(), h = bounds.getHeight();
        const juce::Graphics::ScopedSaveState save (g);
        g.addTransform (juce::AffineTransform::translation (bounds.getX(), bounds.getY()));
        const float band = juce::jmax (3.0f, h * 6.0f / 52.0f);
        const float wall = juce::jmax (3.0f, w * 6.0f / 147.0f);
        const auto grey = [] (int v) { return juce::Colour ((juce::uint8) v, (juce::uint8) v, (juce::uint8) v); };

        g.setColour (grey (13));
        g.fillRect (0.0f, 0.0f, w, h);
        g.setGradientFill (juce::ColourGradient (grey (7), 0.0f, 0.0f, grey (13), wall, 0.0f, false));
        g.fillRect (0.0f, 0.0f, wall, h);
        g.setGradientFill (juce::ColourGradient (grey (7), w, 0.0f, grey (13), w - wall, 0.0f, false));
        g.fillRect (w - wall, 0.0f, wall, h);

        g.setColour (grey (6));
        g.fillRect (0.0f, pressed ? 0.0f : h - band, w, band);

        static const int prof[6] = { 114, 116, 119, 124, 132, 119 };
        const float y0 = pressed ? h : 0.0f;                  // outer edge of the light lip
        const float y1 = pressed ? h - band : band;           // inner edge
        juce::ColourGradient lip (grey (prof[0]), 0.0f, y0, grey (prof[5]), 0.0f, y1, false);
        for (int i = 1; i < 5; ++i)
            lip.addColour ((i + 0.5) / 6.0, grey (prof[i]));
        // the lip's ends fade into the dark side walls with a rounded corner, as in the bitmap
        juce::Path lipPath;
        lipPath.addRoundedRectangle (0.0f, juce::jmin (y0, y1), w, band, band * 0.9f);
        g.setGradientFill (lip);
        g.fillPath (lipPath);
        g.setGradientFill (juce::ColourGradient (grey (13).withAlpha (0.0f), wall, 0.0f, grey (7).withAlpha (0.85f), 0.0f, 0.0f, false));
        g.fillRect (0.0f, juce::jmin (y0, y1), wall, band);
        g.setGradientFill (juce::ColourGradient (grey (13).withAlpha (0.0f), w - wall, 0.0f, grey (7).withAlpha (0.85f), w, 0.0f, false));
        g.fillRect (w - wall, juce::jmin (y0, y1), wall, band);
    }

    void StepTab::setText (const juce::String& title)
    {
        text = title.toUpperCase();
        repaint();
    }

    void StepTab::setState (bool isCurrent, bool isDone, bool isSkipped, bool isReachable)
    {
        current = isCurrent;
        done = isDone;
        skipped = isSkipped;
        reachable = isReachable;
        repaint();
    }

    void StepTab::paint (juce::Graphics& g)
    {
        const float w = (float) getWidth(), h = (float) getHeight();
        const bool pressed = current || (isMouseButtonDown() && reachable);
        const float wall = juce::jmax (3.0f, w * 6.0f / 147.0f);
        drawBevel (g, { 0.0f, 0.0f, w, h }, pressed);

        // shrink the lettering when a narrow window leaves less room than the longest title needs
        const auto area0 = getLocalBounds().reduced ((int) wall + 2, 0);
        g.setFont (fitDisplay (text, 0.42f * h, (float) area0.getWidth()));
        // the face sits between the light lip and the dark band; pressed, the text drops by a pixel
        const auto area = getLocalBounds().reduced ((int) wall + 2, 0).translated (0, pressed ? 1 : -1);
        if (current)
        {
            g.setColour (juce::Colour (0xffffb347).withAlpha (0.25f));
            for (auto o : { juce::Point<int> (-1, 0), juce::Point<int> (1, 0), juce::Point<int> (0, 1) })
                g.drawText (text, area.translated (o.x, o.y), juce::Justification::centred, true);
        }
        g.setColour (current ? juce::Colour (0xffffb347) : skipped ? juce::Colour (0xff4a4a4a)
                     : done ? juce::Colour (0xffe8e8e8) : juce::Colour (0xff9a9a9a));
        g.drawText (text, area, juce::Justification::centred, true);
    }

    // ---------------------------------------------------------------- WizardLook
    namespace
    {
        void insetEdge (juce::Graphics& g, juce::Rectangle<int> b, bool focused)
        {
            if (focused)
            {
                g.setColour (accent.withAlpha (0.7f));
                g.drawRect (b, 1);
                return;
            }
            g.setColour (juce::Colours::black);
            g.fillRect (b.getX(), b.getY(), b.getWidth(), 1);
            g.fillRect (b.getX(), b.getY(), 1, b.getHeight());
            g.setColour (juce::Colours::white.withAlpha (0.08f));
            g.fillRect (b.getX(), b.getBottom() - 1, b.getWidth(), 1);
            g.fillRect (b.getRight() - 1, b.getY(), 1, b.getHeight());
        }

        void insetPanel (juce::Graphics& g, juce::Rectangle<int> b, bool focused = false)
        {
            g.setColour (screen);
            g.fillRect (b);
            insetEdge (g, b, focused);
        }
    }

    WizardLook::WizardLook()
    {
        auto s = juce::LookAndFeel_V4::getDarkColourScheme();
        using CS = juce::LookAndFeel_V4::ColourScheme;
        s.setUIColour (CS::windowBackground, juce::Colour (0xff1a1816));
        s.setUIColour (CS::widgetBackground, screen);
        s.setUIColour (CS::menuBackground, juce::Colour (0xff141312));
        s.setUIColour (CS::outline, juce::Colour (0xff000000));
        s.setUIColour (CS::defaultText, bodyText);
        s.setUIColour (CS::highlightedFill, selection);
        s.setUIColour (CS::defaultFill, accent);   // caret, level meter, slider thumbs (else V4 teal)
        s.setUIColour (CS::highlightedText, juce::Colours::white);
        s.setUIColour (CS::menuText, bodyText);
        setColourScheme (s);

        setColour (juce::Label::textColourId, labelText);
        setColour (juce::TextEditor::backgroundColourId, screen);
        setColour (juce::TextEditor::textColourId, bodyText);
        setColour (juce::TextEditor::highlightColourId, selection);
        setColour (juce::TextEditor::outlineColourId, juce::Colour (0xff000000));
        setColour (juce::TextEditor::focusedOutlineColourId, accent.withAlpha (0.7f));
        setColour (juce::ComboBox::backgroundColourId, screen);
        setColour (juce::ComboBox::textColourId, bodyText);
        setColour (juce::ComboBox::arrowColourId, accent);
        setColour (juce::ComboBox::outlineColourId, juce::Colour (0xff000000));
        setColour (juce::ListBox::backgroundColourId, screen);
        setColour (juce::PopupMenu::backgroundColourId, juce::Colour (0xff141312));
        setColour (juce::PopupMenu::highlightedBackgroundColourId, selection);
        setColour (juce::ScrollBar::thumbColourId, juce::Colour (0xff3a3836));
        setColour (juce::ProgressBar::backgroundColourId, screen);
        setColour (juce::ProgressBar::foregroundColourId, accent);
        setColour (juce::ToggleButton::textColourId, labelText);
        setColour (juce::ToggleButton::tickColourId, accent);
        setColour (juce::TableHeaderComponent::backgroundColourId, juce::Colour (0xff161616));
        setColour (juce::TableHeaderComponent::textColourId, labelText);
        setColour (juce::TableHeaderComponent::outlineColourId, juce::Colour (0xff000000));
        setColour (juce::AlertWindow::backgroundColourId, juce::Colour (0xff1a1816));
        setColour (juce::AlertWindow::textColourId, bodyText);
        setColour (juce::TextButton::textColourOnId, accent);
        setColour (juce::TextButton::textColourOffId, bodyText);
        setColour (juce::ResizableWindow::backgroundColourId, juce::Colour (0xff1a1816));
    }

    void WizardLook::drawButtonBackground (juce::Graphics& g, juce::Button& b, const juce::Colour&, bool over, bool down)
    {
        const auto r = b.getLocalBounds().toFloat();
        skin::drawBevel (g, r, down || b.getToggleState());
        if (over && b.isEnabled())
        {
            g.setColour (juce::Colours::white.withAlpha (0.03f));
            g.fillRect (r);
        }
    }

    void WizardLook::drawButtonText (juce::Graphics& g, juce::TextButton& b, bool, bool down)
    {
        const bool pressed = down || b.getToggleState();
        const float h = (float) b.getHeight();
        const auto area = b.getLocalBounds().reduced (6, 0).translated (0, pressed ? 1 : 0);
        const auto label = b.getButtonText().toUpperCase();
        g.setFont (fitDisplay (label, 0.5f * h, (float) area.getWidth()));
        g.setColour (! b.isEnabled() ? disabledText : b.getToggleState() ? accent : bodyText);
        g.drawFittedText (label, area, juce::Justification::centred, 1, 1.0f);   // ellipsis only past the limits
    }

    void WizardLook::fillTextEditorBackground (juce::Graphics& g, int w, int h, juce::TextEditor&)
    {
        g.setColour (screen);
        g.fillRect (0, 0, w, h);
    }

    void WizardLook::drawTextEditorOutline (juce::Graphics& g, int w, int h, juce::TextEditor& e)
    {
        insetEdge (g, { 0, 0, w, h }, e.hasKeyboardFocus (true) && ! e.isReadOnly());
    }

    void WizardLook::drawComboBox (juce::Graphics& g, int w, int h, bool, int, int, int, int, juce::ComboBox& box)
    {
        insetPanel (g, { 0, 0, w, h }, box.hasKeyboardFocus (true));
        const float cx = (float) w - 12.0f, cy = (float) h * 0.5f;
        juce::Path p;
        p.startNewSubPath (cx - 4.0f, cy - 2.0f);
        p.lineTo (cx, cy + 2.0f);
        p.lineTo (cx + 4.0f, cy - 2.0f);
        g.setColour (accent.withAlpha (box.isEnabled() ? 1.0f : 0.3f));
        g.strokePath (p, juce::PathStrokeType (1.8f));
    }

    void WizardLook::drawTickBox (juce::Graphics& g, juce::Component& c, float x, float y, float w, float h,
                                  bool ticked, bool enabled, bool, bool)
    {
        const float size = 16.0f;
        const juce::Rectangle<int> box (juce::roundToInt (x + (w - size) * 0.5f), juce::roundToInt (y + (h - size) * 0.5f),
                                        (int) size, (int) size);
        insetPanel (g, box);
        if (ticked)
        {
            juce::Path tick;
            const auto bf = box.toFloat();
            tick.startNewSubPath (bf.getX() + 3.5f, bf.getY() + 8.5f);
            tick.lineTo (bf.getX() + 6.5f, bf.getY() + 11.5f);
            tick.lineTo (bf.getX() + 12.5f, bf.getY() + 4.5f);
            g.setColour (c.findColour (juce::ToggleButton::tickColourId).withMultipliedAlpha (enabled ? 1.0f : 0.35f));
            g.strokePath (tick, juce::PathStrokeType (2.0f));
        }
    }

    void WizardLook::drawProgressBar (juce::Graphics& g, juce::ProgressBar& bar, int w, int h, double progress,
                                      const juce::String& textToShow)
    {
        int filledRight = 0;   // the amber part's right edge: text over it is drawn dark
        if (progress < 0.0 || progress > 1.0)
        {
            // indeterminate: V4's animated stripes, in amber
            const auto r = juce::Rectangle<int> (0, 0, w, h);
            insetPanel (g, r);
            const auto inner = r.reduced (1).toFloat();
            const float stripe = (float) h * 0.8f;
            const float offset = (float) (juce::Time::getMillisecondCounter() / 15 % (juce::uint32) juce::jmax (1, (int) (stripe * 2.0f)));
            juce::Graphics::ScopedSaveState save (g);
            g.reduceClipRegion (inner.toNearestInt());
            g.setColour (accent.withAlpha (0.8f));
            for (float x = inner.getX() - stripe * 2.0f + offset; x < inner.getRight(); x += stripe * 2.0f)
            {
                juce::Path p;
                p.addQuadrilateral (x, inner.getBottom(), x + stripe, inner.getBottom(), x + stripe * 2.0f, inner.getY(), x + stripe, inner.getY());
                g.fillPath (p);
            }
        }
        else
        {
            const auto r = juce::Rectangle<int> (0, 0, w, h);
            insetPanel (g, r);
            const auto inner = r.reduced (1);
            const int fw = juce::roundToInt ((double) inner.getWidth() * progress);
            if (fw > 0)
            {
                const auto fill = inner.withWidth (fw).toFloat();
                const auto c = bar.findColour (juce::ProgressBar::foregroundColourId);
                g.setGradientFill (juce::ColourGradient (c, 0.0f, fill.getY(), c.darker (0.4f), 0.0f, fill.getBottom(), false));
                g.fillRect (fill);
                filledRight = inner.getX() + fw;
            }
        }
        if (textToShow.isNotEmpty())
        {
            g.setFont (juce::Font (juce::FontOptions ((float) h * 0.6f)));
            const auto area = juce::Rectangle<int> (0, 0, w, h);
            {
                juce::Graphics::ScopedSaveState save (g);
                g.reduceClipRegion (area.withLeft (filledRight));
                g.setColour (juce::Colours::black.withAlpha (0.6f));
                g.drawText (textToShow, area.translated (1, 1), juce::Justification::centred, false);
                g.setColour (bodyText);
                g.drawText (textToShow, area, juce::Justification::centred, false);
            }
            if (filledRight > 0)
            {
                juce::Graphics::ScopedSaveState save (g);
                g.reduceClipRegion (area.withRight (filledRight));
                g.setColour (juce::Colour (0xff1a1208));
                g.drawText (textToShow, area, juce::Justification::centred, false);
            }
        }
    }

    void WizardLook::drawScrollbar (juce::Graphics& g, juce::ScrollBar&, int x, int y, int w, int h, bool vertical,
                                    int thumbStart, int thumbSize, bool over, bool down)
    {
        if (thumbSize <= 0)
            return;
        auto thumb = vertical ? juce::Rectangle<int> (x, y + thumbStart, w, thumbSize)
                              : juce::Rectangle<int> (x + thumbStart, y, thumbSize, h);
        thumb = thumb.reduced (2);
        g.setColour (over || down ? juce::Colour (0xff55524e) : juce::Colour (0xff3a3836));
        g.fillRoundedRectangle (thumb.toFloat(), (float) juce::jmin (thumb.getWidth(), thumb.getHeight()) * 0.5f);
    }

    void WizardLook::drawPopupMenuBackground (juce::Graphics& g, int w, int h)
    {
        g.fillAll (juce::Colour (0xff141312));
        g.setColour (juce::Colours::black);
        g.drawRect (0, 0, w, h, 1);
    }

    void WizardLook::drawTableHeaderBackground (juce::Graphics& g, juce::TableHeaderComponent& header)
    {
        auto r = header.getLocalBounds();
        g.setColour (header.findColour (juce::TableHeaderComponent::backgroundColourId));
        g.fillRect (r);
        g.setColour (header.findColour (juce::TableHeaderComponent::outlineColourId));
        g.fillRect (r.removeFromBottom (1));
        for (int i = header.getNumColumns (true); --i >= 0;)
            g.fillRect (header.getColumnPosition (i).getRight() - 1, 0, 1, r.getHeight());
    }
    // V4's alert box with the icon in the wizard's amber (V4 hard-codes teal) and a thin amber edge.
    void WizardLook::drawAlertBox (juce::Graphics& g, juce::AlertWindow& alert, const juce::Rectangle<int>& textArea,
                                   juce::TextLayout& textLayout)
    {
        const float cornerSize = 4.0f;
        g.setColour (accent.withAlpha (0.35f));
        g.drawRoundedRectangle (alert.getLocalBounds().toFloat(), cornerSize, 2.0f);
        const auto bounds = alert.getLocalBounds().reduced (1);
        g.reduceClipRegion (bounds);
        g.setColour (alert.findColour (juce::AlertWindow::backgroundColourId));
        g.fillRoundedRectangle (bounds.toFloat(), cornerSize);

        int iconSpaceUsed = 0;
        const int iconWidth = 80;
        int iconSize = juce::jmin (iconWidth + 50, bounds.getHeight() + 20);
        if (alert.containsAnyExtraComponents() || alert.getNumButtons() > 2)
            iconSize = juce::jmin (iconSize, textArea.getHeight() + 50);
        const juce::Rectangle<int> iconRect (iconSize / -10, iconSize / -10, iconSize, iconSize);

        if (alert.getAlertType() != juce::MessageBoxIconType::NoIcon)
        {
            juce::Path icon;
            juce::String character;
            juce::Colour colour;
            if (alert.getAlertType() == juce::MessageBoxIconType::WarningIcon)
            {
                character = "!";
                icon.addTriangle ((float) iconRect.getCentreX(), (float) iconRect.getY(),
                                  (float) iconRect.getRight(), (float) iconRect.getBottom(),
                                  (float) iconRect.getX(), (float) iconRect.getBottom());
                icon = icon.createPathWithRoundedCorners (5.0f);
                colour = juce::Colour (0x66ff2a00);
            }
            else
            {
                character = alert.getAlertType() == juce::MessageBoxIconType::InfoIcon ? "i" : "?";
                icon.addEllipse (iconRect.toFloat());
                colour = accent.withAlpha (0.4f);
            }
            juce::GlyphArrangement ga;
            ga.addFittedText (display ((float) iconRect.getHeight() * 0.9f), character,
                              (float) iconRect.getX(), (float) iconRect.getY(),
                              (float) iconRect.getWidth(), (float) iconRect.getHeight(),
                              juce::Justification::centred, false);
            ga.createPath (icon);
            icon.setUsingNonZeroWinding (false);
            g.setColour (colour);
            g.fillPath (icon);
            iconSpaceUsed = iconWidth;
        }

        g.setColour (alert.findColour (juce::AlertWindow::textColourId));
        const juce::Rectangle<int> alertBounds (bounds.getX() + iconSpaceUsed, 30, bounds.getWidth(),
                                                bounds.getHeight() - getAlertWindowButtonHeight() - 20);
        textLayout.draw (g, alertBounds.toFloat());
    }
}
