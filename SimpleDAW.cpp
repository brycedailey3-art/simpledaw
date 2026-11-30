// SimpleDAW v1 — bare-bones single-track audio editor.
// One track. Drag audio files from Explorer onto the timeline.
// Chop (Split at playhead), move clips, delete clips, play/stop.
// No instruments, no recording, no monitoring.

#include <JuceHeader.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <vector>

static juce::String formatTime (double seconds)
{
    const int mins = (int) (seconds / 60.0);
    const double secs = seconds - mins * 60.0;
    return juce::String::formatted ("%d:%04.1f", mins, secs);
}

static const juce::Colour kPalette[] =
{
    juce::Colour (0xff4a90d9), juce::Colour (0xff7bc47f), juce::Colour (0xffe0a458),
    juce::Colour (0xffc06c9e), juce::Colour (0xff8e7cc3), juce::Colour (0xff5bc0be),
    juce::Colour (0xffd66853), juce::Colour (0xff9db2ce)
};

//==============================================================================
struct Clip
{
    Clip() { peaks.assign (1024, { 0.0f, 0.0f }); }

    int id = 0;
    juce::String name;
    juce::AudioBuffer<float> buffer;
    double sampleRate = 44100.0;
    std::atomic<int64_t> startSample { 0 };
    juce::Colour colour { juce::Colours::steelblue };
    std::vector<std::pair<float, float>> peaks; // min/max per bucket, fixed size
    int numPeaksUsed = 1024;

    int64_t getEndSample (double timelineRate) const
    {
        return startSample.load() + (int64_t) std::llround (getLengthSeconds() * timelineRate);
    }
    double getLengthSeconds() const
    {
        return buffer.getNumSamples() / sampleRate;
    }
    void buildPeaks()
    {
        const int total = buffer.getNumSamples();
        numPeaksUsed = 1024;
        if (total <= 0) return;
        const int chans = buffer.getNumChannels();
        for (int b = 0; b < 1024; ++b)
        {
            const int s0 = (int) ((int64_t) b * total / 1024);
            const int s1 = (int) ((int64_t) (b + 1) * total / 1024);
            float mn = 0.0f, mx = 0.0f;
            for (int ch = 0; ch < chans; ++ch)
            {
                const float* d = buffer.getReadPointer (ch);
                for (int s = s0; s < s1; ++s)
                {
                    const float v = d[s];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
            }
            peaks[(size_t) b] = { mn, mx };
        }
    }
    void truncatePeaks (int keptSamples, int originalTotal)
    {
        if (originalTotal <= 0) { numPeaksUsed = 0; return; }
        numPeaksUsed = juce::jmax (1, (int) ((int64_t) keptSamples * 1024 / originalTotal));
    }
};

//==============================================================================
class ClipPlayer : public juce::AudioSource
{
public:
    void setClipData (std::vector<std::unique_ptr<Clip>>* clips, juce::CriticalSection* lock)
    {
        clipList = clips;
        clipLock = lock;
    }

    void prepareToPlay (int, double sampleRate) override { deviceRate.store (sampleRate); }
    void releaseResources() override {}

    void getNextAudioBlock (const juce::AudioSourceChannelInfo& info) override
    {
        info.clearActiveBufferRegion();
        if (! playing.load() || clipList == nullptr || clipLock == nullptr) return;
        juce::ScopedLock sl (*clipLock);
        const double rate = getRate();
        const int numChans = info.buffer->getNumChannels();
        const int64_t pos = playhead.load();
        for (int n = 0; n < info.numSamples; ++n)
        {
            const int64_t t = pos + n;
            for (auto& c : *clipList)
            {
                const int64_t cs = c->startSample.load();
                const int64_t ce = c->getEndSample (rate);
                if (t < cs || t >= ce) continue;
                const double srcPos = (double) (t - cs) * c->sampleRate / rate;
                const int i0 = (int) srcPos;
                const int total = c->buffer.getNumSamples();
                if (i0 < 0 || i0 >= total) continue;
                const double frac = srcPos - i0;
                const int i1 = juce::jmin (i0 + 1, total - 1);
                for (int ch = 0; ch < numChans; ++ch)
                {
                    const int srcCh = juce::jmin (ch, c->buffer.getNumChannels() - 1);
                    const float* d = c->buffer.getReadPointer (srcCh);
                    info.buffer->addSample (ch, info.startSample + n,
                                            d[i0] + (float) (frac * (d[i1] - d[i0])));
                }
            }
        }
        playhead.store (pos + info.numSamples);
        const int64_t end = totalEnd.load();
        if (end > 0 && playhead.load() >= end)
        {
            playing.store (false);
            playhead.store (end);
        }
    }

    void start()
    {
        if (totalEnd.load() <= 0) return;
        if (playhead.load() >= totalEnd.load()) playhead.store (0);
        playing.store (true);
    }
    void stop() { playing.store (false); }
    bool isPlaying() const { return playing.load(); }
    void seek (double seconds) { playhead.store ((int64_t) (seconds * getRate())); }
    double getPositionSeconds() const { return playhead.load() / getRate(); }
    double getRate() const { return deviceRate.load() > 0.0 ? deviceRate.load() : 44100.0; }

    std::atomic<int64_t> playhead { 0 };
    std::atomic<int64_t> totalEnd { 0 };

private:
    std::vector<std::unique_ptr<Clip>>* clipList = nullptr;
    juce::CriticalSection* clipLock = nullptr;
    std::atomic<double> deviceRate { 44100.0 };
    std::atomic<bool> playing { false };
};

//==============================================================================
class TimelineComponent : public juce::Component,
                          public juce::FileDragAndDropTarget
{
public:
    TimelineComponent (ClipPlayer& p, std::vector<std::unique_ptr<Clip>>& clips, juce::CriticalSection& lock)
        : player (p), clipList (clips), clipLock (lock)
    {
        setWantsKeyboardFocus (true);
    }

    void setPixelsPerSecond (double v)
    {
        pxPerSec = juce::jlimit (10.0, 600.0, v);
        updateSize();
        repaint();
    }
    double xToSeconds (int x) const { return x / pxPerSec; }
    int secondsToX (double s) const { return (int) std::llround (s * pxPerSec); }
    double totalSeconds() const { return player.totalEnd.load() / player.getRate(); }

    void updateSize()
    {
        const int w = juce::jmax (juce::jmax (getParentWidth(), 400), secondsToX (totalSeconds()) + 200);
        setSize (w, getHeight() > 0 ? getHeight() : 240);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff1a1d21));
        // ruler
        g.setColour (juce::Colour (0xff2a2e33));
        g.fillRect (0, 0, getWidth(), 28);
        g.setColour (juce::Colours::lightgrey);
        g.setFont (11.0f);
        const double step = pxPerSec >= 150.0 ? 1.0 : pxPerSec >= 60.0 ? 2.0 : 5.0;
        for (double s = 0.0; secondsToX (s) < getWidth(); s += step)
        {
            const int x = secondsToX (s);
            g.drawLine ((float) x, 18.0f, (float) x, 28.0f, 1.0f);
            g.drawText (formatTime (s), x + 3, 2, 70, 14, juce::Justification::left, false);
        }
        // lane
        const int laneY = 40, laneH = 140;
        g.setColour (juce::Colour (0xff232629));
        g.fillRect (0, laneY, getWidth(), laneH);
        {
            juce::ScopedLock sl (clipLock);
            for (auto& c : clipList) drawClip (g, *c, laneY, laneH);
        }
        // playhead
        const int px = secondsToX (player.getPositionSeconds());
        g.setColour (juce::Colours::red);
        g.drawLine ((float) px, 0.0f, (float) px, (float) getHeight(), 2.0f);
        if (clipList.empty())
        {
            g.setColour (juce::Colours::grey);
            g.setFont (16.0f);
            g.drawText ("Drag an audio file from Explorer and drop it here",
                        getLocalBounds().withTrimmedTop (laneY), juce::Justification::centred, true);
        }
    }

    void drawClip (juce::Graphics& g, Clip& clip, int laneY, int laneH)
    {
        const double rate = player.getRate();
        const int x = secondsToX (clip.startSample.load() / rate);
        const int w = juce::jmax (2, secondsToX (clip.getLengthSeconds()));
        juce::Rectangle<int> r (x, laneY, w, laneH);
        g.setColour (clip.colour);
        g.fillRect (r);
        if (clip.id == selectedId)
        {
            g.setColour (juce::Colours::white);
            g.drawRect (r, 2);
        }
        g.setColour (juce::Colour (0xccffffff));
        const int n = clip.numPeaksUsed;
        for (int px = 0; px < w && n > 0; ++px)
        {
            const int b = (int) ((int64_t) px * n / w);
            const auto [mn, mx] = clip.peaks[(size_t) b];
            const int yTop = laneY + (int) ((1.0f - mx) * laneH * 0.5f);
            const int yBot = laneY + (int) ((1.0f - mn) * laneH * 0.5f);
            g.drawLine ((float) (x + px), (float) yTop, (float) (x + px), (float) yBot, 1.0f);
        }
        g.setColour (juce::Colours::white);
        g.setFont (12.0f);
        g.drawText (clip.name, r.reduced (4, 4), juce::Justification::topLeft, true);
    }

    void mouseDown (const juce::MouseEvent& e) override
    {
        grabKeyboardFocus();
        Clip* hit = clipAt (e.x, e.y);
        if (hit != nullptr)
        {
            selectedId = hit->id;
            dragClip = hit;
            dragStartX = e.x;
            dragStartSample = hit->startSample.load();
            draggingClip = true;
        }
        else
        {
            selectedId = -1;
            scrubbing = true;
            player.seek (xToSeconds (e.x));
        }
        repaint();
    }
    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (draggingClip && dragClip != nullptr)
        {
            const double dxSec = (e.x - dragStartX) / pxPerSec;
            int64_t ns = dragStartSample + (int64_t) (dxSec * player.getRate());
            if (ns < 0) ns = 0;
            dragClip->startSample.store (ns);
            updateTotalEnd();
            repaint();
        }
        else if (scrubbing)
        {
            player.seek (xToSeconds (e.x));
            repaint();
        }
    }
    void mouseUp (const juce::MouseEvent&) override
    {
        draggingClip = false;
        dragClip = nullptr;
        scrubbing = false;
    }

    bool isInterestedInFileDrag (const juce::StringArray&) override { return true; }
    void filesDropped (const juce::StringArray& files, int x, int) override
    {
        loadFiles (files, xToSeconds (x));
    }

    void loadFiles (const juce::StringArray& files, double atSeconds)
    {
        juce::AudioFormatManager fm;
        fm.registerBasicFormats();
        double placeAt = atSeconds;
        for (const auto& f : files)
        {
            juce::File file (f);
            if (! file.existsAsFile()) continue;
            std::unique_ptr<juce::AudioFormatReader> reader (fm.createReaderFor (file));
            if (reader == nullptr) continue;
            auto clip = std::make_unique<Clip>();
            clip->id = nextClipId++;
            clip->name = file.getFileNameWithoutExtension();
            clip->sampleRate = reader->sampleRate;
            clip->buffer.setSize ((int) reader->numChannels, (int) reader->lengthInSamples);
            reader->read (&clip->buffer, 0, (int) reader->lengthInSamples, 0, true, true);
            clip->colour = kPalette[(size_t) (clip->id % 8)];
            clip->buildPeaks();
            const double lenSec = clip->getLengthSeconds();
            clip->startSample.store ((int64_t) (placeAt * player.getRate()));
            placeAt += lenSec + 0.1;
            {
                juce::ScopedLock sl (clipLock);
                clipList.push_back (std::move (clip));
            }
            updateTotalEnd();
        }
        updateSize();
        repaint();
    }

    void splitSelectedAtPlayhead()
    {
        if (selectedId < 0) return;
        Clip* clip = nullptr;
        {
            juce::ScopedLock sl (clipLock);
            for (auto& c : clipList)
                if (c->id == selectedId) clip = c.get();
        }
        if (clip == nullptr) return;
        const double rate = player.getRate();
        const int64_t ph = player.playhead.load();
        const int64_t cs = clip->startSample.load();
        const int64_t ce = clip->getEndSample (rate);
        if (ph <= cs || ph >= ce) return;
        const int64_t cutClipSamples = (int64_t) ((ph - cs) * clip->sampleRate / rate);
        const int total = clip->buffer.getNumSamples();
        if (cutClipSamples <= 0 || cutClipSamples >= total) return;
        auto right = std::make_unique<Clip>();
        right->id = nextClipId++;
        right->name = clip->name;
        right->sampleRate = clip->sampleRate;
        right->colour = clip->colour;
        const int rightLen = total - (int) cutClipSamples;
        right->buffer.setSize (clip->buffer.getNumChannels(), rightLen);
        for (int ch = 0; ch < clip->buffer.getNumChannels(); ++ch)
            right->buffer.copyFrom (ch, 0, clip->buffer, ch, (int) cutClipSamples, rightLen);
        right->startSample.store (ph);
        right->buildPeaks();
        {
            juce::ScopedLock sl (clipLock);
            clip->buffer.setSize (clip->buffer.getNumChannels(), (int) cutClipSamples, true, false, false);
            clip->truncatePeaks ((int) cutClipSamples, total);
            clipList.push_back (std::move (right));
        }
        updateTotalEnd();
        repaint();
    }

    void deleteSelected()
    {
        if (selectedId < 0) return;
        {
            juce::ScopedLock sl (clipLock);
            clipList.erase (std::remove_if (clipList.begin(), clipList.end(),
                                            [&](const std::unique_ptr<Clip>& c) { return c->id == selectedId; }),
                            clipList.end());
        }
        selectedId = -1;
        updateTotalEnd();
        updateSize();
        repaint();
    }

    void updateTotalEnd()
    {
        const double rate = player.getRate();
        int64_t end = 0;
        {
            juce::ScopedLock sl (clipLock);
            for (auto& c : clipList) end = juce::jmax (end, c->getEndSample (rate));
        }
        player.totalEnd.store (end);
    }

private:
    Clip* clipAt (int x, int y)
    {
        const int laneY = 40, laneH = 140;
        if (y < laneY || y >= laneY + laneH) return nullptr;
        const double rate = player.getRate();
        juce::ScopedLock sl (clipLock);
        for (auto it = clipList.rbegin(); it != clipList.rend(); ++it)
        {
            Clip* c = it->get();
            const int cx = secondsToX (c->startSample.load() / rate);
            const int cw = juce::jmax (2, secondsToX (c->getLengthSeconds()));
            if (x >= cx && x < cx + cw) return c;
        }
        return nullptr;
    }

    ClipPlayer& player;
    std::vector<std::unique_ptr<Clip>>& clipList;
    juce::CriticalSection& clipLock;
    double pxPerSec = 100.0;
    int selectedId = -1;
    Clip* dragClip = nullptr;
    int dragStartX = 0;
    int64_t dragStartSample = 0;
    bool draggingClip = false;
    bool scrubbing = false;
    int nextClipId = 1;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (TimelineComponent)
};

//==============================================================================
class MainComponent : public juce::Component,
                      public juce::Button::Listener,
                      public juce::Slider::Listener,
                      public juce::Timer
{
public:
    MainComponent() : timeline (clipPlayer, clips, clipLock)
    {
        clipPlayer.setClipData (&clips, &clipLock);
        playButton.setButtonText ("Play");
        stopButton.setButtonText ("Stop");
        splitButton.setButtonText ("Split");
        deleteButton.setButtonText ("Delete");
        playButton.addListener (this);
        stopButton.addListener (this);
        splitButton.addListener (this);
        deleteButton.addListener (this);
        addAndMakeVisible (playButton);
        addAndMakeVisible (stopButton);
        addAndMakeVisible (splitButton);
        addAndMakeVisible (deleteButton);
        timeLabel.setText ("0:00.0 / 0:00.0", juce::dontSendNotification);
        timeLabel.setJustificationType (juce::Justification::centredLeft);
        addAndMakeVisible (timeLabel);
        zoomLabel.setText ("Zoom", juce::dontSendNotification);
        addAndMakeVisible (zoomLabel);
        zoomSlider.setSliderStyle (juce::Slider::LinearHorizontal);
        zoomSlider.setRange (20.0, 400.0, 1.0);
        zoomSlider.setValue (100.0, juce::dontSendNotification);
        zoomSlider.setTextBoxStyle (juce::Slider::NoTextBox, false, 0, 0);
        zoomSlider.addListener (this);
        addAndMakeVisible (zoomSlider);
        viewport.setViewedComponent (&timeline, false);
        viewport.setScrollBarsShown (true, false);
        addAndMakeVisible (viewport);
        setWantsKeyboardFocus (true);
        sourcePlayer.setSource (&clipPlayer);
        deviceManager.initialiseWithDefaultDevices (0, 2);
        deviceManager.addAudioCallback (&sourcePlayer);
        startTimerHz (30);
    }

    ~MainComponent() override
    {
        stopTimer();
        deviceManager.removeAudioCallback (&sourcePlayer);
        sourcePlayer.setSource (nullptr);
    }

    void resized() override
    {
        auto area = getLocalBounds();
        auto top = area.removeFromTop (44);
        playButton.setBounds (top.removeFromLeft (70).reduced (4));
        stopButton.setBounds (top.removeFromLeft (70).reduced (4));
        splitButton.setBounds (top.removeFromLeft (70).reduced (4));
        deleteButton.setBounds (top.removeFromLeft (80).reduced (4));
        timeLabel.setBounds (top.removeFromLeft (170).reduced (4));
        zoomLabel.setBounds (top.removeFromLeft (45).reduced (4));
        zoomSlider.setBounds (top.removeFromLeft (160).reduced (4));
        viewport.setBounds (area);
        timeline.setSize (timeline.getWidth(), area.getHeight());
        timeline.updateSize();
    }

    void buttonClicked (juce::Button* b) override
    {
        if (b == &playButton) clipPlayer.start();
        else if (b == &stopButton) clipPlayer.stop();
        else if (b == &splitButton) timeline.splitSelectedAtPlayhead();
        else if (b == &deleteButton) timeline.deleteSelected();
    }

    void sliderValueChanged (juce::Slider* s) override
    {
        if (s == &zoomSlider) timeline.setPixelsPerSecond (s->getValue());
    }

    bool keyPressed (const juce::KeyPress& key) override
    {
        if (key.isKeyCode (juce::KeyPress::spaceKey))
        {
            if (clipPlayer.isPlaying()) clipPlayer.stop(); else clipPlayer.start();
            return true;
        }
        if (key.getKeyCode() == 's' || key.getKeyCode() == 'S')
        {
            timeline.splitSelectedAtPlayhead();
            return true;
        }
        if (key.isKeyCode (juce::KeyPress::deleteKey) || key.isKeyCode (juce::KeyPress::backspaceKey))
        {
            timeline.deleteSelected();
            return true;
        }
        return false;
    }

    void timerCallback() override
    {
        const double pos = clipPlayer.getPositionSeconds();
        const double total = timeline.totalSeconds();
        timeLabel.setText (formatTime (pos) + " / " + formatTime (total), juce::dontSendNotification);
        timeline.repaint();
    }

private:
    juce::AudioDeviceManager deviceManager;
    ClipPlayer clipPlayer;
    juce::AudioSourcePlayer sourcePlayer;
    std::vector<std::unique_ptr<Clip>> clips;
    juce::CriticalSection clipLock;
    TimelineComponent timeline;
    juce::Viewport viewport;
    juce::TextButton playButton, stopButton, splitButton, deleteButton;
    juce::Label timeLabel, zoomLabel;
    juce::Slider zoomSlider;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MainComponent)
};

//==============================================================================
class MainWindow : public juce::DocumentWindow
{
public:
    MainWindow (juce::String name)
        : DocumentWindow (name, juce::Colours::darkgrey, DocumentWindow::allButtons)
    {
        setUsingNativeTitleBar (true);
        setContentOwned (new MainComponent(), true);
        setResizable (true, true);
        centreWithSize (1100, 620);
        setVisible (true);
    }

    void closeButtonPressed() override
    {
        juce::JUCEApplication::getInstance()->systemRequestedQuit();
    }

private:
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MainWindow)
};

//==============================================================================
class SimpleDAWApplication : public juce::JUCEApplication
{
public:
    const juce::String getApplicationName() override { return "SimpleDAW"; }
    const juce::String getApplicationVersion() override { return "1.0.0"; }
    bool moreThanOneInstanceAllowed() override { return true; }

    void initialise (const juce::String&) override
    {
        mainWindow = std::make_unique<MainWindow> (getApplicationName());
    }
    void shutdown() override { mainWindow = nullptr; }
    void systemRequestedQuit() override { quit(); }

private:
    std::unique_ptr<MainWindow> mainWindow;
};

START_JUCE_APPLICATION (SimpleDAWApplication)
