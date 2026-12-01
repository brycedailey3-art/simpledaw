// SimpleDAW v2.3 - multi-track audio editor.
// Drag audio files from Explorer onto any track lane or track header.
// Tools (top bar, Studio One style): Select (pointer), Razor (splits a clip
// where you click), Delete. '+' adds a track at once, no dialog.
// Menu bar (top): File > Export Mixdown (WAV, name + folder dialog).
// Chop (S key: split at playhead), move clips, delete clips, play/stop.
// Grid snap: cursor, razor and clip moves snap to the grid; the Snap box
// sets the steps (1/4, 1/8, 1/16, 1/32); hold Shift while moving to turn
// snap off. Ruler click moves the playhead; lane clicks never move it.
// Track control strips (Studio One style): volume fader with the 3-band EQ
// (100 Hz / 700 Hz / 10 kHz shelf) right next to it (always visible), pan,
// mute, solo, level meter. Click a strip to select the track; double-click
// the name to rename it. New tracks auto-name Track 1, Track 2, ...
// X opens the channel editor (free-floating window): 3-band EQ + CLA-2A
// style compressor (Gain + Reduction), plus a blank plugin drop area.
// Bottom transport bar (centred): return to zero, rewind, stop, play,
// fast forward, loop, time display (bars.beats only), tempo, metronome,
// master fader. Browser and Mixer buttons stay at the right.
// Mixer below the tracks: one channel per track (1:1), Inserts + opens a
// searchable plugin window, Mute/Solo, fader, meter; Main master channel
// at the right, separated by a gap; all channels route into Main.
// Browser (right side): FX / piano / folder tabs, blank for now; F5 toggles.
// Loop bar above the ruler: drag to draw a loop region, drag a locator
// to resize it, drag inside it to move it, double-click it to toggle loop.
// The cursor turns into a pencil over the loop bar. Exports render only
// the range between the loop points. 4/4 only.
// Keyboard: Space = play/stop, '.' or '>' = return to zero, '/' = toggle
// loop, P = loop around the selected clip, S = split, Delete = delete clip,
// Shift+T = delete track, Ctrl+C / Ctrl+V = copy/paste clips,
// Ctrl+Z = undo, Ctrl+Y = redo, C = metronome on/off, X = channel editor,
// F5 = browser.
// Lock-free audio thread: ClipPlayer reads track and clip snapshots through
// atomic shared_ptrs, and the UI swaps in new snapshots (copy-on-write).
// The callback takes no lock, reads no files, and allocates nothing in
// steady state.

#include <JuceHeader.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <vector>

static const juce::Colour kPalette[] =
{
    juce::Colour (0xff4a90d9), juce::Colour (0xff6fb1f2), juce::Colour (0xff2f6fb0),
    juce::Colour (0xff8ec8f8), juce::Colour (0xff3d7ab8), juce::Colour (0xffa8d0f5),
    juce::Colour (0xff5b8fd6), juce::Colour (0xff7fb3e8)
};

//==============================================================================
// Shared track + transport state. Audio thread reads it via atomics;
// the UI writes it from sliders and buttons.
// TrackState is per track; GlobalState is shared (tempo, loop, metronome, master).
struct TrackState
{
    std::atomic<float>  volume { 1.0f };        // 0..1, default 100%
    std::atomic<float>  pan { 0.0f };           // -1 (L) .. +1 (R), default centre
    std::atomic<bool>   muted { false };
    std::atomic<bool>   solo { false };
    std::atomic<float>  eqLowDb { 0.0f };       // -12..+12 dB, 100 Hz low shelf
    std::atomic<float>  eqMidDb { 0.0f };       // -12..+12 dB, 700 Hz peak
    std::atomic<float>  eqHighDb { 0.0f };      // -12..+12 dB, 10 kHz high shelf
    std::atomic<float>  compGainDb { 0.0f };    // -12..+12 dB makeup gain (CLA-2A style)
    std::atomic<float>  compReduction { 0.0f }; // 0..100, compressor amount
    std::atomic<float>  trackPeak { 0.0f };     // post-EQ, pre-master peak (0..1+)
};

struct GlobalState
{
    std::atomic<float>  masterVolume { 1.0f };  // 0..1, default 100%
    std::atomic<double> tempoBpm { 120.0 };
    std::atomic<bool>   loopEnabled { false };
    std::atomic<double> loopStartSec { 0.0 };   // left loop locator (seconds)
    std::atomic<double> loopEndSec { 0.0 };     // right loop locator (seconds)
    std::atomic<bool>   metronomeEnabled { false };
    std::atomic<float>  masterPeak { 0.0f };    // post-master peak (0..1+)
};

// One track: its state, its clips, and its per-track DSP (audio thread only).
// Tracks live in shared_ptrs, so a Track's address never moves.
// Clips are lock-free: the clip list is an immutable snapshot behind an
// atomic shared_ptr. The UI copies the list, mutates the copy, and swaps it
// in with one atomic store. The audio thread only loads the snapshot — it
// never takes a lock. Clips are immutable once published, except startSample
// (atomic), which is all a clip move touches.
struct Clip; // defined below
struct Track
{
    using ClipList = std::vector<std::shared_ptr<Clip>>;
    Track() { clips.store (std::make_shared<const ClipList>()); }
    TrackState state;
    std::atomic<std::shared_ptr<const ClipList>> clips;
    juce::String name;
    juce::dsp::IIR::Filter<float> eqLow[2], eqMid[2], eqHigh[2];
    double lastEqRate = -1.0;
    float lastLowDb = 0.0f, lastMidDb = 0.0f, lastHighDb = 0.0f;
    float compGainSmooth = 1.0f; // smoothed linear compressor gain

    std::shared_ptr<const ClipList> loadClips() const { return clips.load(); }
    template <typename F> void modifyClips (F&& f)
    {
        auto copy = std::make_shared<ClipList> (*clips.load());
        f (*copy);
        clips.store (std::make_shared<const ClipList> (std::move (*copy)));
    }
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
    using TrackList = std::vector<std::shared_ptr<Track>>;
    // The UI publishes the track list after every structural change
    // (add/delete/restore). The audio thread only loads this snapshot, so a
    // track deleted mid-playback stays alive until the callback drops it.
    void publishTracks (const std::vector<std::shared_ptr<Track>>& t)
    {
        playerTracks.store (std::make_shared<const TrackList> (t));
    }
    void setGlobalState (GlobalState* g) { global = g; }

    void prepareToPlay (int samplesPerBlockExpected, double sampleRate) override
    {
        deviceRate.store (sampleRate);
        lastBlockSize = juce::jmax (1, samplesPerBlockExpected);
        // Pre-size well past any real device block, so the callback never
        // allocates. The grow check in getNextAudioBlock stays as a safety net.
        tempBuffer.setSize (2, juce::jmax (lastBlockSize, 8192));
    }
    void releaseResources() override {}

    void getNextAudioBlock (const juce::AudioSourceChannelInfo& info) override
    {
        info.clearActiveBufferRegion();
        const bool isPlaying = playing.load();
        const int numChans = info.buffer->getNumChannels();
        const double rate = getRate();
        const int64_t pos = playhead.load();
        const int64_t end = totalEnd.load();
        const bool looping = isLoopActive();
        int64_t loopStartS = 0, loopEndS = 0, loopLenS = 0;
        if (looping && global != nullptr)
        {
            loopStartS = (int64_t) (global->loopStartSec.load() * rate);
            loopEndS = (int64_t) (global->loopEndSec.load() * rate);
            loopLenS = juce::jmax<int64_t> (1, loopEndS - loopStartS);
        }

        if (global == nullptr) return;

        // Advance the shared playhead.
        if (isPlaying && end > 0)
        {
            int64_t newPos = pos + info.numSamples;
            if (looping)
            {
                if (newPos >= loopEndS) newPos = loopStartS + (newPos - loopEndS) % loopLenS;
            }
            else if (newPos >= end)
            {
                newPos = end;
                playing.store (false);
            }
            playhead.store (newPos);
        }

        // One atomic load of the track snapshot: the list the UI published
        // last. Tracks deleted since then stay alive in this snapshot.
        auto trackList = playerTracks.load();
        if (! isPlaying || trackList == nullptr)
        {
            global->masterPeak.store (0.0f);
            return;
        }

        if (tempBuffer.getNumSamples() < info.numSamples)
            tempBuffer.setSize (2, info.numSamples, true, true, false);

        // Solo: if any track is soloed, only soloed tracks sound.
        bool anySolo = false;
        for (auto& t : *trackList)
            if (t->state.solo.load()) { anySolo = true; break; }

        for (auto& t : *trackList)
        {
            TrackState& s = t->state;
            if (s.muted.load() || (anySolo && ! s.solo.load()))
            {
                s.trackPeak.store (0.0f);
                continue;
            }
            tempBuffer.clear();
            // Render this track's clips into the temp buffer. No lock: the
            // clip list is an immutable snapshot, and clips only change
            // position via the atomic startSample.
            {
                auto clipList = t->loadClips();
                for (int n = 0; n < info.numSamples; ++n)
                {
                    int64_t tt = pos + n;
                    if (looping)
                    {
                        if (tt >= loopEndS) tt = loopStartS + (tt - loopEndS) % loopLenS;
                    }
                    else if (tt >= end) break;
                    for (auto& c : *clipList)
                    {
                        const int64_t cs = c->startSample.load();
                        const int64_t ce = c->getEndSample (rate);
                        if (tt < cs || tt >= ce) continue;
                        const double srcPos = (double) (tt - cs) * c->sampleRate / rate;
                        const int i0 = (int) srcPos;
                        const int total = c->buffer.getNumSamples();
                        if (i0 < 0 || i0 >= total) continue;
                        const double frac = srcPos - i0;
                        const int i1 = juce::jmin (i0 + 1, total - 1);
                        for (int ch = 0; ch < numChans; ++ch)
                        {
                            const int srcCh = juce::jmin (ch, c->buffer.getNumChannels() - 1);
                            const float* d = c->buffer.getReadPointer (srcCh);
                            tempBuffer.addSample (ch, n, d[i0] + (float) (frac * (d[i1] - d[i0])));
                        }
                    }
                }
            }

            updateEqIfNeeded (*t, rate);

            // 3-band EQ (low shelf 100 Hz / peak 700 Hz / high shelf 10 kHz)
            juce::dsp::AudioBlock<float> block (tempBuffer);
            auto region = block.getSubBlock (0, (size_t) info.numSamples);
            const int eqChans = juce::jmin (numChans, 2);
            for (int ch = 0; ch < eqChans; ++ch)
            {
                auto chBlock = region.getSingleChannelBlock ((size_t) ch);
                juce::dsp::ProcessContextReplacing<float> ctx (chBlock);
                t->eqLow[ch].process (ctx);
                t->eqMid[ch].process (ctx);
                t->eqHigh[ch].process (ctx);
            }

            // CLA-2A style compressor: Reduction sets the threshold, Gain is makeup.
            applyCompressor (*t, tempBuffer, info.numSamples);

            // Track level (post-EQ/comp, pre-master)
            s.trackPeak.store (measurePeak (tempBuffer, info.numSamples));

            // Pan (linear balance law, unity at centre) + track volume
            const float vol = s.volume.load();
            const float pan = s.pan.load();
            const float leftGain  = (pan <= 0.0f) ? 1.0f : 1.0f - pan;
            const float rightGain = (pan >= 0.0f) ? 1.0f : 1.0f + pan;
            if (numChans > 0) tempBuffer.applyGain (0, 0, info.numSamples, leftGain * vol);
            if (numChans > 1) tempBuffer.applyGain (1, 0, info.numSamples, rightGain * vol);

            // Mix this track into the output buffer.
            for (int ch = 0; ch < numChans; ++ch)
                info.buffer->addFrom (ch, info.startSample, tempBuffer, ch, 0, info.numSamples);
        }

        // Master volume (all track channels route into Main).
        const float mvol = global->masterVolume.load();
        for (int ch = 0; ch < numChans; ++ch)
            info.buffer->applyGain (ch, info.startSample, info.numSamples, mvol);

        // Metronome click on each beat (accent on beat 1 of the bar)
        if (global->metronomeEnabled.load())
            addClicks (info, pos, rate);

        global->masterPeak.store (measurePeak (info));
    }

    void start()
    {
        if (totalEnd.load() <= 0 && ! isLoopActive()) return;
        const int64_t limit = isLoopActive()
            ? (int64_t) (global->loopEndSec.load() * getRate())
            : totalEnd.load();
        if (limit > 0 && playhead.load() >= limit)
            playhead.store (isLoopActive()
                ? (int64_t) (global->loopStartSec.load() * getRate()) : 0);
        playing.store (true);
    }

    // Loop region (seconds). Toggle creates a whole-timeline region when none exists.
    void toggleLoop()
    {
        if (global == nullptr) return;
        if (! global->loopEnabled.load())
        {
            if (global->loopEndSec.load() <= global->loopStartSec.load())
            {
                global->loopStartSec.store (0.0);
                global->loopEndSec.store (totalEnd.load() / getRate());
            }
            global->loopEnabled.store (true);
        }
        else
        {
            global->loopEnabled.store (false);
        }
    }
    void setLoopRegion (double startSec, double endSec)
    {
        if (global == nullptr) return;
        const double s = juce::jmax (0.0, startSec);
        global->loopStartSec.store (s);
        global->loopEndSec.store (juce::jmax (s, endSec));
    }
    bool isLoopActive() const
    {
        return global != nullptr && global->loopEnabled.load()
               && global->loopEndSec.load() > global->loopStartSec.load();
    }
    void stop() { playing.store (false); }
    bool isPlaying() const { return playing.load(); }
    void seek (double seconds) { playhead.store ((int64_t) (juce::jmax (0.0, seconds) * getRate())); }
    double getPositionSeconds() const { return playhead.load() / getRate(); }
    double getRate() const { return deviceRate.load() > 0.0 ? deviceRate.load() : 44100.0; }

    std::atomic<int64_t> playhead { 0 };
    std::atomic<int64_t> totalEnd { 0 };

private:
    static float measurePeak (const juce::AudioSourceChannelInfo& info)
    {
        float peak = 0.0f;
        for (int ch = 0; ch < info.buffer->getNumChannels(); ++ch)
            for (int n = 0; n < info.numSamples; ++n)
                peak = juce::jmax (peak, std::abs (info.buffer->getSample (ch, info.startSample + n)));
        return peak;
    }

    static float measurePeak (const juce::AudioBuffer<float>& buffer, int numSamples)
    {
        float peak = 0.0f;
        for (int ch = 0; ch < buffer.getNumChannels(); ++ch)
            for (int n = 0; n < numSamples; ++n)
                peak = juce::jmax (peak, std::abs (buffer.getSample (ch, n)));
        return peak;
    }

    void updateEqIfNeeded (Track& track, double rate)
    {
        const float l = track.state.eqLowDb.load();
        const float m = track.state.eqMidDb.load();
        const float h = track.state.eqHighDb.load();
        if (rate == track.lastEqRate && l == track.lastLowDb && m == track.lastMidDb && h == track.lastHighDb) return;
        if (track.lastEqRate < 0.0)
        {
            juce::dsp::ProcessSpec spec { rate, (juce::uint32) lastBlockSize, 2 };
            for (int ch = 0; ch < 2; ++ch)
            {
                track.eqLow[ch].prepare (spec);
                track.eqMid[ch].prepare (spec);
                track.eqHigh[ch].prepare (spec);
            }
        }
        track.lastEqRate = rate; track.lastLowDb = l; track.lastMidDb = m; track.lastHighDb = h;
        for (int ch = 0; ch < 2; ++ch)
        {
            *track.eqLow[ch].coefficients  = *juce::dsp::IIR::Coefficients<float>::makeLowShelf  (rate, 100.0,  0.7071, juce::Decibels::decibelsToGain (l));
            *track.eqMid[ch].coefficients  = *juce::dsp::IIR::Coefficients<float>::makePeakFilter (rate, 700.0,  1.0,    juce::Decibels::decibelsToGain (m));
            *track.eqHigh[ch].coefficients = *juce::dsp::IIR::Coefficients<float>::makeHighShelf (rate, 10000.0, 0.7071, juce::Decibels::decibelsToGain (h));
        }
    }

    // Simple CLA-2A style compressor, per block: Reduction sets the threshold
    // (0..100 -> 0..-40 dB), fixed 4:1 ratio, smoothed gain, Gain is makeup.
    void applyCompressor (Track& track, juce::AudioBuffer<float>& buffer, int numSamples)
    {
        const float reduction = track.state.compReduction.load();
        const float makeupDb = track.state.compGainDb.load();
        const float peak = measurePeak (buffer, numSamples);
        const float thresholdDb = -reduction * 0.4f;
        const float peakDb = 20.0f * std::log10 (peak + 1.0e-9f);
        float targetGain = 1.0f;
        if (peakDb > thresholdDb)
            targetGain = juce::Decibels::decibelsToGain (-(peakDb - thresholdDb) * 0.75f);
        track.compGainSmooth += (targetGain - track.compGainSmooth) * 0.2f;
        const float g = track.compGainSmooth * juce::Decibels::decibelsToGain (makeupDb);
        for (int ch = 0; ch < buffer.getNumChannels(); ++ch)
            buffer.applyGain (ch, 0, numSamples, g);
    }

    void addClicks (const juce::AudioSourceChannelInfo& info, int64_t blockStart, double rate)
    {
        const double bpm = global->tempoBpm.load();
        if (bpm <= 0.0) return;
        const double beatSamples = (60.0 / bpm) * rate;
        if (beatSamples <= 0.0) return;
        const int64_t blockEnd = blockStart + info.numSamples;
        int64_t firstBeat = (int64_t) std::ceil (blockStart / beatSamples) * (int64_t) beatSamples;
        if (firstBeat < blockStart) firstBeat += (int64_t) beatSamples;
        for (int64_t b = firstBeat; b < blockEnd; b += (int64_t) beatSamples)
        {
            const int offset = (int) (b - blockStart);
            const int64_t beatIndex = (int64_t) std::llround (b / beatSamples);
            const bool accent = (beatIndex % 4) == 0;
            const double freq = accent ? 1500.0 : 1000.0;
            const int clickLen = (int) (0.06 * rate);
            for (int s = 0; s < clickLen && offset + s < info.numSamples; ++s)
            {
                const double t = s / rate;
                const float v = (float) (0.5 * std::exp (-t / 0.008)
                                         * std::sin (2.0 * juce::MathConstants<double>::pi * freq * t));
                for (int ch = 0; ch < info.buffer->getNumChannels(); ++ch)
                    info.buffer->addSample (ch, info.startSample + offset + s, v);
            }
        }
    }

    std::atomic<std::shared_ptr<const TrackList>> playerTracks;
    GlobalState* global = nullptr;
    juce::AudioBuffer<float> tempBuffer;
    int lastBlockSize = 512;
    std::atomic<double> deviceRate { 44100.0 };
    std::atomic<bool> playing { false };
};

//==============================================================================
// Horizontal level meter with a decaying peak display.
class LevelMeter : public juce::Component, public juce::Timer
{
public:
    LevelMeter (std::atomic<float>& peakRef) : peak (peakRef) { startTimerHz (30); }

    void timerCallback() override
    {
        displayed = juce::jmax (peak.load(), displayed * 0.90f);
        repaint();
    }
    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff14161a));
        const float level = juce::jlimit (0.0f, 1.0f, displayed);
        const int w = (int) (level * getWidth());
        if (w > 0)
        {
            juce::ColourGradient grad (juce::Colour (0xff2f6fb0), 0.0f, 0.0f,
                                       juce::Colour (0xff8ec8f8), (float) getWidth(), 0.0f, false);
            grad.addColour (0.7, juce::Colour (0xff4a90d9));
            g.setGradientFill (grad);
            g.fillRect (0, 0, w, getHeight());
        }
        g.setColour (juce::Colours::black);
        g.drawRect (getLocalBounds(), 1);
    }

private:
    std::atomic<float>& peak;
    float displayed = 0.0f;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (LevelMeter)
};

//==============================================================================
// Track control strip, Studio One track-header style: name, Mute/Solo,
// volume fader, pan, live level meter, 3-band EQ knobs.
// Compact (150 px tall) so several strips fit stacked in the track list.
// Click the strip to select the track; double-click the name to rename it.
class TrackStripComponent : public juce::Component,
                            public juce::Slider::Listener,
                            public juce::Button::Listener,
                            public juce::Timer
{
public:
    std::function<void()> onSelect;
    std::function<void (const juce::String&)> onRename;

    TrackStripComponent (TrackState& s) : state (s), meter (s.trackPeak)
    {
        nameLabel.setText ("Track 1", juce::dontSendNotification);
        nameLabel.setFont (juce::Font (14.0f, juce::Font::bold));
        nameLabel.setEditable (false, true, false); // double-click to rename
        nameLabel.setColour (juce::Label::textColourId, juce::Colours::white);
        nameLabel.onTextChange = [this] { if (onRename != nullptr) onRename (nameLabel.getText()); };
        addAndMakeVisible (nameLabel);

        muteButton.setButtonText ("M");
        muteButton.setClickingTogglesState (true);
        muteButton.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xff3d7ab8));
        muteButton.addListener (this);
        addAndMakeVisible (muteButton);
        soloButton.setButtonText ("S");
        soloButton.setClickingTogglesState (true);
        soloButton.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xff6fb1f2));
        soloButton.addListener (this);
        addAndMakeVisible (soloButton);

        volLabel.setText ("Volume", juce::dontSendNotification);
        volLabel.setFont (11.0f);
        addAndMakeVisible (volLabel);
        volumeSlider.setSliderStyle (juce::Slider::LinearHorizontal);
        volumeSlider.setRange (0.0, 100.0, 1.0);
        volumeSlider.setValue (100.0, juce::dontSendNotification);
        volumeSlider.setTextBoxStyle (juce::Slider::TextBoxRight, false, 48, 18);
        volumeSlider.setTextValueSuffix ("%");
        volumeSlider.addListener (this);
        addAndMakeVisible (volumeSlider);

        panLabel.setText ("Pan", juce::dontSendNotification);
        panLabel.setFont (11.0f);
        addAndMakeVisible (panLabel);
        panSlider.setSliderStyle (juce::Slider::LinearHorizontal);
        panSlider.setRange (-100.0, 100.0, 1.0);
        panSlider.setValue (0.0, juce::dontSendNotification);
        panSlider.setTextBoxStyle (juce::Slider::TextBoxRight, false, 48, 18);
        panSlider.addListener (this);
        addAndMakeVisible (panSlider);

        meterLabel.setText ("Level", juce::dontSendNotification);
        meterLabel.setFont (11.0f);
        addAndMakeVisible (meterLabel);
        addAndMakeVisible (meter);

        eqLabel.setText ("EQ", juce::dontSendNotification);
        eqLabel.setFont (juce::Font (12.0f, juce::Font::bold));
        addAndMakeVisible (eqLabel);

        setupKnob (lowKnob, lowLabel, "100 Hz");
        setupKnob (midKnob, midLabel, "700 Hz");
        setupKnob (highKnob, highLabel, "10 kHz");

        startTimerHz (10); // keep controls in sync with state changed elsewhere
    }

    void setNameText (const juce::String& n) { nameLabel.setText (n, juce::dontSendNotification); }
    void setSelected (bool v) { selected = v; repaint(); }

    void mouseDown (const juce::MouseEvent&) override
    {
        if (onSelect != nullptr) onSelect();
    }

    void timerCallback() override
    {
        volumeSlider.setValue (state.volume.load() * 100.0, juce::dontSendNotification);
        panSlider.setValue (state.pan.load() * 100.0, juce::dontSendNotification);
        lowKnob.setValue (state.eqLowDb.load(), juce::dontSendNotification);
        midKnob.setValue (state.eqMidDb.load(), juce::dontSendNotification);
        highKnob.setValue (state.eqHighDb.load(), juce::dontSendNotification);
        muteButton.setToggleState (state.muted.load(), juce::dontSendNotification);
        soloButton.setToggleState (state.solo.load(), juce::dontSendNotification);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff363a40));
        g.setColour (selected ? juce::Colour (0xff4a90d9) : juce::Colour (0xff454a51));
        g.drawRect (getLocalBounds(), selected ? 2 : 1);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (4);
        auto nameRow = area.removeFromTop (22);
        soloButton.setBounds (nameRow.removeFromRight (28).reduced (1));
        muteButton.setBounds (nameRow.removeFromRight (28).reduced (1));
        nameLabel.setBounds (nameRow);
        volumeSlider.setBounds (area.removeFromTop (24).reduced (0, 2));
        // EQ sits right next to the volume control, always visible — never hidden.
        auto knobs = area.removeFromTop (58);
        const int kw = knobs.getWidth() / 3;
        auto col1 = knobs.removeFromLeft (kw);
        lowLabel.setBounds (col1.removeFromTop (14));
        lowKnob.setBounds (col1);
        auto col2 = knobs.removeFromLeft (kw);
        midLabel.setBounds (col2.removeFromTop (14));
        midKnob.setBounds (col2);
        auto col3 = knobs;
        highLabel.setBounds (col3.removeFromTop (14));
        highKnob.setBounds (col3);
        panSlider.setBounds (area.removeFromTop (24).reduced (0, 2));
        meter.setBounds (area.removeFromTop (10));
    }

    void sliderValueChanged (juce::Slider* s) override
    {
        if (s == &volumeSlider) state.volume.store ((float) (s->getValue() / 100.0));
        else if (s == &panSlider) state.pan.store ((float) (s->getValue() / 100.0));
        else if (s == &lowKnob) state.eqLowDb.store ((float) s->getValue());
        else if (s == &midKnob) state.eqMidDb.store ((float) s->getValue());
        else if (s == &highKnob) state.eqHighDb.store ((float) s->getValue());
    }

    void buttonClicked (juce::Button* b) override
    {
        if (b == &muteButton) state.muted.store (muteButton.getToggleState());
        else if (b == &soloButton) state.solo.store (soloButton.getToggleState());
    }

private:
    void setupKnob (juce::Slider& knob, juce::Label& label, const juce::String& name)
    {
        label.setText (name, juce::dontSendNotification);
        label.setFont (11.0f);
        label.setJustificationType (juce::Justification::centred);
        addAndMakeVisible (label);
        knob.setSliderStyle (juce::Slider::RotaryVerticalDrag);
        knob.setRange (-12.0, 12.0, 0.1);
        knob.setValue (0.0, juce::dontSendNotification);
        knob.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 52, 14);
        knob.setTextValueSuffix (" dB");
        knob.addListener (this);
        addAndMakeVisible (knob);
    }

    TrackState& state;
    LevelMeter meter;
    bool selected = false;
    juce::Label nameLabel, volLabel, panLabel, meterLabel, eqLabel;
    juce::Label lowLabel, midLabel, highLabel;
    juce::TextButton muteButton, soloButton;
    juce::Slider volumeSlider, panSlider;
    juce::Slider lowKnob, midKnob, highKnob;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (TrackStripComponent)
};

//==============================================================================
class TimelineComponent : public juce::Component,
                          public juce::FileDragAndDropTarget
{
public:
    TimelineComponent (ClipPlayer& p, std::vector<std::shared_ptr<Track>>& t, GlobalState& g)
        : player (p), tracks (t), global (g)
    {
        setWantsKeyboardFocus (true);
    }

    static constexpr int kLoopBarH = 16;
    static constexpr int kRulerH = 34;
    static constexpr int kDefaultLaneH = 150;

    // Per-track lane heights (drag a lane divider to resize).
    void syncLaneHeights() const
    {
        while ((int) laneHeights.size() < (int) tracks.size()) laneHeights.push_back (kDefaultLaneH);
        while ((int) laneHeights.size() > (int) tracks.size()) laneHeights.pop_back();
    }
    int laneHeight (int i) const
    {
        syncLaneHeights();
        if (i < 0 || i >= (int) laneHeights.size()) return kDefaultLaneH;
        return laneHeights[(size_t) i];
    }
    void setLaneHeight (int i, int h)
    {
        syncLaneHeights();
        if (i < 0 || i >= (int) laneHeights.size()) return;
        laneHeights[(size_t) i] = juce::jlimit (60, 400, h);
        updateSize();
        repaint();
    }
    int laneYForTrack (int i) const
    {
        syncLaneHeights();
        int y = kLoopBarH + kRulerH;
        for (int k = 0; k < i && k < (int) laneHeights.size(); ++k) y += laneHeights[(size_t) k];
        return y;
    }
    int trackAtY (int y) const
    {
        if (y < kLoopBarH + kRulerH) return -1;
        syncLaneHeights();
        int acc = kLoopBarH + kRulerH;
        for (int i = 0; i < (int) tracks.size(); ++i)
        {
            const int h = laneHeights[(size_t) i];
            if (y >= acc && y < acc + h) return i;
            acc += h;
        }
        return -1;
    }
    int totalHeight() const
    {
        syncLaneHeights();
        int h = kLoopBarH + kRulerH;
        for (int v : laneHeights) h += v;
        return h;
    }
    void setOnTrackSelect (std::function<void (int)> cb) { onTrackSelect = std::move (cb); }
    void setOnStructureChanged (std::function<void()> cb) { onStructureChanged = std::move (cb); }
    void setOnDeleteTrack (std::function<void()> cb) { onDeleteTrack = std::move (cb); }

    enum class Tool { Select, Razor };
    void setTool (Tool t)
    {
        activeTool = t;
        setMouseCursor (t == Tool::Razor ? juce::MouseCursor::CrosshairCursor
                                        : juce::MouseCursor::NormalCursor);
        repaint();
    }

    // Grid snap: steps are fractions of a bar (1/4, 1/8, 1/16, 1/32).
    void setSnapDivision (int d) { snapDivision = juce::jlimit (4, 32, d); repaint(); }
    double snapStepSeconds() const
    {
        const double beatSec = 60.0 / global.tempoBpm.load();
        return beatSec * 4.0 / (double) snapDivision;
    }
    double snapTime (double t, bool shiftHeld) const
    {
        if (! snapEnabled || shiftHeld) return juce::jmax (0.0, t);
        const double step = snapStepSeconds();
        if (step <= 0.0) return juce::jmax (0.0, t);
        return juce::jmax (0.0, std::round (t / step) * step);
    }

    // Undo / redo: full song snapshots (clips, track list, track settings).
    struct ClipSnap
    {
        int id = 0;
        juce::String name;
        juce::Colour colour { juce::Colours::steelblue };
        double sampleRate = 44100.0;
        int64_t startSample = 0;
        juce::AudioBuffer<float> buffer;
    };
    struct TrackSnap
    {
        juce::String name;
        float volume = 1.0f, pan = 0.0f, eqLow = 0.0f, eqMid = 0.0f, eqHigh = 0.0f;
        float compGain = 0.0f, compReduction = 0.0f;
        bool muted = false, solo = false;
        std::vector<ClipSnap> clips;
    };
    struct SongSnap { std::vector<TrackSnap> tracks; int selectedTrack = -1; };

    SongSnap capture()
    {
        SongSnap s;
        s.selectedTrack = selectedTrack;
        for (auto& t : tracks)
        {
            TrackSnap ts;
            ts.name = t->name;
            ts.volume = t->state.volume.load(); ts.pan = t->state.pan.load();
            ts.eqLow = t->state.eqLowDb.load(); ts.eqMid = t->state.eqMidDb.load();
            ts.eqHigh = t->state.eqHighDb.load(); ts.compGain = t->state.compGainDb.load();
            ts.compReduction = t->state.compReduction.load();
            ts.muted = t->state.muted.load(); ts.solo = t->state.solo.load();
            for (auto& c : *t->loadClips())
            {
                ClipSnap cs;
                cs.id = c->id; cs.name = c->name; cs.colour = c->colour;
                cs.sampleRate = c->sampleRate; cs.startSample = c->startSample.load();
                cs.buffer.makeCopyOf (c->buffer);
                ts.clips.push_back (std::move (cs));
            }
            s.tracks.push_back (std::move (ts));
        }
        return s;
    }
    void restore (const SongSnap& s)
    {
        player.stop();
        tracks.clear();
        for (auto& ts : s.tracks)
        {
            auto t = std::make_shared<Track>();
            t->name = ts.name;
            t->state.volume.store (ts.volume); t->state.pan.store (ts.pan);
            t->state.eqLowDb.store (ts.eqLow); t->state.eqMidDb.store (ts.eqMid);
            t->state.eqHighDb.store (ts.eqHigh); t->state.compGainDb.store (ts.compGain);
            t->state.compReduction.store (ts.compReduction);
            t->state.muted.store (ts.muted); t->state.solo.store (ts.solo);
            Track::ClipList list;
            for (auto& cs : ts.clips)
            {
                auto c = std::make_shared<Clip>();
                c->id = cs.id; c->name = cs.name; c->colour = cs.colour;
                c->sampleRate = cs.sampleRate; c->startSample.store (cs.startSample);
                c->buffer.makeCopyOf (cs.buffer);
                c->buildPeaks();
                list.push_back (std::move (c));
            }
            t->clips.store (std::make_shared<const Track::ClipList> (std::move (list)));
            tracks.push_back (std::move (t));
        }
        player.publishTracks (tracks);
        nextClipId = 1;
        for (auto& t : tracks)
            for (auto& c : *t->loadClips()) nextClipId = juce::jmax (nextClipId, c->id + 1);
        selectedId = -1; selectedIds.clear(); selectedTrack = s.selectedTrack;
        syncLaneHeights();
        updateTotalEnd();
        updateSize();
        if (onStructureChanged != nullptr) onStructureChanged();
        repaint();
    }
    void pushUndo()
    {
        undoStack.push_back (capture());
        if (undoStack.size() > 20) undoStack.erase (undoStack.begin());
        redoStack.clear();
    }
    void beginEdit() { pendingSnap = capture(); pendingActive = true; }
    void commitEdit()
    {
        if (! pendingActive) return;
        pendingActive = false;
        undoStack.push_back (pendingSnap);
        if (undoStack.size() > 20) undoStack.erase (undoStack.begin());
        redoStack.clear();
    }
    void cancelEdit() { pendingActive = false; }
    void undo() { if (undoStack.empty()) return; redoStack.push_back (capture()); SongSnap s = undoStack.back(); undoStack.pop_back(); restore (s); }
    void redo() { if (redoStack.empty()) return; undoStack.push_back (capture()); SongSnap s = redoStack.back(); redoStack.pop_back(); restore (s); }

    // Copy / paste: clipboard holds full clip buffers + their offsets.
    struct ClipboardClip
    {
        juce::String name;
        juce::Colour colour { juce::Colours::steelblue };
        double sampleRate = 44100.0;
        juce::AudioBuffer<float> buffer;
        double offsetSec = 0.0;
    };
    void copySelected()
    {
        clipboard.clear();
        if (selectedIds.empty()) return;
        double firstStart = std::numeric_limits<double>::max();
        for (auto& t : tracks)
        {
            for (auto& c : *t->loadClips())
                if (selectedIds.count (c->id) > 0)
                    firstStart = juce::jmin (firstStart, c->startSample.load() / player.getRate());
        }
        if (firstStart == std::numeric_limits<double>::max()) return;
        for (auto& t : tracks)
        {
            for (auto& c : *t->loadClips())
            {
                if (selectedIds.count (c->id) == 0) continue;
                ClipboardClip cc;
                cc.name = c->name; cc.colour = c->colour; cc.sampleRate = c->sampleRate;
                cc.buffer.makeCopyOf (c->buffer);
                cc.offsetSec = c->startSample.load() / player.getRate() - firstStart;
                clipboard.push_back (std::move (cc));
            }
        }
    }
    void pasteAtPlayhead (bool shiftHeld)
    {
        if (clipboard.empty() || selectedTrack < 0 || selectedTrack >= (int) tracks.size()) return;
        pushUndo();
        const double atSec = snapTime (player.getPositionSeconds(), shiftHeld);
        Track& track = *tracks[(size_t) selectedTrack];
        std::vector<std::shared_ptr<Clip>> fresh;
        for (auto& cc : clipboard)
        {
            auto clip = std::make_shared<Clip>();
            clip->id = nextClipId++;
            clip->name = cc.name; clip->colour = cc.colour; clip->sampleRate = cc.sampleRate;
            clip->buffer.makeCopyOf (cc.buffer);
            clip->buildPeaks();
            clip->startSample.store ((int64_t) ((atSec + cc.offsetSec) * player.getRate()));
            fresh.push_back (std::move (clip));
        }
        track.modifyClips ([&](auto& list) { for (auto& c : fresh) list.push_back (c); });
        updateTotalEnd();
        updateSize();
        repaint();
    }

    void deleteSelectedTrack()
    {
        if (onDeleteTrack != nullptr) onDeleteTrack();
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
        // Bar ruler (4/4 only — no time signature setting): bar numbers + beat ticks.
        const double bpm = global.tempoBpm.load();
        const double beatSec = 60.0 / bpm;
        const double barSec = beatSec * 4.0;
        // Loop bar: its own strip above the ruler (Studio One style).
        const double ls = global.loopStartSec.load();
        const double le = global.loopEndSec.load();
        g.setColour (juce::Colour (0xff2e3237));
        g.fillRect (0, 0, getWidth(), kLoopBarH);
        if (le > ls)
        {
            const int x1 = secondsToX (ls);
            const int x2 = secondsToX (le);
            const bool loopOn = global.loopEnabled.load();
            g.setColour (loopOn ? juce::Colour (0xff4a90d9) : juce::Colour (0xff6e747b));
            g.fillRect (x1, 2, juce::jmax (1, x2 - x1), kLoopBarH - 4);
            juce::Path triL, triR;
            triL.addTriangle ((float) x1 - 5, 2.0f, (float) x1 + 5, 2.0f, (float) x1, 10.0f);
            triR.addTriangle ((float) x2 - 5, 2.0f, (float) x2 + 5, 2.0f, (float) x2, 10.0f);
            g.fillPath (triL);
            g.fillPath (triR);
        }
        // Bar ruler below the loop bar.
        g.setColour (juce::Colour (0xff2a2e33));
        g.fillRect (0, kLoopBarH, getWidth(), kRulerH);
        g.setColour (juce::Colour (0xff454a51));
        g.fillRect (0, kLoopBarH + kRulerH - 1, getWidth(), 1);
        // Studio One style ruler: every beat labeled bar.beat (1, 1.2, 1.3,
        // 1.4, 2, ...). Beat labels hide when zoomed too far out to fit them.
        const bool showBeatLabels = beatSec * pxPerSec >= 26.0;
        g.setColour (juce::Colours::lightgrey);
        g.setFont (11.0f);
        for (int bar = 1; ; ++bar)
        {
            const double s = (bar - 1) * barSec;
            const int x = secondsToX (s);
            if (x > getWidth()) break;
            g.drawLine ((float) x, (float) (kLoopBarH + 12), (float) x, (float) (kLoopBarH + 34), 1.0f);
            g.drawText (juce::String (bar), x + 3, kLoopBarH + 12, 40, 14, juce::Justification::left, false);
            for (int b = 1; b < 4; ++b)
            {
                const int bx = secondsToX (s + b * beatSec);
                if (bx > getWidth()) break;
                g.drawLine ((float) bx, (float) (kLoopBarH + 20), (float) bx, (float) (kLoopBarH + 34), 1.0f);
                if (showBeatLabels)
                    g.drawText (juce::String (bar) + "." + juce::String (b + 1),
                                bx + 3, kLoopBarH + 12, 40, 14, juce::Justification::left, false);
            }
        }
        // One lane per track.
        for (int i = 0; i < (int) tracks.size(); ++i)
        {
            const int laneY = laneYForTrack (i);
            const int lh = laneHeight (i);
            g.setColour (juce::Colour (0xff232629));
            g.fillRect (0, laneY, getWidth(), lh);
            g.setColour (juce::Colour (0xff2e3237));
            g.drawLine (0.0f, (float) laneY, (float) getWidth(), (float) laneY, 1.0f);
            // Loop region highlight in the lane while loop is on.
            if (player.isLoopActive())
            {
                const int x1 = secondsToX (ls);
                const int x2 = secondsToX (le);
                g.setColour (juce::Colour (0x1a7fb3d5));
                g.fillRect (x1, laneY, juce::jmax (0, x2 - x1), lh);
            }
            // Vertical gridlines, Studio One style: bright bar lines, dim beat
            // lines, full lane height. Snap-step lines show when the snap
            // resolution is finer than a beat. Clips draw on top of them.
            for (int bar = 1; ; ++bar)
            {
                const double s = (bar - 1) * barSec;
                const int x = secondsToX (s);
                if (x > getWidth()) break;
                g.setColour (juce::Colour (0xff4a5058));
                g.drawLine ((float) x, (float) laneY, (float) x, (float) (laneY + lh), 1.0f);
                for (int b = 1; b < 4; ++b)
                {
                    const int bx = secondsToX (s + b * beatSec);
                    if (bx > getWidth()) break;
                    g.setColour (juce::Colour (0xff2c3036));
                    g.drawLine ((float) bx, (float) laneY, (float) bx, (float) (laneY + lh), 1.0f);
                }
            }
            const double snapStep = snapStepSeconds();
            if (snapStep > 0.0 && snapStep < beatSec && snapStep * pxPerSec >= 8.0)
            {
                g.setColour (juce::Colour (0xff26292e));
                for (double s = 0.0; ; s += snapStep)
                {
                    const int x = secondsToX (s);
                    if (x > getWidth()) break;
                    g.drawLine ((float) x, (float) laneY, (float) x, (float) (laneY + lh), 1.0f);
                }
            }
            for (auto& c : *tracks[(size_t) i]->loadClips()) drawClip (g, *c, laneY, lh);
        }
        // Gridlines continue through the empty area below the last lane.
        const int lanesBottom = totalHeight();
        if (getHeight() > lanesBottom)
        {
            for (int bar = 1; ; ++bar)
            {
                const double s = (bar - 1) * barSec;
                const int x = secondsToX (s);
                if (x > getWidth()) break;
                g.setColour (juce::Colour (0xff4a5058));
                g.drawLine ((float) x, (float) lanesBottom, (float) x, (float) getHeight(), 1.0f);
                for (int b = 1; b < 4; ++b)
                {
                    const int bx = secondsToX (s + b * beatSec);
                    if (bx > getWidth()) break;
                    g.setColour (juce::Colour (0xff2c3036));
                    g.drawLine ((float) bx, (float) lanesBottom, (float) bx, (float) getHeight(), 1.0f);
                }
            }
        }
        // playhead
        const int px = secondsToX (player.getPositionSeconds());
        g.setColour (juce::Colour (0xff5da9f0));
        g.drawLine ((float) px, 0.0f, (float) px, (float) getHeight(), 2.0f);
        // Marquee selection rectangle.
        if (marqueeActive)
        {
            g.setColour (juce::Colour (0x337fb3d5));
            g.fillRect (marqueeRect);
            g.setColour (juce::Colour (0xff5da9f0));
            g.drawRect (marqueeRect, 1);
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
        if (selectedIds.count (clip.id) > 0)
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

    // Pencil cursor for the loop bar (JUCE has no built-in pencil cursor).
    // Tip at bottom-left, hotspot on the lead point.
    static juce::MouseCursor pencilCursor()
    {
        static juce::MouseCursor cursor = [] {
            juce::Image img (juce::Image::ARGB, 24, 24, true);
            juce::Graphics g (img);
            g.addTransform (juce::AffineTransform::rotation (0.785f, 12.0f, 12.0f));
            g.setColour (juce::Colour (0xff6fb1f2));
            g.fillRect (9.0f, 2.0f, 6.0f, 14.0f);
            g.setColour (juce::Colour (0xffa8d0f5));
            g.fillRect (9.0f, 0.0f, 6.0f, 3.0f);
            g.setColour (juce::Colour (0xffe8c89a));
            juce::Path tip;
            tip.addTriangle (9.0f, 16.0f, 15.0f, 16.0f, 12.0f, 22.0f);
            g.fillPath (tip);
            g.setColour (juce::Colour (0xff3a3f45));
            juce::Path lead;
            lead.addTriangle (11.0f, 19.0f, 13.0f, 19.0f, 12.0f, 22.0f);
            g.fillPath (lead);
            return juce::MouseCursor (img, 5, 19);
        }();
        return cursor;
    }

    void mouseDown (const juce::MouseEvent& e) override
    {
        grabKeyboardFocus();
        if (e.y < kLoopBarH) { loopBarMouseDown (e); return; }
        if (e.y < kLoopBarH + kRulerH) { rulerMouseDown (e); return; }
        const int ti = trackAtY (e.y);
        if (ti >= 0 && onTrackSelect != nullptr) onTrackSelect (ti);
        // Lane divider: drag the bottom edge of a lane to resize its height.
        if (ti >= 0)
        {
            const int laneBottom = laneYForTrack (ti) + laneHeight (ti);
            if (std::abs (e.y - laneBottom) <= 4 && clipAt (e.x, e.y) == nullptr)
            {
                heightDragTrack = ti;
                heightDragStartY = e.y;
                heightDragStartH = laneHeight (ti);
                return;
            }
        }
        if (activeTool == Tool::Razor)
        {
            if (ti >= 0) splitClipAt (ti, xToSeconds (e.x));
            return;
        }
        std::shared_ptr<Clip> hit = clipAt (e.x, e.y);
        if (hit != nullptr)
        {
            const double rate = player.getRate();
            const int cx = secondsToX (hit->startSample.load() / rate);
            const int cw = juce::jmax (2, secondsToX (hit->getLengthSeconds()));
            // Clip edge: drag to trim.
            if (std::abs (e.x - cx) <= 6 || std::abs (e.x - (cx + cw)) <= 6)
            {
                if (selectedIds.count (hit->id) == 0) { selectedIds = { hit->id }; selectedId = hit->id; }
                selectedTrack = ti;
                trimClip = hit;
                trimEdge = (std::abs (e.x - cx) <= 6) ? TrimEdge::left : TrimEdge::right;
                trimStartSample = hit->startSample.load();
                trimClipTotal = hit->buffer.getNumSamples();
                trimming = true;
                beginEdit();
                repaint();
                return;
            }
            // Selection: Ctrl/Cmd toggles one clip, plain click selects one.
            if (e.mods.isCtrlDown() || e.mods.isCommandDown())
            {
                if (selectedIds.count (hit->id) > 0) selectedIds.erase (hit->id);
                else selectedIds.insert (hit->id);
                selectedId = selectedIds.empty() ? -1 : hit->id;
            }
            else if (selectedIds.count (hit->id) == 0)
            {
                selectedIds = { hit->id };
                selectedId = hit->id;
            }
            selectedTrack = ti;
            dragClips.clear();
            for (auto& t : tracks)
            {
                for (auto& c : *t->loadClips())
                    if (selectedIds.count (c->id) > 0)
                        dragClips.push_back ({ c, c->startSample.load() });
            }
            dragStartX = e.x;
            draggingClip = true;
            beginEdit();
        }
        else
        {
            // Empty lane: clear the clip selection, never move the playhead.
            selectedId = -1;
            selectedIds.clear();
            selectedTrack = ti;
            marqueeActive = true;
            marqueeAnchorX = e.x;
            marqueeAnchorY = e.y;
            marqueeRect = juce::Rectangle<int> (e.x, e.y, 0, 0);
        }
        repaint();
    }
    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (loopDrag != LoopDrag::none) { loopBarMouseDrag (e); return; }
        if (rulerPressed) { rulerMouseDrag (e); return; }
        if (heightDragTrack >= 0)
        {
            setLaneHeight (heightDragTrack, heightDragStartH + (e.y - heightDragStartY));
            return;
        }
        if (trimming && trimClip != nullptr)
        {
            const double rate = player.getRate();
            const double t = snapTime (xToSeconds (e.x), e.mods.isShiftDown());
            if (trimEdge == TrimEdge::left)
            {
                const int64_t ns = (int64_t) (t * rate);
                const int64_t ce = trimStartSample + (int64_t) (trimClipTotal * rate / trimClip->sampleRate);
                if (ns > trimStartSample && ns < ce - (int64_t) (0.05 * rate))
                {
                    auto replacement = trimmedClipLeft (*trimClip, ns);
                    if (replacement != nullptr) { replaceClip (selectedTrack, replacement); trimClip = replacement; }
                }
            }
            else
            {
                const int64_t ne = (int64_t) (t * rate);
                const int64_t cs = trimStartSample;
                if (ne > cs + (int64_t) (0.05 * rate))
                {
                    auto replacement = trimmedClipRight (*trimClip, ne);
                    if (replacement != nullptr) { replaceClip (selectedTrack, replacement); trimClip = replacement; }
                }
            }
            updateTotalEnd();
            repaint();
            return;
        }
        if (draggingClip && ! dragClips.empty())
        {
            const double rate = player.getRate();
            const double dxSec = (e.x - dragStartX) / pxPerSec;
            for (auto& [clip, origStart] : dragClips)
            {
                const double ns = snapTime (origStart / rate + dxSec, e.mods.isShiftDown());
                clip->startSample.store ((int64_t) (ns * rate));
            }
            updateTotalEnd();
            repaint();
        }
        else if (marqueeActive)
        {
            marqueeRect = juce::Rectangle<int> (juce::jmin (marqueeAnchorX, e.x), juce::jmin (marqueeAnchorY, e.y),
                                                std::abs (e.x - marqueeAnchorX), std::abs (e.y - marqueeAnchorY));
            repaint();
        }
    }
    void mouseUp (const juce::MouseEvent& e) override
    {
        if (loopDrag != LoopDrag::none)
        {
            loopDrag = LoopDrag::none;
            setMouseCursor (juce::MouseCursor::NormalCursor);
            repaint();
        }
        if (rulerPressed)
        {
            // Plain ruler click (no drag): move the playhead to that spot.
            if (! rulerMoved)
                player.seek (snapTime (rulerClickT, e.mods.isShiftDown()));
            rulerPressed = false;
            repaint();
        }
        if (heightDragTrack >= 0) { heightDragTrack = -1; repaint(); }
        if (trimming || draggingClip) commitEdit();
        trimming = false;
        trimClip = nullptr;
        trimEdge = TrimEdge::none;
        draggingClip = false;
        dragClips.clear();
        if (marqueeActive)
        {
            marqueeActive = false;
            selectClipsInRect (marqueeRect);
            marqueeRect = juce::Rectangle<int>();
            repaint();
        }
    }

    void mouseMove (const juce::MouseEvent& e) override
    {
        // Over the loop bar the cursor is a pencil: that strip edits loop points.
        if (e.y < kLoopBarH || loopDrag != LoopDrag::none) { setMouseCursor (pencilCursor()); return; }
        if (e.y < kLoopBarH + kRulerH || activeTool != Tool::Select) { setMouseCursor (juce::MouseCursor::NormalCursor); return; }
        std::shared_ptr<Clip> hit = clipAt (e.x, e.y);
        if (hit == nullptr) { setMouseCursor (juce::MouseCursor::NormalCursor); return; }
        const double rate = player.getRate();
        const int cx = secondsToX (hit->startSample.load() / rate);
        const int cw = juce::jmax (2, secondsToX (hit->getLengthSeconds()));
        if (std::abs (e.x - cx) <= 6 || std::abs (e.x - (cx + cw)) <= 6)
            setMouseCursor (juce::MouseCursor::LeftRightResizeCursor);
        else
            setMouseCursor (juce::MouseCursor::NormalCursor);
    }

    void mouseDoubleClick (const juce::MouseEvent& e) override
    {
        // Double-click the loop bar region toggles loop on and off.
        if (e.y < kLoopBarH)
        {
            const double ls = global.loopStartSec.load();
            const double le = global.loopEndSec.load();
            if (le > ls && e.x >= secondsToX (ls) && e.x <= secondsToX (le))
            {
                player.toggleLoop();
                repaint();
            }
        }
    }

    // Loop bar interactions: drag draws a loop region, drag a locator to
    // resize, drag inside the region to move the range. Cursor is a pencil
    // while editing loop points.
    void loopBarMouseDown (const juce::MouseEvent& e)
    {
        const double t = juce::jmax (0.0, xToSeconds (e.x));
        const double ls = global.loopStartSec.load();
        const double le = global.loopEndSec.load();
        const bool hasRegion = le > ls;
        const int x1 = secondsToX (ls);
        const int x2 = secondsToX (le);
        rulerClickX = e.x;
        rulerClickT = t;
        rulerMoved = false;
        if (hasRegion && std::abs (e.x - x1) <= 6)
        {
            loopDrag = LoopDrag::dragLeft;
        }
        else if (hasRegion && std::abs (e.x - x2) <= 6)
        {
            loopDrag = LoopDrag::dragRight;
        }
        else if (hasRegion && e.x > x1 && e.x < x2)
        {
            loopDrag = LoopDrag::moveBrace;
            braceDragOffsetSec = t - ls;
        }
        else
        {
            loopDrag = LoopDrag::draw;
            drawAnchorSec = snapTime (t, e.mods.isShiftDown());
        }
        setMouseCursor (pencilCursor());
        repaint();
    }

    void loopBarMouseDrag (const juce::MouseEvent& e)
    {
        if (std::abs (e.x - rulerClickX) > 3) rulerMoved = true;
        const double t = snapTime (juce::jmax (0.0, xToSeconds (e.x)), e.mods.isShiftDown());
        const double ls = global.loopStartSec.load();
        const double le = global.loopEndSec.load();
        if (loopDrag == LoopDrag::dragLeft)
        {
            player.setLoopRegion (juce::jmin (t, le - 0.05), le);
        }
        else if (loopDrag == LoopDrag::dragRight)
        {
            player.setLoopRegion (ls, juce::jmax (t, ls + 0.05));
        }
        else if (loopDrag == LoopDrag::moveBrace)
        {
            const double len = le - ls;
            const double ns = juce::jmax (0.0, t - braceDragOffsetSec);
            player.setLoopRegion (ns, ns + len);
        }
        else if (loopDrag == LoopDrag::draw)
        {
            const double a = juce::jmin (drawAnchorSec, t);
            const double b = juce::jmax (drawAnchorSec, t);
            player.setLoopRegion (a, b);
            if (b - a > 0.05) global.loopEnabled.store (true);
        }
        repaint();
    }

    // Ruler: click moves the playhead, drag scrubs it.
    void rulerMouseDown (const juce::MouseEvent& e)
    {
        rulerClickX = e.x;
        rulerClickT = juce::jmax (0.0, xToSeconds (e.x));
        rulerMoved = false;
        rulerPressed = true;
        repaint();
    }

    void rulerMouseDrag (const juce::MouseEvent& e)
    {
        if (std::abs (e.x - rulerClickX) > 3) rulerMoved = true;
        player.seek (snapTime (juce::jmax (0.0, xToSeconds (e.x)), e.mods.isShiftDown()));
        repaint();
    }

    // Trim a clip: returns a NEW clip with the trimmed audio (copy-on-write).
    // The old clip stays untouched, so the audio thread can keep playing it
    // from its snapshot while the UI swaps in the replacement.
    std::shared_ptr<Clip> trimmedClipLeft (const Clip& clip, int64_t newStartSample)
    {
        const double rate = player.getRate();
        const int64_t cs = clip.startSample.load();
        if (newStartSample <= cs) return nullptr;
        const int dropClip = (int) ((newStartSample - cs) * clip.sampleRate / rate);
        const int total = clip.buffer.getNumSamples();
        if (dropClip <= 0 || dropClip >= total) return nullptr;
        const int kept = total - dropClip;
        auto out = std::make_shared<Clip>();
        out->id = clip.id; out->name = clip.name; out->colour = clip.colour;
        out->sampleRate = clip.sampleRate;
        out->buffer.setSize (clip.buffer.getNumChannels(), kept);
        for (int ch = 0; ch < out->buffer.getNumChannels(); ++ch)
            out->buffer.copyFrom (ch, 0, clip.buffer, ch, dropClip, kept);
        out->startSample.store (newStartSample);
        out->buildPeaks();
        return out;
    }
    std::shared_ptr<Clip> trimmedClipRight (const Clip& clip, int64_t newEndSample)
    {
        const double rate = player.getRate();
        const int64_t cs = clip.startSample.load();
        const int newLenClip = (int) ((newEndSample - cs) * clip.sampleRate / rate);
        const int total = clip.buffer.getNumSamples();
        if (newLenClip <= 0 || newLenClip >= total) return nullptr;
        auto out = std::make_shared<Clip>();
        out->id = clip.id; out->name = clip.name; out->colour = clip.colour;
        out->sampleRate = clip.sampleRate;
        out->buffer.setSize (clip.buffer.getNumChannels(), newLenClip);
        for (int ch = 0; ch < out->buffer.getNumChannels(); ++ch)
            out->buffer.copyFrom (ch, 0, clip.buffer, ch, 0, newLenClip);
        out->startSample.store (cs);
        out->peaks = clip.peaks;
        out->truncatePeaks (newLenClip, total);
        return out;
    }
    // Swap a clip for its replacement in its track's list (matched by id).
    void replaceClip (int trackIndex, std::shared_ptr<Clip> replacement)
    {
        if (replacement == nullptr || trackIndex < 0 || trackIndex >= (int) tracks.size()) return;
        tracks[(size_t) trackIndex]->modifyClips ([&](auto& list)
        {
            for (auto& c : list)
                if (c->id == replacement->id) { c = replacement; break; }
        });
    }

    // Marquee: select every clip that overlaps the dragged rectangle.
    void selectClipsInRect (const juce::Rectangle<int>& r)
    {
        if (r.isEmpty()) return;
        const double t0 = xToSeconds (r.getX());
        const double t1 = xToSeconds (r.getRight());
        const int track0 = trackAtY (r.getY());
        const int track1 = trackAtY (r.getBottom() - 1);
        const double rate = player.getRate();
        selectedIds.clear();
        for (int ti = 0; ti < (int) tracks.size(); ++ti)
        {
            if (track0 >= 0 && ti < track0) continue;
            if (track1 >= 0 && ti > track1) continue;
            for (auto& c : *tracks[(size_t) ti]->loadClips())
            {
                const double cs = c->startSample.load() / rate;
                const double ce = c->getEndSample (rate) / rate;
                if (ce > t0 && cs < t1)
                {
                    selectedIds.insert (c->id);
                    selectedId = c->id;
                    selectedTrack = ti;
                }
            }
        }
    }

    void setLoopAroundSelected()
    {
        if (selectedId < 0) return;
        const double rate = player.getRate();
        std::shared_ptr<Clip> clip = findClip (selectedId);
        if (clip == nullptr) return;
        const double s = clip->startSample.load() / rate;
        const double e = clip->getEndSample (rate) / rate;
        player.setLoopRegion (s, e);
        global.loopEnabled.store (true);
        repaint();
    }

    // Find a clip by id across all tracks. The shared_ptr keeps it alive
    // after return, so the caller can use it safely.
    std::shared_ptr<Clip> findClip (int id)
    {
        for (auto& t : tracks)
        {
            for (auto& c : *t->loadClips())
                if (c->id == id) return c;
        }
        return nullptr;
    }

    // Mouse wheel scrolls the timeline horizontally.
    void mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel) override
    {
        if (auto* vp = findParentComponentOfClass<juce::Viewport>())
        {
            const int dx = (int) (-(wheel.deltaY + wheel.deltaX) * 80.0f);
            const int maxX = juce::jmax (0, getWidth() - vp->getViewWidth());
            vp->setViewPosition (juce::jlimit (0, maxX, vp->getViewPositionX() + dx), 0);
        }
    }

    bool keyPressed (const juce::KeyPress& key) override
    {
        const auto mods = key.getModifiers();
        const bool ctrl = mods.isCtrlDown() || mods.isCommandDown();
        const int kc = key.getKeyCode();
        const juce::juce_wchar tc = key.getTextCharacter();
        if (ctrl && (kc == 'z' || kc == 'Z'))
        {
            if (mods.isShiftDown()) redo(); else undo();
            return true;
        }
        if (ctrl && (kc == 'y' || kc == 'Y')) { redo(); return true; }
        if (ctrl && (kc == 'c' || kc == 'C')) { copySelected(); return true; }
        if (ctrl && (kc == 'v' || kc == 'V')) { pasteAtPlayhead (mods.isShiftDown()); return true; }
        if (mods.isShiftDown() && (kc == 't' || kc == 'T')) { deleteSelectedTrack(); return true; }
        if (key.isKeyCode (juce::KeyPress::spaceKey))
        {
            if (player.isPlaying()) player.stop(); else player.start();
            return true;
        }
        // '.' and '>' (Shift+.) return the playhead to time zero.
        // Delete / Backspace still delete the selected clip — never re-bound.
        if (kc == '.' || kc == '>' || tc == '.' || tc == '>')
        {
            player.seek (0.0);
            repaint();
            return true;
        }
        if (kc == '/' || tc == '/')
        {
            player.toggleLoop();
            repaint();
            return true;
        }
        if (kc == 'p' || kc == 'P')
        {
            setLoopAroundSelected();
            return true;
        }
        if (kc == 's' || kc == 'S')
        {
            splitSelectedAtPlayhead();
            return true;
        }
        if (kc == 'c' || kc == 'C')
        {
            global.metronomeEnabled.store (! global.metronomeEnabled.load());
            repaint();
            return true;
        }
        if (key.isKeyCode (juce::KeyPress::deleteKey) || key.isKeyCode (juce::KeyPress::backspaceKey))
        {
            deleteSelected();
            return true;
        }
        return false;
    }

    bool isInterestedInFileDrag (const juce::StringArray&) override { return true; }
    void filesDropped (const juce::StringArray& files, int x, int y) override
    {
        int ti = trackAtY (y);
        if (ti < 0) ti = (selectedTrack >= 0) ? selectedTrack : 0;
        loadFiles (files, xToSeconds (x), ti);
    }

    void loadFiles (const juce::StringArray& files, double atSeconds, int trackIndex)
    {
        if (trackIndex < 0 || trackIndex >= (int) tracks.size()) return;
        pushUndo();
        Track& track = *tracks[(size_t) trackIndex];
        juce::AudioFormatManager fm;
        fm.registerBasicFormats();
        double placeAt = atSeconds;
        int firstClipId = -1;
        double firstStartSec = 0.0;
        for (const auto& f : files)
        {
            juce::File file (f);
            if (! file.existsAsFile()) continue;
            std::unique_ptr<juce::AudioFormatReader> reader (fm.createReaderFor (file));
            if (reader == nullptr) continue;
            auto clip = std::make_shared<Clip>();
            clip->id = nextClipId++;
            clip->name = file.getFileNameWithoutExtension();
            clip->sampleRate = reader->sampleRate;
            clip->buffer.setSize ((int) reader->numChannels, (int) reader->lengthInSamples);
            reader->read (&clip->buffer, 0, (int) reader->lengthInSamples, 0, true, true);
            clip->colour = kPalette[(size_t) (clip->id % 8)];
            clip->buildPeaks();
            const double lenSec = clip->getLengthSeconds();
            clip->startSample.store ((int64_t) (placeAt * player.getRate()));
            if (firstClipId < 0) { firstClipId = clip->id; firstStartSec = placeAt; }
            placeAt += lenSec + 0.1;
            track.modifyClips ([&](auto& list) { list.push_back (std::move (clip)); });
            updateTotalEnd();
        }
        updateSize();
        // Select the dropped clip and scroll it into view, so a drop always
        // shows a visible result.
        if (firstClipId >= 0)
        {
            selectedId = firstClipId;
            selectedIds = { firstClipId };
            selectedTrack = trackIndex;
            if (onTrackSelect != nullptr) onTrackSelect (trackIndex);
            if (auto* vp = findParentComponentOfClass<juce::Viewport>())
            {
                const int x = secondsToX (firstStartSec);
                const int viewX = vp->getViewPositionX();
                const int viewW = vp->getViewWidth();
                if (x < viewX || x > viewX + viewW - 100)
                    vp->setViewPosition (juce::jmax (0, x - 40), vp->getViewPositionY());
            }
        }
        repaint();
    }

    void splitSelectedAtPlayhead()
    {
        if (selectedIds.empty()) return;
        pushUndo();
        const double rate = player.getRate();
        const int64_t ph = player.playhead.load();
        std::vector<int> ids (selectedIds.begin(), selectedIds.end());
        for (int id : ids)
        {
            Track* owner = nullptr;
            std::shared_ptr<Clip> clip;
            for (auto& t : tracks)
            {
                for (auto& c : *t->loadClips())
                    if (c->id == id) { owner = t.get(); clip = c; }
            }
            if (clip == nullptr || owner == nullptr) continue;
            const int64_t cs = clip->startSample.load();
            const int64_t ce = clip->getEndSample (rate);
            if (ph <= cs || ph >= ce) continue;
            const int64_t cutClipSamples = (int64_t) ((ph - cs) * clip->sampleRate / rate);
            const int total = clip->buffer.getNumSamples();
            if (cutClipSamples <= 0 || cutClipSamples >= total) continue;
            splitClip (*owner, *clip, cutClipSamples, ph);
        }
    }

    // Razor tool: split the clip under the click on the given track, at the
    // click point (snapped to the grid), not the playhead.
    void splitClipAt (int trackIndex, double seconds)
    {
        if (trackIndex < 0 || trackIndex >= (int) tracks.size()) return;
        const double rate = player.getRate();
        const double snapped = snapTime (seconds, juce::ModifierKeys::getCurrentModifiers().isShiftDown());
        const int64_t cutPos = (int64_t) (snapped * rate);
        Track* owner = nullptr;
        std::shared_ptr<Clip> clip;
        {
            Track& track = *tracks[(size_t) trackIndex];
            for (auto& c : *track.loadClips())
            {
                const int64_t cs = c->startSample.load();
                const int64_t ce = c->getEndSample (rate);
                if (cutPos > cs && cutPos < ce) { owner = &track; clip = c; break; }
            }
        }
        if (clip == nullptr || owner == nullptr) return;
        const int64_t cs = clip->startSample.load();
        const int64_t cutClipSamples = (int64_t) ((cutPos - cs) * clip->sampleRate / rate);
        const int total = clip->buffer.getNumSamples();
        if (cutClipSamples <= 0 || cutClipSamples >= total) return;
        pushUndo();
        splitClip (*owner, *clip, cutClipSamples, cutPos);
    }

    // Cut a clip into two at cutClipSamples (samples into the clip's buffer).
    // The right half starts at newStartSample (player sample rate).
    // Cut a clip into two at cutClipSamples (samples into the clip's buffer).
    // The right half starts at newStartSample (player sample rate).
    // Copy-on-write: the left half is a NEW clip too, so the audio thread
    // can keep playing the original from its snapshot.
    void splitClip (Track& owner, Clip& clip, int64_t cutClipSamples, int64_t newStartSample)
    {
        const int total = clip.buffer.getNumSamples();
        auto left = std::make_shared<Clip>();
        left->id = clip.id; left->name = clip.name;
        left->sampleRate = clip.sampleRate;
        left->colour = clip.colour;
        left->buffer.setSize (clip.buffer.getNumChannels(), (int) cutClipSamples);
        for (int ch = 0; ch < clip.buffer.getNumChannels(); ++ch)
            left->buffer.copyFrom (ch, 0, clip.buffer, ch, 0, (int) cutClipSamples);
        left->startSample.store (clip.startSample.load());
        left->peaks = clip.peaks;
        left->truncatePeaks ((int) cutClipSamples, total);
        auto right = std::make_shared<Clip>();
        right->id = nextClipId++;
        right->name = clip.name;
        right->sampleRate = clip.sampleRate;
        right->colour = clip.colour;
        const int rightLen = total - (int) cutClipSamples;
        right->buffer.setSize (clip.buffer.getNumChannels(), rightLen);
        for (int ch = 0; ch < clip.buffer.getNumChannels(); ++ch)
            right->buffer.copyFrom (ch, 0, clip.buffer, ch, (int) cutClipSamples, rightLen);
        right->startSample.store (newStartSample);
        right->buildPeaks();
        owner.modifyClips ([&](auto& list)
        {
            for (auto& c : list)
                if (c->id == clip.id) { c = left; break; }
            list.push_back (std::move (right));
        });
        updateTotalEnd();
        repaint();
    }

    void deleteSelected()
    {
        if (selectedIds.empty()) return;
        pushUndo();
        for (auto& t : tracks)
        {
            t->modifyClips ([&](auto& list)
            {
                list.erase (std::remove_if (list.begin(), list.end(),
                                            [&](const std::shared_ptr<Clip>& c) { return selectedIds.count (c->id) > 0; }),
                            list.end());
            });
        }
        selectedId = -1;
        selectedIds.clear();
        updateTotalEnd();
        updateSize();
        repaint();
    }

    void updateTotalEnd()
    {
        const double rate = player.getRate();
        int64_t end = 0;
        for (auto& t : tracks)
        {
            for (auto& c : *t->loadClips()) end = juce::jmax (end, c->getEndSample (rate));
        }
        player.totalEnd.store (end);
    }

private:
    std::shared_ptr<Clip> clipAt (int x, int y)
    {
        const int ti = trackAtY (y);
        if (ti < 0) return nullptr;
        const double rate = player.getRate();
        Track& track = *tracks[(size_t) ti];
        auto list = track.loadClips();
        for (auto it = list->rbegin(); it != list->rend(); ++it)
        {
            std::shared_ptr<Clip> c = *it;
            const int cx = secondsToX (c->startSample.load() / rate);
            const int cw = juce::jmax (2, secondsToX (c->getLengthSeconds()));
            if (x >= cx && x < cx + cw) return c;
        }
        return nullptr;
    }

    ClipPlayer& player;
    std::vector<std::shared_ptr<Track>>& tracks;
    GlobalState& global;
    std::function<void (int)> onTrackSelect;
    std::function<void()> onStructureChanged;
    std::function<void()> onDeleteTrack;
    double pxPerSec = 100.0;
    int selectedId = -1;
    int selectedTrack = -1;
    std::set<int> selectedIds;
    Tool activeTool = Tool::Select;
    std::vector<std::pair<std::shared_ptr<Clip>, int64_t>> dragClips;
    int dragStartX = 0;
    bool draggingClip = false;
    enum class TrimEdge { none, left, right };
    TrimEdge trimEdge = TrimEdge::none;
    std::shared_ptr<Clip> trimClip;
    int64_t trimStartSample = 0;
    int trimClipTotal = 0;
    bool trimming = false;
    juce::Rectangle<int> marqueeRect;
    bool marqueeActive = false;
    int marqueeAnchorX = 0, marqueeAnchorY = 0;
    int heightDragTrack = -1;
    int heightDragStartY = 0;
    int heightDragStartH = 0;
    int nextClipId = 1;
    int snapDivision = 16;
    bool snapEnabled = true;
    mutable std::vector<int> laneHeights;
    std::vector<SongSnap> undoStack, redoStack;
    SongSnap pendingSnap;
    bool pendingActive = false;
    std::vector<ClipboardClip> clipboard;
    enum class LoopDrag { none, draw, moveBrace, dragLeft, dragRight };
    LoopDrag loopDrag = LoopDrag::none;
    bool rulerPressed = false;
    double drawAnchorSec = 0.0;
    double braceDragOffsetSec = 0.0;
    int rulerClickX = 0;
    double rulerClickT = 0.0;
    bool rulerMoved = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (TimelineComponent)
};

//==============================================================================
// Tempo label: double-click to type a BPM, mouse wheel to nudge it.
class TempoLabel : public juce::Label
{
public:
    GlobalState* state = nullptr;

    void refreshText()
    {
        if (state == nullptr) return;
        setText (juce::String (state->tempoBpm.load(), 1) + " BPM", juce::dontSendNotification);
    }
    void mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel) override
    {
        if (state == nullptr) return;
        state->tempoBpm.store (juce::jlimit (20.0, 300.0, state->tempoBpm.load() + wheel.deltaY * 2.0));
        refreshText();
    }

protected:
    void textWasEdited() override
    {
        if (state == nullptr) return;
        state->tempoBpm.store (juce::jlimit (20.0, 300.0, getText().getDoubleValue()));
        refreshText();
    }
};

//==============================================================================
// Icon button: draws its icon as vector shapes, never as font glyphs.
// (Font glyphs for transport symbols render as boxes on some Windows PCs.)
class IconButton : public juce::Button
{
public:
    enum class Icon { Return, Rewind, Stop, Play, FastForward, Loop, Pointer, Razor };

    IconButton (Icon k) : juce::Button (""), icon (k) {}

    void setPlaying (bool p) { playing = p; repaint(); }

    void paintButton (juce::Graphics& g, bool highlighted, bool down) override
    {
        auto bounds = getLocalBounds().toFloat();
        juce::Colour bg;
        if (getToggleState()) bg = juce::Colour (0xff4a90d9);
        else if (down) bg = juce::Colour (0xff3a3f45);
        else if (highlighted) bg = juce::Colour (0xff2f3338);
        else bg = juce::Colour (0xff232629);
        g.setColour (bg);
        g.fillRoundedRectangle (bounds, 4.0f);
        g.setColour (juce::Colour (0xff454a51));
        g.drawRoundedRectangle (bounds.reduced (0.5f), 4.0f, 1.0f);
        auto box = bounds.reduced (6.0f).withSizeKeepingCentre (16.0f, 16.0f);
        g.setColour (juce::Colours::white);
        drawIcon (g, box);
    }

private:
    void drawIcon (juce::Graphics& g, juce::Rectangle<float> b)
    {
        const float cx = b.getCentreX();
        const float cy = b.getCentreY();
        juce::Path p;
        switch (icon)
        {
            case Icon::Return:
                g.fillRect (juce::Rectangle<float> (b.getX() + 1.0f, cy - 6.0f, 2.0f, 12.0f));
                p.addTriangle (cx + 7.0f, cy - 6.0f, cx + 7.0f, cy + 6.0f, cx - 4.0f, cy);
                break;
            case Icon::Rewind:
                p.addTriangle (cx - 1.0f, cy - 6.0f, cx - 1.0f, cy + 6.0f, cx - 8.0f, cy);
                p.addTriangle (cx + 7.0f, cy - 6.0f, cx + 7.0f, cy + 6.0f, cx, cy);
                break;
            case Icon::Stop:
                g.fillRect (b.reduced (4.0f));
                return;
            case Icon::Play:
                if (playing)
                {
                    g.fillRect (juce::Rectangle<float> (cx - 5.0f, cy - 6.0f, 3.5f, 12.0f));
                    g.fillRect (juce::Rectangle<float> (cx + 1.5f, cy - 6.0f, 3.5f, 12.0f));
                    return;
                }
                p.addTriangle (cx - 5.0f, cy - 6.5f, cx - 5.0f, cy + 6.5f, cx + 7.0f, cy);
                break;
            case Icon::FastForward:
                p.addTriangle (cx - 7.0f, cy - 6.0f, cx - 7.0f, cy + 6.0f, cx, cy);
                p.addTriangle (cx + 1.0f, cy - 6.0f, cx + 1.0f, cy + 6.0f, cx + 8.0f, cy);
                break;
            case Icon::Loop:
            {
                juce::Path arc;
                arc.addArc (b.getX() + 2.0f, b.getY() + 2.0f, 12.0f, 12.0f, -0.6f, 4.4f);
                g.strokePath (arc, juce::PathStrokeType (2.0f));
                p.addTriangle (cx + 6.0f, cy - 7.0f, cx + 1.0f, cy - 6.0f, cx + 5.0f, cy - 1.0f);
                break;
            }
            case Icon::Pointer:
                p.startNewSubPath (b.getX() + 2.0f, b.getY() + 1.0f);
                p.lineTo (b.getX() + 2.0f, b.getY() + 13.0f);
                p.lineTo (b.getX() + 5.5f, b.getY() + 9.5f);
                p.lineTo (b.getX() + 7.5f, b.getY() + 14.0f);
                p.lineTo (b.getX() + 9.5f, b.getY() + 13.0f);
                p.lineTo (b.getX() + 7.5f, b.getY() + 8.5f);
                p.lineTo (b.getX() + 12.0f, b.getY() + 8.5f);
                p.closeSubPath();
                break;
            case Icon::Razor:
                p.addQuadrilateral (cx + 1.0f, b.getY() + 2.0f, cx + 7.0f, b.getY() + 5.0f,
                                    cx - 2.0f, b.getY() + 14.0f, cx - 7.0f, b.getY() + 11.0f);
                break;
        }
        g.fillPath (p);
    }

    Icon icon;
    bool playing = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (IconButton)
};

//==============================================================================
// Bottom transport bar, Studio One style.
class TransportBarComponent : public juce::Component,
                              public juce::Button::Listener,
                              public juce::Slider::Listener,
                              public juce::Timer
{
public:
    std::function<void()> onBrowserToggle;
    std::function<void()> onMixerToggle;

    TransportBarComponent (ClipPlayer& p, GlobalState& g, std::function<void()> onBrowser, std::function<void()> onMixer)
        : player (p), state (g), onBrowserToggle (std::move (onBrowser)), onMixerToggle (std::move (onMixer))
    {
        addIconButton (returnButton);
        addIconButton (rewindButton);
        addIconButton (stopButton);
        addIconButton (playButton);
        addIconButton (fastForwardButton);
        loopButton.setClickingTogglesState (true);
        addIconButton (loopButton);
        addTransportButton (metronomeButton, "Click", true);

        // Hold to scrub: one bar per repeat while held.
        rewindButton.setRepeatSpeed (120, 350, 120);
        fastForwardButton.setRepeatSpeed (120, 350, 120);

        metronomeButton.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xff4a90d9));

        timeDisplay.setFont (juce::Font (20.0f, juce::Font::bold));
        timeDisplay.setJustificationType (juce::Justification::centred);
        timeDisplay.setColour (juce::Label::backgroundColourId, juce::Colour (0xff14161a));
        timeDisplay.setColour (juce::Label::textColourId, juce::Colours::white);
        addAndMakeVisible (timeDisplay);

        tempoCaption.setText ("Tempo", juce::dontSendNotification);
        tempoCaption.setFont (10.0f);
        tempoCaption.setJustificationType (juce::Justification::centred);
        addAndMakeVisible (tempoCaption);
        tempoLabel.state = &state;
        tempoLabel.setFont (juce::Font (14.0f, juce::Font::bold));
        tempoLabel.setJustificationType (juce::Justification::centred);
        tempoLabel.setEditable (false, true, false); // double-click to type
        tempoLabel.refreshText();
        addAndMakeVisible (tempoLabel);

        // Master fader — the same master volume as the mixer Main channel.
        masterCaption.setText ("Master", juce::dontSendNotification);
        masterCaption.setFont (10.0f);
        masterCaption.setJustificationType (juce::Justification::centred);
        addAndMakeVisible (masterCaption);
        masterSlider.setSliderStyle (juce::Slider::LinearHorizontal);
        masterSlider.setRange (0.0, 100.0, 1.0);
        masterSlider.setValue (100.0, juce::dontSendNotification);
        masterSlider.setTextBoxStyle (juce::Slider::TextBoxRight, false, 44, 18);
        masterSlider.setTextValueSuffix ("%");
        masterSlider.addListener (this);
        addAndMakeVisible (masterSlider);

        browserButton.setButtonText ("Browser");
        browserButton.setClickingTogglesState (true);
        browserButton.addListener (this);
        addAndMakeVisible (browserButton);

        mixerButton.setButtonText ("Mixer");
        mixerButton.setClickingTogglesState (true);
        mixerButton.setToggleState (true, juce::dontSendNotification);
        mixerButton.addListener (this);
        addAndMakeVisible (mixerButton);

        startTimerHz (30);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff22252a));
        g.setColour (juce::Colour (0xff454a51));
        g.drawLine (0.0f, 0.0f, (float) getWidth(), 0.0f, 1.0f);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (4);
        browserButton.setBounds (area.removeFromRight (84).reduced (2));
        mixerButton.setBounds (area.removeFromRight (84).reduced (2));
        // Centre the transport group; the Browser button stays at the right.
        const int groupW = 44 + 44 + 44 + 48 + 44 + 48 + 56 + 180 + 84 + 140;
        auto group = area.withWidth (juce::jmin (groupW, area.getWidth()));
        group.setX (area.getX() + (area.getWidth() - group.getWidth()) / 2);
        auto btn = [&] (juce::Button& b, int w) { b.setBounds (group.removeFromLeft (w).reduced (2)); };
        btn (returnButton, 44);
        btn (rewindButton, 44);
        btn (stopButton, 44);
        btn (playButton, 48);
        btn (fastForwardButton, 44);
        btn (loopButton, 48);
        btn (metronomeButton, 56);
        timeDisplay.setBounds (group.removeFromLeft (180).reduced (2));
        auto tempoCol = group.removeFromLeft (84);
        tempoCaption.setBounds (tempoCol.removeFromTop (14));
        tempoLabel.setBounds (tempoCol);
        auto masterCol = group.removeFromLeft (140);
        masterCaption.setBounds (masterCol.removeFromTop (14));
        masterSlider.setBounds (masterCol);
    }

    void buttonClicked (juce::Button* b) override
    {
        const double barSec = 240.0 / state.tempoBpm.load(); // 4 beats at the current tempo
        if (b == &returnButton) player.seek (0.0);
        else if (b == &rewindButton)
            player.seek (juce::jmax (0.0, player.getPositionSeconds() - barSec));
        else if (b == &fastForwardButton)
            player.seek (juce::jmin (player.totalEnd.load() / player.getRate(),
                                     player.getPositionSeconds() + barSec));
        else if (b == &stopButton) player.stop();
        else if (b == &playButton)
        {
            if (player.isPlaying()) player.stop(); else player.start();
        }
        else if (b == &loopButton) player.toggleLoop();
        else if (b == &metronomeButton) state.metronomeEnabled.store (metronomeButton.getToggleState());
        else if (b == &browserButton && onBrowserToggle != nullptr) onBrowserToggle();
        else if (b == &mixerButton && onMixerToggle != nullptr) onMixerToggle();
    }

    void sliderValueChanged (juce::Slider* s) override
    {
        if (s == &masterSlider) state.masterVolume.store ((float) (s->getValue() / 100.0));
    }

    void setBrowserOpen (bool open) { browserButton.setToggleState (open, juce::dontSendNotification); }
    void setMixerOpen (bool open) { mixerButton.setToggleState (open, juce::dontSendNotification); }

    void timerCallback() override
    {
        // Keep the toggle buttons in sync with state changed elsewhere
        // ('/' key, double-click on the loop bar).
        loopButton.setToggleState (state.loopEnabled.load(), juce::dontSendNotification);
        metronomeButton.setToggleState (state.metronomeEnabled.load(), juce::dontSendNotification);
        masterSlider.setValue (state.masterVolume.load() * 100.0, juce::dontSendNotification);
        playButton.setPlaying (player.isPlaying());
        const double pos = player.getPositionSeconds();
        const double bpm = state.tempoBpm.load();
        const double beatSec = 60.0 / bpm;
        const double barSec = beatSec * 4.0;
        const int bar = (int) (pos / barSec) + 1;
        const double inBar = pos - (bar - 1) * barSec;
        const int beat = (int) (inBar / beatSec) + 1;
        const double inBeat = inBar - (beat - 1) * beatSec;
        const int ticks = (int) (inBeat / beatSec * 480.0);
        timeDisplay.setText (juce::String (bar) + "." + juce::String (beat) + "."
                             + juce::String (ticks).paddedLeft ('0', 3), juce::dontSendNotification);
    }

private:
    void addTransportButton (juce::TextButton& b, const juce::String& text, bool toggle = false)
    {
        b.setButtonText (text);
        if (toggle) b.setClickingTogglesState (true);
        b.addListener (this);
        addAndMakeVisible (b);
    }

    void addIconButton (IconButton& b)
    {
        b.addListener (this);
        addAndMakeVisible (b);
    }

    ClipPlayer& player;
    GlobalState& state;
    IconButton returnButton { IconButton::Icon::Return };
    IconButton rewindButton { IconButton::Icon::Rewind };
    IconButton stopButton { IconButton::Icon::Stop };
    IconButton playButton { IconButton::Icon::Play };
    IconButton fastForwardButton { IconButton::Icon::FastForward };
    IconButton loopButton { IconButton::Icon::Loop };
    juce::TextButton metronomeButton, browserButton, mixerButton;
    juce::Label timeDisplay;
    juce::Label tempoCaption, masterCaption;
    TempoLabel tempoLabel;
    juce::Slider masterSlider;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (TransportBarComponent)
};

//==============================================================================
// Channel editor (X key): free-floating window for the selected track.
// Top: channel strip in two bordered sections — 3-band EQ, then a CLA-2A style
// compressor (Gain + Reduction). Below: a blank drop area for a plugin later
// (drop target only; the plugin browser comes later).
class ChannelEditorComponent : public juce::Component,
                               public juce::Slider::Listener,
                               public juce::Timer,
                               public juce::FileDragAndDropTarget
{
public:
    ChannelEditorComponent (TrackState& s) : state (&s)
    {
        setupKnob (lowKnob, lowLabel, "100 Hz");
        setupKnob (midKnob, midLabel, "700 Hz");
        setupKnob (highKnob, highLabel, "10 kHz");
        setupKnob (gainKnob, gainLabel, "Gain");
        setupKnob (reductionKnob, reductionLabel, "Reduction");
        reductionKnob.setRange (0.0, 100.0, 1.0);
        reductionKnob.setTextValueSuffix ("");
        eqTitle.setText ("EQ", juce::dontSendNotification);
        eqTitle.setFont (juce::Font (13.0f, juce::Font::bold));
        addAndMakeVisible (eqTitle);
        compTitle.setText ("Compressor", juce::dontSendNotification);
        compTitle.setFont (juce::Font (13.0f, juce::Font::bold));
        addAndMakeVisible (compTitle);
        dropLabel.setText ("Drop a plugin here", juce::dontSendNotification);
        dropLabel.setJustificationType (juce::Justification::centred);
        dropLabel.setColour (juce::Label::textColourId, juce::Colours::grey);
        addAndMakeVisible (dropLabel);
        refreshFromState();
        startTimerHz (10);
    }

    void setTrack (TrackState& s)
    {
        state = &s;
        refreshFromState();
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff232629));
        // Border between the EQ and compressor sections.
        g.setColour (juce::Colour (0xff454a51));
        g.drawRect (eqBounds, 1);
        g.drawRect (compBounds, 1);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (8);
        auto strip = area.removeFromTop (150);
        eqBounds = strip.removeFromLeft (strip.getWidth() / 2 - 4);
        strip.removeFromLeft (8);
        compBounds = strip;
        auto eqArea = eqBounds.reduced (6);
        eqTitle.setBounds (eqArea.removeFromTop (18));
        const int kw = eqArea.getWidth() / 3;
        placeKnob (eqArea.removeFromLeft (kw), lowLabel, lowKnob);
        placeKnob (eqArea.removeFromLeft (kw), midLabel, midKnob);
        placeKnob (eqArea, highLabel, highKnob);
        auto compArea = compBounds.reduced (6);
        compTitle.setBounds (compArea.removeFromTop (18));
        const int ckw = compArea.getWidth() / 2;
        placeKnob (compArea.removeFromLeft (ckw), gainLabel, gainKnob);
        placeKnob (compArea, reductionLabel, reductionKnob);
        dropLabel.setBounds (area.reduced (4));
        repaint();
    }

    void sliderValueChanged (juce::Slider* s) override
    {
        if (state == nullptr) return;
        if (s == &lowKnob) state->eqLowDb.store ((float) s->getValue());
        else if (s == &midKnob) state->eqMidDb.store ((float) s->getValue());
        else if (s == &highKnob) state->eqHighDb.store ((float) s->getValue());
        else if (s == &gainKnob) state->compGainDb.store ((float) s->getValue());
        else if (s == &reductionKnob) state->compReduction.store ((float) s->getValue());
    }

    void timerCallback() override { refreshFromState(); }

    bool isInterestedInFileDrag (const juce::StringArray&) override { return true; }
    void filesDropped (const juce::StringArray& files, int, int) override
    {
        if (! files.isEmpty())
            dropLabel.setText ("Plugin drop: " + files[0], juce::dontSendNotification);
    }

private:
    void placeKnob (juce::Rectangle<int> area, juce::Label& label, juce::Slider& knob)
    {
        label.setBounds (area.removeFromTop (14));
        knob.setBounds (area);
    }
    void setupKnob (juce::Slider& knob, juce::Label& label, const juce::String& name)
    {
        label.setText (name, juce::dontSendNotification);
        label.setFont (11.0f);
        label.setJustificationType (juce::Justification::centred);
        addAndMakeVisible (label);
        knob.setSliderStyle (juce::Slider::RotaryVerticalDrag);
        knob.setRange (-12.0, 12.0, 0.1);
        knob.setValue (0.0, juce::dontSendNotification);
        knob.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 52, 14);
        knob.setTextValueSuffix (" dB");
        knob.addListener (this);
        addAndMakeVisible (knob);
    }
    void refreshFromState()
    {
        if (state == nullptr) return;
        lowKnob.setValue (state->eqLowDb.load(), juce::dontSendNotification);
        midKnob.setValue (state->eqMidDb.load(), juce::dontSendNotification);
        highKnob.setValue (state->eqHighDb.load(), juce::dontSendNotification);
        gainKnob.setValue (state->compGainDb.load(), juce::dontSendNotification);
        reductionKnob.setValue (state->compReduction.load(), juce::dontSendNotification);
    }

    TrackState* state = nullptr;
    juce::Label eqTitle, compTitle, dropLabel;
    juce::Label lowLabel, midLabel, highLabel, gainLabel, reductionLabel;
    juce::Slider lowKnob, midKnob, highKnob, gainKnob, reductionKnob;
    juce::Rectangle<int> eqBounds, compBounds;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ChannelEditorComponent)
};

class ChannelEditorWindow : public juce::DocumentWindow
{
public:
    ChannelEditorWindow (TrackState& s, const juce::String& trackName)
        : DocumentWindow (trackName + " - Channel Editor", juce::Colour (0xff232629), DocumentWindow::allButtons)
    {
        setContentOwned (new ChannelEditorComponent (s), true);
        setResizable (true, true);
        centreWithSize (520, 340);
        setVisible (true);
    }
    void setTrack (TrackState& s, const juce::String& trackName)
    {
        setName (trackName + " - Channel Editor");
        if (auto* c = dynamic_cast<ChannelEditorComponent*> (getContentComponent()))
            c->setTrack (s);
    }
    void closeButtonPressed() override { setVisible (false); }

private:
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ChannelEditorWindow)
};

// Audio device settings: output device, sample rate, buffer size.
class AudioSettingsWindow : public juce::DocumentWindow
{
public:
    AudioSettingsWindow (juce::AudioDeviceManager& dm)
        : DocumentWindow ("Audio Settings", juce::Colour (0xff232629), DocumentWindow::allButtons)
    {
        setContentOwned (new juce::AudioDeviceSelectorComponent (dm, 0, 2, 0, 2, false, false, true, false), true);
        setResizable (true, true);
        centreWithSize (520, 520);
        setVisible (true);
    }
    void closeButtonPressed() override { setVisible (false); }

private:
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (AudioSettingsWindow)
};

// Searchable plugin window (opened by a mixer's Inserts + button).
// The plugin list is the same as the FX browser tab: blank for now.
class PluginSearchComponent : public juce::Component
{
public:
    PluginSearchComponent()
    {
        searchBox.setTextToShowWhenEmpty ("Search plugins...", juce::Colours::grey);
        addAndMakeVisible (searchBox);
        emptyLabel.setText ("No plugins yet - the FX browser is empty.", juce::dontSendNotification);
        emptyLabel.setJustificationType (juce::Justification::centred);
        emptyLabel.setColour (juce::Label::textColourId, juce::Colours::grey);
        addAndMakeVisible (emptyLabel);
    }
    void resized() override
    {
        auto area = getLocalBounds().reduced (8);
        searchBox.setBounds (area.removeFromTop (28));
        emptyLabel.setBounds (area);
    }
private:
    juce::TextEditor searchBox;
    juce::Label emptyLabel;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (PluginSearchComponent)
};

class PluginSearchWindow : public juce::DocumentWindow
{
public:
    PluginSearchWindow()
        : DocumentWindow ("Add Plugin", juce::Colour (0xff232629), DocumentWindow::allButtons)
    {
        setContentOwned (new PluginSearchComponent(), true);
        setResizable (true, true);
        centreWithSize (360, 240);
        setVisible (true);
    }
    void closeButtonPressed() override { setVisible (false); }
private:
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (PluginSearchWindow)
};

//==============================================================================
// One mixer channel strip. One-to-one with a track (or the Main master channel).
class MixerStripComponent : public juce::Component,
                            public juce::Button::Listener,
                            public juce::Slider::Listener,
                            public juce::Timer
{
public:
    std::function<void()> onAddPlugin;

    MixerStripComponent (TrackState& s, GlobalState& g, bool isMain)
        : state (&s), global (&g), main (isMain),
          meter (isMain ? g.masterPeak : s.trackPeak)
    {
        insertsLabel.setText ("Inserts", juce::dontSendNotification);
        insertsLabel.setFont (10.0f);
        addAndMakeVisible (insertsLabel);
        addButton.setButtonText ("+");
        addButton.addListener (this);
        addAndMakeVisible (addButton);
        muteButton.setButtonText ("M");
        muteButton.setClickingTogglesState (true);
        muteButton.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xff3d7ab8));
        muteButton.addListener (this);
        soloButton.setButtonText ("S");
        soloButton.setClickingTogglesState (true);
        soloButton.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xff6fb1f2));
        soloButton.addListener (this);
        if (! main) { addAndMakeVisible (muteButton); addAndMakeVisible (soloButton); }
        fader.setSliderStyle (juce::Slider::LinearVertical);
        fader.setRange (0.0, 100.0, 1.0);
        fader.setValue (100.0, juce::dontSendNotification);
        fader.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 44, 14);
        fader.setTextValueSuffix ("%");
        fader.addListener (this);
        addAndMakeVisible (fader);
        addAndMakeVisible (meter);
        nameLabel.setJustificationType (juce::Justification::centred);
        nameLabel.setFont (11.0f);
        addAndMakeVisible (nameLabel);
        startTimerHz (10);
    }

    void setNameText (const juce::String& n) { nameLabel.setText (n, juce::dontSendNotification); }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff2b2e33));
        g.setColour (juce::Colour (0xff454a51));
        g.drawRect (getLocalBounds(), 1);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (4);
        auto insRow = area.removeFromTop (20);
        insertsLabel.setBounds (insRow.removeFromLeft (52));
        addButton.setBounds (insRow.removeFromLeft (24).reduced (1));
        auto msRow = area.removeFromTop (22);
        if (! main)
        {
            muteButton.setBounds (msRow.removeFromLeft (30).reduced (1));
            soloButton.setBounds (msRow.removeFromLeft (30).reduced (1));
        }
        auto faderRow = area.removeFromTop (76);
        fader.setBounds (faderRow.removeFromLeft (48));
        meter.setBounds (faderRow.removeFromLeft (10));
        nameLabel.setBounds (area.removeFromTop (16));
    }

    void buttonClicked (juce::Button* b) override
    {
        if (b == &addButton && onAddPlugin != nullptr) onAddPlugin();
        else if (b == &muteButton && state != nullptr) state->muted.store (muteButton.getToggleState());
        else if (b == &soloButton && state != nullptr) state->solo.store (soloButton.getToggleState());
    }

    void sliderValueChanged (juce::Slider* s) override
    {
        if (s != &fader) return;
        const float v = (float) (s->getValue() / 100.0);
        if (main) global->masterVolume.store (v);
        else if (state != nullptr) state->volume.store (v);
    }

    void timerCallback() override
    {
        const float v = main ? global->masterVolume.load()
                             : (state != nullptr ? state->volume.load() : 1.0f);
        fader.setValue (v * 100.0, juce::dontSendNotification);
        if (! main && state != nullptr)
        {
            muteButton.setToggleState (state->muted.load(), juce::dontSendNotification);
            soloButton.setToggleState (state->solo.load(), juce::dontSendNotification);
        }
    }

private:
    TrackState* state = nullptr;
    GlobalState* global = nullptr;
    bool main = false;
    LevelMeter meter;
    juce::Label insertsLabel, nameLabel;
    juce::TextButton addButton, muteButton, soloButton;
    juce::Slider fader;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MixerStripComponent)
};

//==============================================================================
// Mixer: one channel strip per track, in track order, plus the separated Main.
class MixerComponent : public juce::Component
{
public:
    MixerComponent (std::vector<std::shared_ptr<Track>>& t, GlobalState& g)
        : tracks (t), global (g)
    {
    }

    void rebuild()
    {
        strips.clear();
        for (auto& t : tracks)
        {
            auto strip = std::make_unique<MixerStripComponent> (t->state, global, false);
            strip->setNameText (t->name);
            strip->onAddPlugin = [this] { openPluginSearch(); };
            addAndMakeVisible (strip.get());
            strips.push_back (std::move (strip));
        }
        TrackState& mainState = tracks.empty() ? dummyState : tracks[0]->state;
        mainStrip = std::make_unique<MixerStripComponent> (mainState, global, true);
        mainStrip->setNameText ("Main");
        mainStrip->onAddPlugin = [this] { openPluginSearch(); };
        addAndMakeVisible (mainStrip.get());
        resized();
        repaint();
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff1e2124));
        g.setColour (juce::Colour (0xff454a51));
        g.drawLine (0.0f, 0.0f, (float) getWidth(), 0.0f, 1.0f);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (4);
        for (auto& s : strips)
            s->setBounds (area.removeFromLeft (96).reduced (2));
        area.removeFromLeft (14); // gap before Main
        if (mainStrip != nullptr)
            mainStrip->setBounds (area.removeFromLeft (96).reduced (2));
    }

    void openPluginSearch()
    {
        if (pluginWindow == nullptr)
            pluginWindow = std::make_unique<PluginSearchWindow>();
        pluginWindow->setVisible (true);
        pluginWindow->toFront (true);
    }

private:
    std::vector<std::shared_ptr<Track>>& tracks;
    GlobalState& global;
    std::vector<std::unique_ptr<MixerStripComponent>> strips;
    std::unique_ptr<MixerStripComponent> mainStrip;
    std::unique_ptr<PluginSearchWindow> pluginWindow;
    TrackState dummyState;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MixerComponent)
};

//==============================================================================
// Browser panel (right side): FX / piano / folder tabs. No Home tab.
// FX = imported plugins later, piano = VST instruments later,
// folder = drum kits and imported samples later. All pages blank for now.
class BrowserComponent : public juce::Component, public juce::Button::Listener
{
public:
    BrowserComponent()
    {
        addTab (fxButton, "FX");
        addTab (pianoButton, "Piano");
        addTab (folderButton, "Folder");
        fxButton.setToggleState (true, juce::dontSendNotification);
        pageLabel.setJustificationType (juce::Justification::centred);
        pageLabel.setColour (juce::Label::textColourId, juce::Colours::grey);
        addAndMakeVisible (pageLabel);
        updatePage();
    }
    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff25282d));
        g.setColour (juce::Colour (0xff454a51));
        g.drawLine (0.0f, 0.0f, 0.0f, (float) getHeight(), 1.0f);
    }
    void resized() override
    {
        auto area = getLocalBounds();
        auto tabs = area.removeFromTop (32);
        const int tw = tabs.getWidth() / 3;
        fxButton.setBounds (tabs.removeFromLeft (tw).reduced (2));
        pianoButton.setBounds (tabs.removeFromLeft (tw).reduced (2));
        folderButton.setBounds (tabs.reduced (2));
        pageLabel.setBounds (area);
    }
    void buttonClicked (juce::Button* b) override
    {
        if (b == &fxButton) currentTab = 0;
        else if (b == &pianoButton) currentTab = 1;
        else if (b == &folderButton) currentTab = 2;
        fxButton.setToggleState (currentTab == 0, juce::dontSendNotification);
        pianoButton.setToggleState (currentTab == 1, juce::dontSendNotification);
        folderButton.setToggleState (currentTab == 2, juce::dontSendNotification);
        updatePage();
    }
private:
    void addTab (juce::TextButton& b, const juce::String& text)
    {
        b.setButtonText (text);
        b.setClickingTogglesState (true);
        b.addListener (this);
        addAndMakeVisible (b);
    }
    void updatePage()
    {
        static const char* pages[] = {
            "FX - imported plugins will appear here.",
            "Piano - VST instruments will appear here.",
            "Folder - drum kits and imported samples will appear here."
        };
        pageLabel.setText (pages[currentTab], juce::dontSendNotification);
    }
    int currentTab = 0;
    juce::TextButton fxButton, pianoButton, folderButton;
    juce::Label pageLabel;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (BrowserComponent)
};

//==============================================================================
// Track list area: add-track '+' button on top of the strip column, one
// TrackStrip per track, and the timeline viewport on the right.
// Lives inside a vertical viewport in MainComponent.
class TracksAreaComponent : public juce::Component,
                            public juce::Button::Listener,
                            public juce::FileDragAndDropTarget
{
public:
    std::function<void()> onAddTrack;
    std::function<void (int)> onSelectTrack;
    std::function<void()> onTrackRenamed;

    TracksAreaComponent (TimelineComponent& tl, std::vector<std::shared_ptr<Track>>& t)
        : timeline (tl), tracks (t)
    {
        addButton.setButtonText ("+");
        addButton.addListener (this);
        addAndMakeVisible (addButton);
        timelineViewport.setViewedComponent (&timeline, false);
        timelineViewport.setScrollBarsShown (false, true); // horizontal timeline scrolling
        addAndMakeVisible (timelineViewport);
    }

    void rebuildStrips()
    {
        strips.clear();
        for (int i = 0; i < (int) tracks.size(); ++i)
        {
            auto strip = std::make_unique<TrackStripComponent> (tracks[(size_t) i]->state);
            strip->setNameText (tracks[(size_t) i]->name);
            strip->onSelect = [this, i] { if (onSelectTrack != nullptr) onSelectTrack (i); };
            strip->onRename = [this, i] (const juce::String& n)
            {
                tracks[(size_t) i]->name = n;
                if (onTrackRenamed != nullptr) onTrackRenamed();
            };
            addAndMakeVisible (strip.get());
            strips.push_back (std::move (strip));
        }
        resized();
        repaint();
    }

    void setSelectedTrack (int index)
    {
        for (int i = 0; i < (int) strips.size(); ++i)
            strips[(size_t) i]->setSelected (i == index);
    }

    void scrollTimelineTo (int x)
    {
        const int viewX = timelineViewport.getViewPositionX();
        const int viewW = timelineViewport.getViewWidth();
        if (x > viewX + viewW - 40 || x < viewX)
            timelineViewport.setViewPosition (juce::jmax (0, x - 40), 0);
    }

    void paint (juce::Graphics& g) override { g.fillAll (juce::Colour (0xff1a1d21)); }

    void resized() override
    {
        auto area = getLocalBounds();
        auto left = area.removeFromLeft (190);
        addButton.setBounds (left.removeFromTop (TimelineComponent::kLoopBarH + TimelineComponent::kRulerH).reduced (2));
        for (int i = 0; i < (int) strips.size(); ++i)
            strips[(size_t) i]->setBounds (left.removeFromTop (timeline.laneHeight (i)));
        timelineViewport.setBounds (area);
        timeline.setSize (juce::jmax (timelineViewport.getWidth(), timeline.getWidth()),
                          getHeight());
        timeline.updateSize();
    }

    int totalHeight() const
    {
        return timeline.totalHeight();
    }


    // Drops on the track headers (or the empty area below the lanes) go to
    // the timeline too. The timeline alone only covers the lanes.
    bool isInterestedInFileDrag (const juce::StringArray&) override { return true; }
    void filesDropped (const juce::StringArray& files, int x, int y) override
    {
        if (x < timelineViewport.getX())
        {
            // Over a track header strip: load onto that strip's track, at 0.
            const int ti = juce::jlimit (0, juce::jmax (0, (int) tracks.size() - 1),
                                         timeline.trackAtY (y));
            timeline.loadFiles (files, 0.0, ti);
            return;
        }
        const int tx = x - timelineViewport.getX() + timelineViewport.getViewPositionX();
        const int ty = y - timelineViewport.getY() + timelineViewport.getViewPositionY();
        timeline.filesDropped (files, tx, ty);
    }

private:
    void buttonClicked (juce::Button* b) override
    {
        if (b == &addButton && onAddTrack != nullptr) onAddTrack();
    }

    TimelineComponent& timeline;
    std::vector<std::shared_ptr<Track>>& tracks;
    juce::TextButton addButton;
    juce::Viewport timelineViewport;
    std::vector<std::unique_ptr<TrackStripComponent>> strips;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (TracksAreaComponent)
};

//==============================================================================
class MainComponent : public juce::Component,
                      public juce::Button::Listener,
                      public juce::Slider::Listener,
                      public juce::ComboBox::Listener,
                      public juce::MenuBarModel,
                      public juce::Timer
{
public:
    MainComponent() : timeline (clipPlayer, tracks, globalState),
                      tracksArea (timeline, tracks),
                      transport (clipPlayer, globalState, [this] { toggleBrowser(); }, [this] { toggleMixer(); }),
                      mixer (tracks, globalState)
    {
        clipPlayer.publishTracks (tracks);
        clipPlayer.setGlobalState (&globalState);
        selectButton.setClickingTogglesState (true);
        razorButton.setClickingTogglesState (true);
        selectButton.setToggleState (true, juce::dontSendNotification);
        selectButton.addListener (this);
        razorButton.addListener (this);
        addAndMakeVisible (selectButton);
        addAndMakeVisible (razorButton);
        deleteButton.setButtonText ("Delete");
        deleteButton.addListener (this);
        addAndMakeVisible (deleteButton);
        addTrackButton.setButtonText ("+");
        addTrackButton.addListener (this);
        addAndMakeVisible (addTrackButton);
        zoomLabel.setText ("Zoom", juce::dontSendNotification);
        addAndMakeVisible (zoomLabel);
        zoomSlider.setSliderStyle (juce::Slider::LinearHorizontal);
        zoomSlider.setRange (20.0, 400.0, 1.0);
        zoomSlider.setValue (100.0, juce::dontSendNotification);
        zoomSlider.setTextBoxStyle (juce::Slider::NoTextBox, false, 0, 0);
        zoomSlider.addListener (this);
        addAndMakeVisible (zoomSlider);
        snapLabel.setText ("Snap", juce::dontSendNotification);
        addAndMakeVisible (snapLabel);
        snapBox.addItem ("1/4", 1);
        snapBox.addItem ("1/8", 2);
        snapBox.addItem ("1/16", 3);
        snapBox.addItem ("1/32", 4);
        snapBox.setSelectedId (3, juce::dontSendNotification);
        snapBox.addListener (this);
        addAndMakeVisible (snapBox);
        audioButton.setButtonText ("Audio");
        audioButton.addListener (this);
        addAndMakeVisible (audioButton);
        menuBar.setModel (this);
        addAndMakeVisible (menuBar);
        timeline.setOnStructureChanged ([this] { tracksArea.rebuildStrips(); mixer.rebuild(); resized(); });
        timeline.setOnDeleteTrack ([this] { deleteSelectedTrack(); });
        timeline.setOnTrackSelect ([this] (int i) { selectTrack (i); });
        tracksArea.onAddTrack = [this] { addTrack(); };
        tracksArea.onSelectTrack = [this] (int i) { selectTrack (i); };
        tracksArea.onTrackRenamed = [this] { mixer.rebuild(); };
        tracksViewport.setViewedComponent (&tracksArea, false);
        tracksViewport.setScrollBarsShown (true, false); // vertical scrolling
        addAndMakeVisible (tracksViewport);
        addAndMakeVisible (mixer);
        addAndMakeVisible (transport);
        addAndMakeVisible (browser);
        browser.setVisible (false);
        addTrack(); // Track 1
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

    void addTrack()
    {
        auto track = std::make_shared<Track>();
        track->name = nextTrackName();
        tracks.push_back (std::move (track));
        clipPlayer.publishTracks (tracks);
        tracksArea.rebuildStrips();
        mixer.rebuild();
        selectTrack ((int) tracks.size() - 1);
        resized();
        // Scroll the new lane into view so the track you just added is visible.
        const int laneTop = timeline.laneYForTrack ((int) tracks.size() - 1);
        if (laneTop >= 0)
            tracksViewport.setViewPosition (tracksViewport.getViewPositionX(),
                                            juce::jmax (0, laneTop - TimelineComponent::kLoopBarH - TimelineComponent::kRulerH));
    }

    juce::String nextTrackName()
    {
        for (int n = 1; ; ++n)
        {
            const juce::String name = "Track " + juce::String (n);
            bool taken = false;
            for (auto& t : tracks)
                if (t->name == name) { taken = true; break; }
            if (! taken) return name;
        }
    }

    void selectTrack (int index)
    {
        if (index < 0 || index >= (int) tracks.size()) return;
        selectedTrack = index;
        tracksArea.setSelectedTrack (index);
        if (channelEditor != nullptr)
            channelEditor->setTrack (tracks[(size_t) index]->state, tracks[(size_t) index]->name);
    }

    void toggleBrowser()
    {
        browserOpen = ! browserOpen;
        browser.setVisible (browserOpen);
        transport.setBrowserOpen (browserOpen);
        resized();
    }

    void toggleMixer()
    {
        mixerOpen = ! mixerOpen;
        mixer.setVisible (mixerOpen);
        transport.setMixerOpen (mixerOpen);
        resized();
    }

    void deleteSelectedTrack()
    {
        if (selectedTrack < 0 || selectedTrack >= (int) tracks.size()) return;
        timeline.pushUndo();
        tracks.erase (tracks.begin() + selectedTrack);
        clipPlayer.publishTracks (tracks);
        if (tracks.empty())
        {
            addTrack();
            return;
        }
        if (selectedTrack >= (int) tracks.size()) selectedTrack = (int) tracks.size() - 1;
        tracksArea.rebuildStrips();
        mixer.rebuild();
        selectTrack (selectedTrack);
        resized();
        repaint();
    }

    void openAudioSettings()
    {
        if (audioWindow == nullptr)
            audioWindow = std::make_unique<AudioSettingsWindow> (deviceManager);
        audioWindow->setVisible (true);
        audioWindow->toFront (true);
    }

    // File menu.
    juce::StringArray getMenuBarNames() override { return { "File" }; }
    juce::PopupMenu getMenuForIndex (int topLevelMenuIndex, const juce::String&) override
    {
        juce::PopupMenu menu;
        if (topLevelMenuIndex == 0)
            menu.addItem (1, "Export Mixdown...");
        return menu;
    }
    void menuItemSelected (int menuItemID, int topLevelMenuIndex) override
    {
        if (topLevelMenuIndex == 0 && menuItemID == 1) exportMixdown();
    }

    void exportMixdown()
    {
        // Exports render only the range between the loop points. No loop
        // points set: tell the user to set them first.
        const double ls = globalState.loopStartSec.load();
        const double le = globalState.loopEndSec.load();
        if (le <= ls)
        {
            juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::WarningIcon, "Export",
                                                    "Set loop points first. Drag across the loop bar above the ruler to mark the range you want to export.");
            return;
        }
        auto chooser = std::make_shared<juce::FileChooser> ("Export mixdown",
            juce::File::getSpecialLocation (juce::File::userDocumentsDirectory).getChildFile ("SimpleDAW mix.wav"), "*.wav");
        chooser->launchAsync (juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles,
            [this, chooser] (const juce::FileChooser& fc)
            {
                juce::File file = fc.getResult();
                if (file == juce::File()) return;
                if (file.getFileExtension().isEmpty()) file = file.withFileExtension ("wav");
                if (renderMixdownToFile (file))
                    juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::InfoIcon, "Export",
                                                            "Mixdown exported to:\n" + file.getFullPathName());
                else
                    juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::WarningIcon, "Export",
                                                            "The export failed. Try a different folder.");
            });
    }

    // Offline mixdown: renders only the range between the loop points
    // (every track: clips + EQ + compressor + pan + volume) into a stereo
    // WAV, with the master volume. No loop, no metronome.
    bool renderMixdownToFile (const juce::File& file)
    {
        const double rate = clipPlayer.getRate();
        const double ls = globalState.loopStartSec.load();
        const double le = globalState.loopEndSec.load();
        if (le <= ls || tracks.empty()) return false;
        const int64_t startSample = (int64_t) (ls * rate);
        const int64_t totalSamples = (int64_t) ((le - ls) * rate);
        if (totalSamples <= 0) return false;
        const int blockSize = 1024;
        juce::AudioBuffer<float> mix;
        mix.setSize (2, (int) totalSamples);
        mix.clear();
        struct RenderTrack
        {
            juce::dsp::IIR::Filter<float> eqLow[2], eqMid[2], eqHigh[2];
            float compGainSmooth = 1.0f;
            bool prepared = false;
        };
        std::vector<RenderTrack> renderTracks (tracks.size());
        juce::AudioBuffer<float> temp (2, blockSize);
        for (int64_t blockStart = 0; blockStart < totalSamples; blockStart += blockSize)
        {
            const int numSamples = (int) juce::jmin<int64_t> (blockSize, totalSamples - blockStart);
            bool anySolo = false;
            for (auto& t : tracks) if (t->state.solo.load()) { anySolo = true; break; }
            for (size_t ti = 0; ti < tracks.size(); ++ti)
            {
                Track& track = *tracks[ti];
                TrackState& s = track.state;
                if (s.muted.load() || (anySolo && ! s.solo.load())) continue;
                temp.clear();
                {
                    auto clipList = track.loadClips();
                    for (int n = 0; n < numSamples; ++n)
                    {
                        const int64_t tt = startSample + blockStart + n;
                        for (auto& c : *clipList)
                        {
                            const int64_t cs = c->startSample.load();
                            const int64_t ce = c->getEndSample (rate);
                            if (tt < cs || tt >= ce) continue;
                            const double srcPos = (double) (tt - cs) * c->sampleRate / rate;
                            const int i0 = (int) srcPos;
                            const int total = c->buffer.getNumSamples();
                            if (i0 < 0 || i0 >= total) continue;
                            const double frac = srcPos - i0;
                            const int i1 = juce::jmin (i0 + 1, total - 1);
                            for (int ch = 0; ch < 2; ++ch)
                            {
                                const int srcCh = juce::jmin (ch, c->buffer.getNumChannels() - 1);
                                const float* d = c->buffer.getReadPointer (srcCh);
                                temp.addSample (ch, n, d[i0] + (float) (frac * (d[i1] - d[i0])));
                            }
                        }
                    }
                }
                RenderTrack& rt = renderTracks[ti];
                if (! rt.prepared)
                {
                    juce::dsp::ProcessSpec spec { rate, (juce::uint32) blockSize, 2 };
                    for (int ch = 0; ch < 2; ++ch)
                    {
                        rt.eqLow[ch].prepare (spec);
                        rt.eqMid[ch].prepare (spec);
                        rt.eqHigh[ch].prepare (spec);
                    }
                    rt.prepared = true;
                }
                const float l = s.eqLowDb.load(), m = s.eqMidDb.load(), h = s.eqHighDb.load();
                for (int ch = 0; ch < 2; ++ch)
                {
                    *rt.eqLow[ch].coefficients  = *juce::dsp::IIR::Coefficients<float>::makeLowShelf  (rate, 100.0,  0.7071, juce::Decibels::decibelsToGain (l));
                    *rt.eqMid[ch].coefficients  = *juce::dsp::IIR::Coefficients<float>::makePeakFilter (rate, 700.0,  1.0,    juce::Decibels::decibelsToGain (m));
                    *rt.eqHigh[ch].coefficients = *juce::dsp::IIR::Coefficients<float>::makeHighShelf (rate, 10000.0, 0.7071, juce::Decibels::decibelsToGain (h));
                }
                juce::dsp::AudioBlock<float> block (temp);
                auto region = block.getSubBlock (0, (size_t) numSamples);
                for (int ch = 0; ch < 2; ++ch)
                {
                    auto chBlock = region.getSingleChannelBlock ((size_t) ch);
                    juce::dsp::ProcessContextReplacing<float> ctx (chBlock);
                    rt.eqLow[ch].process (ctx);
                    rt.eqMid[ch].process (ctx);
                    rt.eqHigh[ch].process (ctx);
                }
                const float reduction = s.compReduction.load();
                const float makeupDb = s.compGainDb.load();
                float peak = 0.0f;
                for (int ch = 0; ch < temp.getNumChannels(); ++ch)
                    for (int n = 0; n < numSamples; ++n)
                        peak = juce::jmax (peak, std::abs (temp.getSample (ch, n)));
                const float thresholdDb = -reduction * 0.4f;
                const float peakDb = 20.0f * std::log10 (peak + 1.0e-9f);
                float targetGain = 1.0f;
                if (peakDb > thresholdDb)
                    targetGain = juce::Decibels::decibelsToGain (-(peakDb - thresholdDb) * 0.75f);
                rt.compGainSmooth += (targetGain - rt.compGainSmooth) * 0.2f;
                const float g = rt.compGainSmooth * juce::Decibels::decibelsToGain (makeupDb);
                temp.applyGain (0, 0, numSamples, g);
                temp.applyGain (1, 0, numSamples, g);
                const float vol = s.volume.load();
                const float pan = s.pan.load();
                const float leftGain  = (pan <= 0.0f) ? 1.0f : 1.0f - pan;
                const float rightGain = (pan >= 0.0f) ? 1.0f : 1.0f + pan;
                temp.applyGain (0, 0, numSamples, leftGain * vol);
                temp.applyGain (1, 0, numSamples, rightGain * vol);
                for (int ch = 0; ch < 2; ++ch)
                    mix.addFrom (ch, (int) blockStart, temp, ch, 0, numSamples);
            }
        }
        const float mvol = globalState.masterVolume.load();
        mix.applyGain (0, 0, (int) totalSamples, mvol);
        mix.applyGain (1, 0, (int) totalSamples, mvol);
        juce::WavAudioFormat format;
        std::unique_ptr<juce::AudioFormatWriter> writer (format.createWriterFor (
            new juce::FileOutputStream (file), rate, 2, 16, {}, 0));
        if (writer == nullptr) return false;
        return writer->writeFromAudioSampleBuffer (mix, 0, (int) totalSamples);
    }

    void openChannelEditor()
    {
        if (selectedTrack < 0 || selectedTrack >= (int) tracks.size()) return;
        Track& t = *tracks[(size_t) selectedTrack];
        if (channelEditor == nullptr)
            channelEditor = std::make_unique<ChannelEditorWindow> (t.state, t.name);
        else
        {
            channelEditor->setTrack (t.state, t.name);
            channelEditor->setVisible (true);
        }
        channelEditor->toFront (true);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff14161a));
        // Top toolbar: its own shade, split from the arrange area below.
        g.setColour (juce::Colour (0xff22252a));
        g.fillRect (0, 0, getWidth(), 44);
        g.setColour (juce::Colour (0xff34383e));
        g.fillRect (0, 43, getWidth(), 1);
    }

    void resized() override
    {
        auto area = getLocalBounds();
        menuBar.setBounds (area.removeFromTop (24));
        auto top = area.removeFromTop (44);
        selectButton.setBounds (top.removeFromLeft (44).reduced (4));
        razorButton.setBounds (top.removeFromLeft (44).reduced (4));
        deleteButton.setBounds (top.removeFromLeft (80).reduced (4));
        zoomLabel.setBounds (top.removeFromLeft (45).reduced (4));
        zoomSlider.setBounds (top.removeFromLeft (160).reduced (4));
        snapLabel.setBounds (top.removeFromLeft (44).reduced (4));
        snapBox.setBounds (top.removeFromLeft (72).reduced (4));
        audioButton.setBounds (top.removeFromLeft (64).reduced (4));
        addTrackButton.setBounds (top.removeFromLeft (44).reduced (4));
        transport.setBounds (area.removeFromBottom (64));
        if (mixerOpen)
            mixer.setBounds (area.removeFromBottom (170));
        else
            mixer.setVisible (false);
        if (browserOpen)
            browser.setBounds (area.removeFromRight (220));
        tracksViewport.setBounds (area);
        // Fill the viewport height: no empty light area below the lanes.
        // NOTE: size from the viewport's own bounds, never getViewWidth() /
        // getViewHeight() — those return the visible area of the child, which
        // is clamped to the child's current size, so a zero-size child locks
        // itself at zero width forever (the v2.2 blank-timeline bug).
        tracksArea.setSize (tracksViewport.getWidth(),
                            juce::jmax (tracksArea.totalHeight(), tracksViewport.getHeight()));
    }

    void buttonClicked (juce::Button* b) override
    {
        if (b == &selectButton) setTool (TimelineComponent::Tool::Select);
        else if (b == &razorButton) setTool (TimelineComponent::Tool::Razor);
        else if (b == &addTrackButton) addTrack();
        else if (b == &deleteButton) timeline.deleteSelected();
        else if (b == &audioButton) openAudioSettings();
    }

    void setTool (TimelineComponent::Tool t)
    {
        timeline.setTool (t);
        selectButton.setToggleState (t == TimelineComponent::Tool::Select, juce::dontSendNotification);
        razorButton.setToggleState (t == TimelineComponent::Tool::Razor, juce::dontSendNotification);
    }

    void sliderValueChanged (juce::Slider* s) override
    {
        if (s == &zoomSlider) timeline.setPixelsPerSecond (s->getValue());
    }

    void comboBoxChanged (juce::ComboBox* box) override
    {
        if (box == &snapBox)
        {
            static const int divisions[] = { 4, 8, 16, 32 };
            const int id = snapBox.getSelectedId();
            if (id >= 1 && id <= 4) timeline.setSnapDivision (divisions[id - 1]);
        }
    }

    bool keyPressed (const juce::KeyPress& key) override
    {
        const auto mods = key.getModifiers();
        const bool ctrl = mods.isCtrlDown() || mods.isCommandDown();
        const int kc = key.getKeyCode();
        const juce::juce_wchar tc = key.getTextCharacter();
        if (ctrl && (kc == 'z' || kc == 'Z')) { if (mods.isShiftDown()) timeline.redo(); else timeline.undo(); return true; }
        if (ctrl && (kc == 'y' || kc == 'Y')) { timeline.redo(); return true; }
        if (ctrl && (kc == 'c' || kc == 'C')) { timeline.copySelected(); return true; }
        if (ctrl && (kc == 'v' || kc == 'V')) { timeline.pasteAtPlayhead (mods.isShiftDown()); return true; }
        if (mods.isShiftDown() && (kc == 't' || kc == 'T')) { deleteSelectedTrack(); return true; }
        if (key.isKeyCode (juce::KeyPress::spaceKey))
        {
            if (clipPlayer.isPlaying()) clipPlayer.stop(); else clipPlayer.start();
            return true;
        }
        // '.' and '>' (Shift+.) return the playhead to time zero.
        // Delete / Backspace still delete the selected clip — never re-bound.
        if (kc == '.' || kc == '>' || tc == '.' || tc == '>')
        {
            clipPlayer.seek (0.0);
            return true;
        }
        if (kc == '/' || tc == '/')
        {
            clipPlayer.toggleLoop();
            timeline.repaint();
            return true;
        }
        if (kc == 'p' || kc == 'P')
        {
            timeline.setLoopAroundSelected();
            return true;
        }
        if (key.getKeyCode() == 's' || key.getKeyCode() == 'S')
        {
            timeline.splitSelectedAtPlayhead();
            return true;
        }
        if (kc == 'c' || kc == 'C')
        {
            globalState.metronomeEnabled.store (! globalState.metronomeEnabled.load());
            timeline.repaint();
            return true;
        }
        if (key.getKeyCode() == 'x' || key.getKeyCode() == 'X')
        {
            openChannelEditor();
            return true;
        }
        if (key.isKeyCode (juce::KeyPress::F5Key))
        {
            toggleBrowser();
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
        timeline.repaint();
        // Auto-scroll: keep the playhead visible while playing.
        if (clipPlayer.isPlaying())
            tracksArea.scrollTimelineTo (timeline.secondsToX (clipPlayer.getPositionSeconds()));
    }

private:
    juce::AudioDeviceManager deviceManager;
    GlobalState globalState;
    std::vector<std::shared_ptr<Track>> tracks;
    ClipPlayer clipPlayer;
    juce::AudioSourcePlayer sourcePlayer;
    TimelineComponent timeline;
    TracksAreaComponent tracksArea;
    TransportBarComponent transport;
    MixerComponent mixer;
    BrowserComponent browser;
    juce::Viewport tracksViewport;
    juce::MenuBarComponent menuBar;
    IconButton selectButton { IconButton::Icon::Pointer };
    IconButton razorButton { IconButton::Icon::Razor };
    juce::TextButton deleteButton, addTrackButton, audioButton;
    juce::Label zoomLabel, snapLabel;
    juce::Slider zoomSlider;
    juce::ComboBox snapBox;
    int selectedTrack = 0;
    bool browserOpen = false;
    bool mixerOpen = true;
    std::unique_ptr<ChannelEditorWindow> channelEditor;
    std::unique_ptr<AudioSettingsWindow> audioWindow;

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
        centreWithSize (1200, 780);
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
    const juce::String getApplicationVersion() override { return "2.3.2"; }
    bool moreThanOneInstanceAllowed() override { return true; }

    void initialise (const juce::String&) override
    {
        mainWindow = std::make_unique<MainWindow> (getApplicationName() + " v" + getApplicationVersion());
    }
    void shutdown() override { mainWindow = nullptr; }
    void systemRequestedQuit() override { quit(); }

private:
    std::unique_ptr<MainWindow> mainWindow;
};

START_JUCE_APPLICATION (SimpleDAWApplication)
