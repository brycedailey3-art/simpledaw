// SimpleDAW v3.2.2 - multi-track audio editor.
// Drag audio files from Explorer onto any track lane or track header.
// Tools (top bar, Studio One style): Select (pointer), Razor (splits a clip
// where you click), Pencil (draws MIDI regions — regions come later, the tool
// is here now), Delete. '+' adds a track at once, no dialog. Right-click an
// empty lane to add a track. Drag a clip onto another lane to move it there.
// Menu bar (top): File > New / Open / Save / Save As / Close Song /
// Export Mixdown (WAV, name + folder dialog). Songs save as .sdaw files:
// a zip with project.json + one 32-bit float WAV per clip. The start page
// lists recent songs, opens one on a click, and offers
// to recover autosaves left by a crash. Autosave runs every 30 seconds.
// Options > Audio Device (device, rate, buffer) + VST Locations (VST3
// search paths, saved in the app settings, scanned for plugins).
// Chop (S key: split at playhead), move clips, delete clips, play/stop.
// Grid snap: cursor, razor and clip moves snap to the grid; the Snap box
// sets the steps (1/4, 1/8, 1/16, 1/32); hold Shift while moving to turn
// snap off. Ruler click moves the playhead; lane clicks never move it.
// Track headers, Studio One style, adaptive (Tesler's Law: the complexity
// exists, the user reveals it by widening). Drag the header's right edge to
// resize: standard width shows name + volume + pan knob; wider reveals the
// 3-band EQ (100 Hz / 700 Hz / 10 kHz shelf); max width adds the compressor
// (Gain + Reduction). Pan is a knob, volume a fader — different controls look
// different. Mute, solo, level meter. Click a header to select the track;
// double-click the name to rename it. New tracks auto-name Track 1, Track 2, ...
// X opens the channel editor (free-floating window): 3-band EQ + CLA-2A
// style compressor (Gain + Reduction), plus a blank plugin drop area.
// Bottom transport bar (centred): return to zero, rewind, stop, play,
// fast forward, loop, tempo, metronome, master fader, zoom. Browser and
// Mixer buttons stay at the right.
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
#include <thread>

// App settings file, shared by VST locations, recent songs and the
// known-plugin list. Lives in the OS app-data folder, survives restarts.
static juce::PropertiesFile& getSimpleDAWSettings()
{
    static std::unique_ptr<juce::PropertiesFile> settings;
    if (settings == nullptr)
    {
        juce::PropertiesFile::Options options;
        options.applicationName = "SimpleDAW";
        options.folderName = "SimpleDAW";
        options.filenameSuffix = "settings";
        options.osxLibrarySubFolder = "Application Support";
        settings = std::make_unique<juce::PropertiesFile> (options);
    }
    return *settings;
}

// Recent songs, most recent first, max 10. Stored as ;-joined full paths.
static juce::StringArray getRecentSongFiles()
{
    juce::String saved = getSimpleDAWSettings().getValue ("recentSongs");
    return saved.isNotEmpty() ? juce::StringArray::fromTokens (saved, ";", "") : juce::StringArray();
}
static void addRecentSongFile (const juce::File& file)
{
    if (file == juce::File()) return;
    auto list = getRecentSongFiles();
    list.removeString (file.getFullPathName());
    list.insert (0, file.getFullPathName());
    while (list.size() > 10) list.remove (list.size() - 1);
    getSimpleDAWSettings().setValue ("recentSongs", list.joinIntoString (";"));
    getSimpleDAWSettings().saveIfNeeded();
}
static void removeRecentSongFile (const juce::File& file)
{
    auto list = getRecentSongFiles();
    if (! list.contains (file.getFullPathName())) return;
    list.removeString (file.getFullPathName());
    getSimpleDAWSettings().setValue ("recentSongs", list.joinIntoString (";"));
    getSimpleDAWSettings().saveIfNeeded();
}

// Autosave file for a song sits next to it: Song.autosave.sdaw.
// A song that was never saved autosaves to the Documents folder instead.
static juce::File getAutosaveFileFor (const juce::File& projectFile)
{
    if (projectFile == juce::File()) return juce::File();
    return projectFile.getSiblingFile (projectFile.getFileNameWithoutExtension() + ".autosave.sdaw");
}
static juce::File getUntitledAutosaveFile()
{
    return juce::File::getSpecialLocation (juce::File::userDocumentsDirectory)
               .getChildFile ("SimpleDAW Autosave.sdaw");
}

static juce::String relativeDateString (const juce::Time& t)
{
    const auto now = juce::Time::getCurrentTime();
    const int days = (int) ((now.toMilliseconds() - t.toMilliseconds()) / 86400000LL);
    if (days <= 0) return "Today";
    if (days == 1) return "Yesterday";
    if (days < 30) return juce::String (days) + " days ago";
    return t.formatted ("%d %b %Y");
}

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
// One VST insert slot: a plugin instance + its bypass flag + the description
// it was created from (so save/load and undo can recreate it).
struct InsertSlot
{
    std::shared_ptr<juce::AudioPluginInstance> instance;
    juce::PluginDescription desc;
    bool bypassed = false;
};
struct Track
{
    using ClipList = std::vector<std::shared_ptr<Clip>>;
    using InsertList = std::vector<InsertSlot>;
    Track()
    {
        clips.store (std::make_shared<const ClipList>());
        inserts.store (std::make_shared<const InsertList>());
    }
    TrackState state;
    std::atomic<std::shared_ptr<const ClipList>> clips;
    std::atomic<std::shared_ptr<const InsertList>> inserts;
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
    std::shared_ptr<const InsertList> loadInserts() const { return inserts.load(); }
    template <typename F> void modifyInserts (F&& f)
    {
        auto copy = std::make_shared<InsertList> (*inserts.load());
        f (*copy);
        inserts.store (std::make_shared<const InsertList> (std::move (*copy)));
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
    std::atomic<float> fadeInSec { 0.0f }, fadeOutSec { 0.0f }; // corner fade handles, seconds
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

// Fade gain at a position inside a clip (position in the clip's own samples).
// Used by live playback and by the offline mixdown, so both hear the fades.
inline float clipFadeGain (const Clip& c, double srcPos)
{
    const double total = (double) c.buffer.getNumSamples();
    float g = 1.0f;
    const float fi = c.fadeInSec.load();
    if (fi > 0.0f)
    {
        const double fiSamples = (double) fi * c.sampleRate;
        if (fiSamples > 0.0 && srcPos < fiSamples) g *= (float) (srcPos / fiSamples);
    }
    const float fo = c.fadeOutSec.load();
    if (fo > 0.0f)
    {
        const double foSamples = (double) fo * c.sampleRate;
        if (foSamples > 0.0 && srcPos > total - foSamples) g *= (float) ((total - srcPos) / foSamples);
    }
    return g;
}

// Imported audio cap (Fix 11): a corrupt WAV header claiming a huge length
// used to crash the app in setSize (bad_alloc). 30 minutes is the ceiling.
static constexpr double kMaxAudioMinutes = 30.0;
inline bool audioExceedsCap (int64_t lengthInSamples, double sampleRate)
{
    return sampleRate > 0.0 && lengthInSamples > (int64_t) (kMaxAudioMinutes * 60.0 * sampleRate);
}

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
        // Re-prepare every VST insert for the new device settings. The
        // device is stopped while this runs, so no callback is live.
        if (auto trackList = playerTracks.load())
            for (auto& t : *trackList)
                if (auto ins = t->loadInserts())
                    for (auto& slot : *ins)
                        if (slot.instance != nullptr)
                        {
                            slot.instance->releaseResources();
                            slot.instance->prepareToPlay (sampleRate, lastBlockSize);
                        }
    }
    int getLastBlockSize() const { return lastBlockSize; }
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
                        const float fg = clipFadeGain (*c, srcPos);
                        for (int ch = 0; ch < numChans; ++ch)
                        {
                            const int srcCh = juce::jmin (ch, c->buffer.getNumChannels() - 1);
                            const float* d = c->buffer.getReadPointer (srcCh);
                            tempBuffer.addSample (ch, n, (d[i0] + (float) (frac * (d[i1] - d[i0]))) * fg);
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

            // VST inserts (pre-fader). Same lock-free snapshot pattern as
            // clips: the UI swaps the list, the callback only loads it.
            {
                auto insertList = t->loadInserts();
                if (insertList != nullptr && ! insertList->empty())
                {
                    juce::AudioBuffer<float> ioBuffer (tempBuffer.getArrayOfWritePointers(),
                                                       juce::jmin (2, tempBuffer.getNumChannels()),
                                                       0, info.numSamples);
                    juce::MidiBuffer midi;
                    for (auto& slot : *insertList)
                    {
                        if (slot.bypassed || slot.instance == nullptr) continue;
                        slot.instance->processBlock (ioBuffer, midi);
                    }
                }
            }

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
    std::function<void (int)> onReorderTo; // target track index
    std::function<int (int)> onTrackIndexAtY; // y in TracksArea -> track index
    std::function<void (juce::Point<int>)> onTrackMenu; // screen position
    int trackIndex = -1;
    int dragStartY = 0, dragTarget = -1;
    bool reorderDragging = false;
    bool reorderArmed = false;
    void startRename() { nameLabel.showEditor(); }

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

        volumeSlider.setSliderStyle (juce::Slider::LinearHorizontal);
        volumeSlider.setRange (0.0, 100.0, 1.0);
        volumeSlider.setValue (100.0, juce::dontSendNotification);
        volumeSlider.setTextBoxStyle (juce::Slider::TextBoxRight, false, 48, 18);
        volumeSlider.setTextValueSuffix ("%");
        volumeSlider.addListener (this);
        addAndMakeVisible (volumeSlider);

        // Pan is a knob, not a slider: different controls look different.
        setupKnob (panKnob, panKnobLabel, "Pan");
        panKnob.setRange (-100.0, 100.0, 1.0);
        panKnob.setTextValueSuffix ("");

        addAndMakeVisible (meter);

        setupKnob (lowKnob, lowLabel, "100 Hz");
        setupKnob (midKnob, midLabel, "700 Hz");
        setupKnob (highKnob, highLabel, "10 kHz");

        // Compressor (max width only): Gain + Reduction, the same knobs as
        // the channel editor.
        setupKnob (gainKnob, gainLabel, "Gain");
        setupKnob (reductionKnob, reductionLabel, "Reduction");
        reductionKnob.setRange (0.0, 100.0, 1.0);
        reductionKnob.setTextValueSuffix ("");

        startTimerHz (10); // keep controls in sync with state changed elsewhere
    }

    void setNameText (const juce::String& n) { nameLabel.setText (n, juce::dontSendNotification); }
    void setSelected (bool v) { selected = v; repaint(); }

    void mouseDown (const juce::MouseEvent& e) override
    {
        if (e.mods.isRightButtonDown())
        {
            if (onSelect != nullptr) onSelect();
            if (onTrackMenu != nullptr) onTrackMenu (e.getScreenPosition());
            return;
        }
        if (onSelect != nullptr) onSelect();
        dragStartY = e.y;
        // Reorder only arms from the grip box (left edge of the header row),
        // so a plain header drag never reorders by accident.
        reorderArmed = (e.x < 12 && e.y < 22);
        reorderDragging = false;
        dragTarget = -1;
    }
    void mouseMove (const juce::MouseEvent& e) override
    {
        // Hand cursor over the grip box, so the user knows it drags.
        setMouseCursor ((e.x < 12 && e.y < 22) ? juce::MouseCursor::PointingHandCursor
                                               : juce::MouseCursor::NormalCursor);
    }
    void mouseExit (const juce::MouseEvent&) override
    {
        setMouseCursor (juce::MouseCursor::NormalCursor);
    }
    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (! reorderDragging && reorderArmed && std::abs (e.y - dragStartY) > 4) reorderDragging = true;
        if (reorderDragging && onTrackIndexAtY != nullptr)
            dragTarget = onTrackIndexAtY (getY() + e.y);
    }
    void mouseUp (const juce::MouseEvent&) override
    {
        if (reorderDragging && onReorderTo != nullptr && dragTarget >= 0)
            onReorderTo (dragTarget);
        reorderDragging = false;
        reorderArmed = false; // v3.2.1 cleanup: never arm a later drag
    }

    void timerCallback() override
    {
        volumeSlider.setValue (state.volume.load() * 100.0, juce::dontSendNotification);
        panKnob.setValue (state.pan.load() * 100.0, juce::dontSendNotification);
        lowKnob.setValue (state.eqLowDb.load(), juce::dontSendNotification);
        midKnob.setValue (state.eqMidDb.load(), juce::dontSendNotification);
        highKnob.setValue (state.eqHighDb.load(), juce::dontSendNotification);
        gainKnob.setValue (state.compGainDb.load(), juce::dontSendNotification);
        reductionKnob.setValue (state.compReduction.load(), juce::dontSendNotification);
        muteButton.setToggleState (state.muted.load(), juce::dontSendNotification);
        soloButton.setToggleState (state.solo.load(), juce::dontSendNotification);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff363a40));
        g.setColour (selected ? juce::Colour (0xff4a90d9) : juce::Colour (0xff454a51));
        g.drawRect (getLocalBounds(), selected ? 2 : 1);
        // Reorder grip: thin box on the left edge of the header row.
        g.setColour (juce::Colour (0xff4a5058));
        g.fillRect (0, 0, 12, 22);
        g.setColour (juce::Colour (0xff7d848d));
        for (int i = 0; i < 3; ++i)
            g.fillEllipse (5.0f, (float) (4 + i * 5), 2.0f, 2.0f);
        // Divider between the EQ and compressor groups, max width only.
        if (! compDivider.isEmpty())
        {
            g.setColour (juce::Colour (0xff454a51));
            g.fillRect (compDivider);
        }
    }

    void resized() override
    {
        const int w = getWidth();
        auto area = getLocalBounds().reduced (4);
        // The knob row gets what is left after name, volume, and meter.
        // At the default 150px lane that is 86px — room for full-size knobs.
        const int knobH = area.getHeight() - 22 - 24 - 10;
        const bool showEq = w >= 300 && knobH >= 54;
        const bool showComp = w >= 440 && knobH >= 54;
        lowKnob.setVisible (showEq);
        lowLabel.setVisible (showEq);
        midKnob.setVisible (showEq);
        midLabel.setVisible (showEq);
        highKnob.setVisible (showEq);
        highLabel.setVisible (showEq);
        gainKnob.setVisible (showComp);
        gainLabel.setVisible (showComp);
        reductionKnob.setVisible (showComp);
        reductionLabel.setVisible (showComp);
        compDivider = juce::Rectangle<int>();
        // Name row: grip, name, M, S. Always visible.
        auto nameRow = area.removeFromTop (22);
        nameRow.removeFromLeft (12); // room for the reorder grip box
        soloButton.setBounds (nameRow.removeFromRight (28).reduced (1));
        muteButton.setBounds (nameRow.removeFromRight (28).reduced (1));
        nameLabel.setBounds (nameRow);
        if (showEq)
        {
            // Wide: volume fader on its own slim row, pan joins the knob
            // row with the EQ (and the compressor at max width), so every
            // knob is full size.
            volumeSlider.setBounds (area.removeFromTop (24).reduced (0, 2));
            meter.setBounds (area.removeFromBottom (10));
            auto knobs = area.withHeight (juce::jmin (72, area.getHeight()));
            knobs.setY (area.getY() + (area.getHeight() - knobs.getHeight()) / 2);
            const int n = showComp ? 6 : 4;
            const int kw = knobs.getWidth() / n;
            placeKnob (knobs.removeFromLeft (kw), panKnobLabel, panKnob);
            placeKnob (knobs.removeFromLeft (kw), lowLabel, lowKnob);
            placeKnob (knobs.removeFromLeft (kw), midLabel, midKnob);
            placeKnob (knobs.removeFromLeft (kw), highLabel, highKnob);
            if (showComp)
            {
                compDivider = juce::Rectangle<int> (knobs.getX(), knobs.getY(), 1, knobs.getHeight());
                placeKnob (knobs.removeFromLeft (kw), gainLabel, gainKnob);
                placeKnob (knobs, reductionLabel, reductionKnob);
            }
        }
        else
        {
            // Standard width: name + volume + pan knob only. Centre the
            // short block in the lane instead of leaving a void below it.
            area.removeFromTop (juce::jmax (0, (area.getHeight() - 64 - 10) / 2));
            auto volRow = area.removeFromTop (64);
            auto panCol = volRow.removeFromRight (56);
            panKnobLabel.setBounds (panCol.removeFromTop (14));
            panKnob.setBounds (panCol);
            volumeSlider.setBounds (volRow.reduced (0, 20));
            meter.setBounds (area.removeFromTop (10));
        }
    }

    void sliderValueChanged (juce::Slider* s) override
    {
        // Sticky center: volume snaps to 0 near the bottom, pan snaps to
        // centre near the middle, so both land exactly where meant.
        if (s == &volumeSlider)
        {
            double v = s->getValue();
            if (v < 3.0) { v = 0.0; s->setValue (0.0, juce::dontSendNotification); }
            state.volume.store ((float) (v / 100.0));
        }
        else if (s == &panKnob)
        {
            double v = s->getValue();
            if (std::abs (v) < 5.0) { v = 0.0; s->setValue (0.0, juce::dontSendNotification); }
            state.pan.store ((float) (v / 100.0));
        }
        else if (s == &lowKnob) state.eqLowDb.store ((float) s->getValue());
        else if (s == &midKnob) state.eqMidDb.store ((float) s->getValue());
        else if (s == &highKnob) state.eqHighDb.store ((float) s->getValue());
        else if (s == &gainKnob) state.compGainDb.store ((float) s->getValue());
        else if (s == &reductionKnob) state.compReduction.store ((float) s->getValue());
    }

    void buttonClicked (juce::Button* b) override
    {
        if (b == &muteButton) state.muted.store (muteButton.getToggleState());
        else if (b == &soloButton) state.solo.store (soloButton.getToggleState());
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

    TrackState& state;
    LevelMeter meter;
    bool selected = false;
    juce::Label nameLabel;
    juce::Label lowLabel, midLabel, highLabel, panKnobLabel, gainLabel, reductionLabel;
    juce::TextButton muteButton, soloButton;
    juce::Slider volumeSlider;
    juce::Slider panKnob, lowKnob, midKnob, highKnob, gainKnob, reductionKnob;
    juce::Rectangle<int> compDivider; // divider between EQ and compressor, max width only

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (TrackStripComponent)
};

//==============================================================================
// Rename window for a clip: a text field + OK/Cancel, async
// (JUCE modal loops are off on Linux, so no modal dialogs).
class ClipRenameWindow : public juce::DocumentWindow
{
public:
    ClipRenameWindow (const juce::String& currentName, std::function<void (const juce::String&)> onOk)
        : DocumentWindow ("Rename clip", juce::Colour (0xff232629), DocumentWindow::allButtons),
          onRename (std::move (onOk))
    {
        auto* content = new RenameContent (currentName);
        content->onAccept = [this, content] { if (onRename != nullptr) onRename (content->nameEditor.getText()); setVisible (false); };
        content->onCancel = [this] { setVisible (false); };
        setContentOwned (content, true);
        setResizable (false, false);
        centreWithSize (320, 110);
        setVisible (true);
    }
    void closeButtonPressed() override { setVisible (false); }
private:
    struct RenameContent : public juce::Component, public juce::Button::Listener
    {
        juce::TextEditor nameEditor;
        juce::TextButton okButton, cancelButton;
        std::function<void()> onAccept, onCancel;
        RenameContent (const juce::String& currentName)
        {
            nameEditor.setText (currentName, juce::dontSendNotification);
            nameEditor.selectAll();
            addAndMakeVisible (nameEditor);
            okButton.setButtonText ("OK");
            okButton.addListener (this);
            addAndMakeVisible (okButton);
            cancelButton.setButtonText ("Cancel");
            cancelButton.addListener (this);
            addAndMakeVisible (cancelButton);
        }
        void resized() override
        {
            auto area = getLocalBounds().reduced (10);
            nameEditor.setBounds (area.removeFromTop (28));
            area.removeFromTop (8);
            auto row = area.removeFromTop (28);
            okButton.setBounds (row.removeFromRight (80));
            row.removeFromRight (8);
            cancelButton.setBounds (row.removeFromRight (80));
        }
        void buttonClicked (juce::Button* b) override
        {
            if (b == &okButton && onAccept != nullptr) onAccept();
            else if (b == &cancelButton && onCancel != nullptr) onCancel();
        }
    };
    std::function<void (const juce::String&)> onRename;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ClipRenameWindow)
};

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
    void setOnAddTrack (std::function<void()> cb) { onAddTrack = std::move (cb); }
    void setOnStructureChanged (std::function<void()> cb) { onStructureChanged = std::move (cb); }
    void setOnDeleteTrack (std::function<void()> cb) { onDeleteTrack = std::move (cb); }

    enum class Tool { Select, Razor, Pencil };
    void setTool (Tool t)
    {
        activeTool = t;
        setMouseCursor (t == Tool::Razor ? juce::MouseCursor::CrosshairCursor
                        : t == Tool::Pencil ? pencilCursor()
                                            : juce::MouseCursor::NormalCursor);
        repaint();
    }

    // Grid snap: steps are fractions of a bar (1/4, 1/8, 1/16, 1/32).
    void setSnapDivision (int d) { snapDivision = juce::jlimit (4, 32, d); repaint(); }
    void setSnapEnabled (bool e) { snapEnabled = e; repaint(); }
    bool isSnapEnabled() const { return snapEnabled; }
    int allocateClipId() { return nextClipId++; }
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
        float fadeInSec = 0.0f, fadeOutSec = 0.0f;
        juce::AudioBuffer<float> buffer;
    };
    struct InsertSnap
    {
        juce::PluginDescription desc;
        bool bypassed = false;
        juce::String stateBase64; // filled by save only, empty for undo
    };
    struct TrackSnap
    {
        juce::String name;
        float volume = 1.0f, pan = 0.0f, eqLow = 0.0f, eqMid = 0.0f, eqHigh = 0.0f;
        float compGain = 0.0f, compReduction = 0.0f;
        bool muted = false, solo = false;
        std::vector<ClipSnap> clips;
        std::vector<InsertSnap> inserts;
    };
    struct SongSnap { std::vector<TrackSnap> tracks; int selectedTrack = -1; };

    // Callbacks into MainComponent: create a plugin instance from a saved
    // description, and retire an instance that is no longer used (freed on a
    // delay, so the audio thread never sees a destroyed instance).
    std::function<std::shared_ptr<juce::AudioPluginInstance> (const juce::PluginDescription&, const juce::String&)> onCreatePluginInstance;
    std::function<void (std::shared_ptr<juce::AudioPluginInstance>)> onRetirePluginInstance;

    SongSnap capture (bool withPluginState = false)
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
                cs.fadeInSec = c->fadeInSec.load(); cs.fadeOutSec = c->fadeOutSec.load();
                cs.buffer.makeCopyOf (c->buffer);
                ts.clips.push_back (std::move (cs));
            }
            // Inserts: descriptions + bypass always; live plugin state only
            // for save (state blobs are too heavy for every undo push).
            if (auto ins = t->loadInserts())
            {
                for (auto& slot : *ins)
                {
                    InsertSnap isn;
                    isn.desc = slot.desc;
                    isn.bypassed = slot.bypassed;
                    if (withPluginState && slot.instance != nullptr)
                    {
                        juce::MemoryBlock state;
                        slot.instance->getStateInformation (state);
                        if (state.getSize() > 0)
                            isn.stateBase64 = juce::Base64::toBase64 (state.getData(), (int) state.getSize());
                    }
                    ts.inserts.push_back (std::move (isn));
                }
            }
            s.tracks.push_back (std::move (ts));
        }
        return s;
    }
    // Fix 9: metadata-only fingerprint — track names/settings, clip ids/
    // names/starts/lengths/fades, insert descs/bypass. No audio copies, so
    // it is cheap enough to run on every undo push.
    static void appendTrackMeta (juce::String& fp, const juce::String& name,
        float volume, float pan, float eqLow, float eqMid, float eqHigh,
        float compGain, float compReduction, bool muted, bool solo)
    {
        fp << "T[" << name << "," << juce::String (volume) << "," << juce::String (pan)
           << "," << (muted ? "1" : "0") << "," << (solo ? "1" : "0")
           << "," << juce::String (eqLow) << "," << juce::String (eqMid)
           << "," << juce::String (eqHigh) << "," << juce::String (compGain)
           << "," << juce::String (compReduction) << "]";
    }
    juce::String fingerprintOf (const SongSnap& s) const
    {
        juce::String fp;
        fp << "sel=" << s.selectedTrack << ";";
        for (auto& ts : s.tracks)
        {
            appendTrackMeta (fp, ts.name, ts.volume, ts.pan, ts.eqLow, ts.eqMid, ts.eqHigh,
                             ts.compGain, ts.compReduction, ts.muted, ts.solo);
            for (auto& cs : ts.clips)
                fp << "C[" << cs.id << "," << cs.name << "," << cs.startSample << ","
                   << cs.buffer.getNumSamples() << "," << cs.sampleRate << ","
                   << cs.fadeInSec << "," << cs.fadeOutSec << "]";
            for (auto& isn : ts.inserts)
                fp << "P[" << isn.desc.fileOrIdentifier << "," << isn.desc.uniqueId << ","
                   << (isn.bypassed ? "1" : "0") << "]";
        }
        return fp;
    }
    juce::String metadataFingerprint() const
    {
        juce::String fp;
        fp << "sel=" << selectedTrack << ";";
        for (auto& t : tracks)
        {
            appendTrackMeta (fp, t->name, t->state.volume.load(), t->state.pan.load(),
                             t->state.eqLowDb.load(), t->state.eqMidDb.load(), t->state.eqHighDb.load(),
                             t->state.compGainDb.load(), t->state.compReduction.load(),
                             t->state.muted.load(), t->state.solo.load());
            if (auto clips = t->loadClips())
                for (auto& c : *clips)
                    fp << "C[" << c->id << "," << c->name << "," << c->startSample.load() << ","
                       << c->buffer.getNumSamples() << "," << c->sampleRate << ","
                       << c->fadeInSec.load() << "," << c->fadeOutSec.load() << "]";
            if (auto ins = t->loadInserts())
                for (auto& slot : *ins)
                    fp << "P[" << slot.desc.fileOrIdentifier << "," << slot.desc.uniqueId << ","
                       << (slot.bypassed ? "1" : "0") << "]";
        }
        return fp;
    }
    void restore (const SongSnap& s)
    {
        player.stop();
        // Keep the old insert lists alive, matched by track index. An
        // instance whose description still matches is reused, so undo keeps
        // live plugin state and load reuses matching plugins instead of
        // recreating them. Anything not reused is retired on a delay.
        std::vector<Track::InsertList> oldInserts;
        for (auto& t : tracks)
            if (auto ins = t->loadInserts()) oldInserts.push_back (*ins);
        tracks.clear();
        for (size_t ti = 0; ti < s.tracks.size(); ++ti)
        {
            auto& ts = s.tracks[ti];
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
                c->fadeInSec.store (cs.fadeInSec); c->fadeOutSec.store (cs.fadeOutSec);
                c->buffer.makeCopyOf (cs.buffer);
                c->buildPeaks();
                list.push_back (std::move (c));
            }
            t->clips.store (std::make_shared<const Track::ClipList> (std::move (list)));
            Track::InsertList newInserts;
            std::vector<bool> oldReused;
            if (ti < oldInserts.size()) oldReused.assign (oldInserts[ti].size(), false);
            for (size_t ii = 0; ii < ts.inserts.size(); ++ii)
            {
                InsertSlot slot;
                slot.desc = ts.inserts[ii].desc;
                slot.bypassed = ts.inserts[ii].bypassed;
                if (ti < oldInserts.size() && ii < oldInserts[ti].size()
                    && oldInserts[ti][ii].instance != nullptr
                    && oldInserts[ti][ii].desc.fileOrIdentifier == ts.inserts[ii].desc.fileOrIdentifier
                    && oldInserts[ti][ii].desc.uniqueId == ts.inserts[ii].desc.uniqueId)
                {
                    slot.instance = oldInserts[ti][ii].instance;
                    oldReused[ii] = true;
                    if (ts.inserts[ii].stateBase64.isNotEmpty())
                    {
                        juce::MemoryBlock state;
                        juce::MemoryOutputStream out (state, false);
                        if (juce::Base64::convertFromBase64 (out, ts.inserts[ii].stateBase64))
                        {
                            out.flush();
                            slot.instance->setStateInformation (state.getData(), (int) state.getSize());
                        }
                    }
                }
                else if (onCreatePluginInstance != nullptr)
                {
                    slot.instance = onCreatePluginInstance (ts.inserts[ii].desc, ts.inserts[ii].stateBase64);
                }
                newInserts.push_back (std::move (slot));
            }
            if (ti < oldInserts.size())
                for (size_t oi = 0; oi < oldInserts[ti].size(); ++oi)
                    if (! oldReused[oi] && onRetirePluginInstance != nullptr)
                        onRetirePluginInstance (oldInserts[ti][oi].instance);
            t->inserts.store (std::make_shared<const Track::InsertList> (std::move (newInserts)));
            tracks.push_back (std::move (t));
        }
        for (size_t ti = s.tracks.size(); ti < oldInserts.size(); ++ti)
            for (auto& slot : oldInserts[ti])
                if (onRetirePluginInstance != nullptr)
                    onRetirePluginInstance (slot.instance);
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
        const juce::String fp = metadataFingerprint();
        if (! undoFingerprints.empty() && undoFingerprints.back() == fp) return; // no change: skip the audio copy
        undoStack.push_back (capture());
        undoFingerprints.push_back (fp);
        if (undoStack.size() > 20) { undoStack.erase (undoStack.begin()); undoFingerprints.erase (undoFingerprints.begin()); }
        redoStack.clear();
        redoFingerprints.clear();
    }
    void beginEdit() { pendingSnap = capture(); pendingActive = true; }
    void commitEdit()
    {
        if (! pendingActive) return;
        pendingActive = false;
        if (fingerprintOf (pendingSnap) == metadataFingerprint()) return; // drag/click changed nothing
        undoStack.push_back (pendingSnap);
        undoFingerprints.push_back (fingerprintOf (pendingSnap));
        if (undoStack.size() > 20) { undoStack.erase (undoStack.begin()); undoFingerprints.erase (undoFingerprints.begin()); }
        redoStack.clear();
        redoFingerprints.clear();
    }
    void cancelEdit() { pendingActive = false; }
    void clearUndoRedo()
    {
        undoStack.clear(); redoStack.clear();
        undoFingerprints.clear(); redoFingerprints.clear();
        pendingActive = false;
    }
    void undo()
    {
        if (undoStack.empty()) return;
        redoStack.push_back (capture());
        redoFingerprints.push_back (metadataFingerprint());
        SongSnap s = undoStack.back(); undoStack.pop_back(); undoFingerprints.pop_back();
        restore (s);
    }
    void redo()
    {
        if (redoStack.empty()) return;
        undoStack.push_back (capture());
        undoFingerprints.push_back (metadataFingerprint());
        SongSnap s = redoStack.back(); redoStack.pop_back(); redoFingerprints.pop_back();
        restore (s);
    }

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
        if (onZoomChanged != nullptr) onZoomChanged (pxPerSec);
    }
    double getPixelsPerSecond() const { return pxPerSec; }
    void setOnZoomChanged (std::function<void (double)> cb) { onZoomChanged = std::move (cb); }
    // v3.2.1 fix 1: MainComponent::selectTrack must sync this — the timeline
    // keeps its own selectedTrack, and pasteAtPlayhead reads it.
    void setSelectedTrack (int index) { selectedTrack = index; }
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
        // Fade handles: diagonal lines at the top corners, with a small
        // square at each fade end. Drag the top corners to change them.
        const float fi = clip.fadeInSec.load();
        if (fi > 0.0f)
        {
            const int fx = x + secondsToX (fi);
            g.drawLine ((float) x, (float) (laneY + laneH - 1), (float) fx, (float) laneY, 1.5f);
            g.fillRect (fx - 3, laneY + 1, 6, 6);
        }
        const float fo = clip.fadeOutSec.load();
        if (fo > 0.0f)
        {
            const int fx = x + w - secondsToX (fo);
            g.drawLine ((float) (x + w), (float) (laneY + laneH - 1), (float) fx, (float) laneY, 1.5f);
            g.fillRect (fx - 3, laneY + 1, 6, 6);
        }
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
        // Right-click: clip menu on a clip, add a track on empty space.
        // (The track menu lives on the track header's right-click.)
        if (e.mods.isRightButtonDown())
        {
            std::shared_ptr<Clip> hit = clipAt (e.x, e.y);
            if (hit != nullptr)
            {
                if (selectedIds.count (hit->id) == 0) { selectedIds = { hit->id }; selectedId = hit->id; }
                selectedTrack = ti;
                repaint();
                showClipMenu (hit, ti, e.getScreenPosition());
            }
            else if (onAddTrack != nullptr)
            {
                onAddTrack();
            }
            return;
        }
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
        // Pencil tool: draws MIDI regions when they land. The tool is here
        // now; regions come later. A click only selects the track.
        if (activeTool == Tool::Pencil) return;
        std::shared_ptr<Clip> hit = clipAt (e.x, e.y);
        if (hit != nullptr)
        {
            const double rate = player.getRate();
            const int cx = secondsToX (hit->startSample.load() / rate);
            const int cw = juce::jmax (2, secondsToX (hit->getLengthSeconds()));
            // Clip fade handle: top corners of the clip drag the fade in/out.
            const int clipTop = laneYForTrack (ti);
            if (clipTop >= 0 && e.y - clipTop <= 10
                && (std::abs (e.x - cx) <= 10 || std::abs (e.x - (cx + cw)) <= 10))
            {
                if (selectedIds.count (hit->id) == 0) { selectedIds = { hit->id }; selectedId = hit->id; }
                selectedTrack = ti;
                fadeClip = hit;
                fadeIsIn = (std::abs (e.x - cx) <= 10);
                fading = true;
                beginEdit();
                repaint();
                return;
            }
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
            // Alt-drag: copy the clip, then drag the copy.
            if (e.mods.isAltDown())
            {
                selectedIds = { hit->id };
                selectedId = hit->id;
                selectedTrack = ti;
                beginEdit();
                auto copy = copyClipInPlace (hit, ti);
                if (copy == nullptr) { cancelEdit(); return; }
                dragClips = { { copy, copy->startSample.load() } };
                dragStartX = e.x;
                dragTrack = ti;
                draggingClip = true;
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
            dragTrack = ti;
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
        if (fading && fadeClip != nullptr)
        {
            const double rate = player.getRate();
            const double clipLen = fadeClip->getLengthSeconds();
            const double t = xToSeconds (e.x);
            const double startSec = fadeClip->startSample.load() / rate;
            double f = fadeIsIn ? (t - startSec) : (startSec + clipLen - t);
            f = juce::jlimit (0.0, clipLen * 0.5, f);
            if (fadeIsIn) fadeClip->fadeInSec.store ((float) f);
            else fadeClip->fadeOutSec.store ((float) f);
            repaint();
            return;
        }
        if (trimming && trimClip != nullptr)
        {
            const double rate = player.getRate();
            const double t = snapTime (xToSeconds (e.x), e.mods.isShiftDown());
            lastTrimTarget = (int64_t) (t * rate);
            applyTrim (lastTrimTarget, false);
            return;
        }
        if (draggingClip && ! dragClips.empty())
        {
            const double rate = player.getRate();
            // Drag onto another lane moves the clips to that track.
            const int targetTrack = trackAtY (e.y);
            if (targetTrack >= 0 && targetTrack != dragTrack)
                moveDraggedClipsToTrack (targetTrack);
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
        if (trimming && trimClip != nullptr && lastTrimTarget >= 0)
            applyTrim (lastTrimTarget, true); // final exact trim on release
        if (trimming || draggingClip || fading) commitEdit();
        trimming = false;
        fading = false;
        fadeClip = nullptr;
        trimClip = nullptr;
        trimEdge = TrimEdge::none;
        lastTrimApplied = -1; lastTrimTarget = -1;
        draggingClip = false;
        dragTrack = -1;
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
        if (activeTool == Tool::Pencil) { setMouseCursor (pencilCursor()); return; }
        if (e.y < kLoopBarH + kRulerH || activeTool != Tool::Select) { setMouseCursor (juce::MouseCursor::NormalCursor); return; }
        std::shared_ptr<Clip> hit = clipAt (e.x, e.y);
        if (hit == nullptr) { setMouseCursor (juce::MouseCursor::NormalCursor); return; }
        const double rate = player.getRate();
        const int cx = secondsToX (hit->startSample.load() / rate);
        const int cw = juce::jmax (2, secondsToX (hit->getLengthSeconds()));
        const int ti = trackAtY (e.y);
        const bool fadeZone = ti >= 0 && e.y - laneYForTrack (ti) <= 10
            && (std::abs (e.x - cx) <= 10 || std::abs (e.x - (cx + cw)) <= 10);
        if (std::abs (e.x - cx) <= 6 || std::abs (e.x - (cx + cw)) <= 6 || fadeZone)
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

    // Trim application, shared by mouseDrag (throttled) and mouseUp (final).
    // Re-trimming only when the edge moved >= 256 samples stops the
    // full-buffer copy on every mouse move (Fix 10).
    void applyTrim (int64_t targetSample, bool force)
    {
        if (trimClip == nullptr) return;
        if (! force && lastTrimApplied >= 0 && std::llabs (targetSample - lastTrimApplied) < 256) return;
        const double rate = player.getRate();
        std::shared_ptr<Clip> replacement;
        if (trimEdge == TrimEdge::left)
        {
            const int64_t ce = trimStartSample + (int64_t) (trimClipTotal * rate / trimClip->sampleRate);
            if (targetSample > trimStartSample && targetSample < ce - (int64_t) (0.05 * rate))
                replacement = trimmedClipLeft (*trimClip, targetSample);
        }
        else if (trimEdge == TrimEdge::right)
        {
            const int64_t cs = trimStartSample;
            if (targetSample > cs + (int64_t) (0.05 * rate))
                replacement = trimmedClipRight (*trimClip, targetSample);
        }
        if (replacement != nullptr)
        {
            replaceClip (selectedTrack, replacement);
            trimClip = replacement;
            lastTrimApplied = targetSample;
        }
        lastTrimTarget = targetSample;
        updateTotalEnd();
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
        const double dropSec = (double) dropClip / clip.sampleRate;
        out->fadeInSec.store (juce::jmax (0.0f, clip.fadeInSec.load() - (float) dropSec));
        out->fadeOutSec.store (clip.fadeOutSec.load());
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
        const double cutSec = clip.getLengthSeconds() - (double) newLenClip / clip.sampleRate;
        out->fadeInSec.store (clip.fadeInSec.load());
        out->fadeOutSec.store (juce::jmax (0.0f, clip.fadeOutSec.load() - (float) cutSec));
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
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override
    {
        if (e.mods.isCtrlDown() || e.mods.isCommandDown())
        {
            // Ctrl+scroll zooms, keeping the time under the cursor fixed.
            const double secondsUnderCursor = xToSeconds (e.x);
            const double factor = wheel.deltaY > 0.0f ? 1.15 : (1.0 / 1.15);
            setPixelsPerSecond (pxPerSec * factor);
            if (auto* vp = findParentComponentOfClass<juce::Viewport>())
            {
                const int oldViewX = vp->getViewPositionX();
                const int newX = secondsToX (secondsUnderCursor);
                const int maxX = juce::jmax (0, getWidth() - vp->getViewWidth());
                vp->setViewPosition (juce::jlimit (0, maxX, newX - e.x + oldViewX), 0);
            }
            return;
        }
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
        if (kc == 'g' || kc == 'G')
        {
            groupSelectedClips();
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
        bool skippedTooLong = false;
        for (const auto& f : files)
        {
            juce::File file (f);
            if (! file.existsAsFile()) continue;
            std::unique_ptr<juce::AudioFormatReader> reader (fm.createReaderFor (file));
            if (reader == nullptr) continue;
            if (audioExceedsCap (reader->lengthInSamples, reader->sampleRate))
            {
                skippedTooLong = true;
                continue;
            }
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
        if (skippedTooLong)
            juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::WarningIcon, "File too long",
                "One or more files were skipped: SimpleDAW caps imported audio at 30 minutes.");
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

    // Copy a clip's audio into a new clip (new id, same name/colour/fades).
    std::shared_ptr<Clip> cloneClip (const std::shared_ptr<Clip>& clip)
    {
        if (clip == nullptr) return nullptr;
        auto copy = std::make_shared<Clip>();
        copy->id = nextClipId++;
        copy->name = clip->name;
        copy->colour = clip->colour;
        copy->sampleRate = clip->sampleRate;
        copy->buffer.makeCopyOf (clip->buffer);
        copy->fadeInSec.store (clip->fadeInSec.load());
        copy->fadeOutSec.store (clip->fadeOutSec.load());
        copy->buildPeaks();
        return copy;
    }
    // Drag a clip onto another lane: move it (and any other selected clips)
    // to that track, keeping its time position. Copy-on-write lists, so the
    // audio thread only ever sees complete snapshots.
    void moveDraggedClipsToTrack (int targetTrack)
    {
        if (targetTrack < 0 || targetTrack >= (int) tracks.size() || targetTrack == dragTrack) return;
        for (auto& entry : dragClips)
        {
            std::shared_ptr<Clip>& clip = entry.first;
            for (auto& t : tracks)
            {
                bool found = false;
                for (auto& c : *t->loadClips())
                    if (c == clip) { found = true; break; }
                if (found)
                {
                    t->modifyClips ([&] (auto& list)
                    {
                        list.erase (std::remove (list.begin(), list.end(), clip), list.end());
                    });
                    break;
                }
            }
            tracks[(size_t) targetTrack]->modifyClips ([&] (auto& list) { list.push_back (clip); });
        }
        dragTrack = targetTrack;
        selectedTrack = targetTrack;
        if (onTrackSelect != nullptr) onTrackSelect (targetTrack);
        updateTotalEnd();
    }
    // Alt-drag copy: same position as the original.
    std::shared_ptr<Clip> copyClipInPlace (const std::shared_ptr<Clip>& clip, int trackIndex)
    {
        if (clip == nullptr || trackIndex < 0 || trackIndex >= (int) tracks.size()) return nullptr;
        auto copy = cloneClip (clip);
        if (copy == nullptr) return nullptr;
        copy->startSample.store (clip->startSample.load());
        tracks[(size_t) trackIndex]->modifyClips ([&] (auto& list) { list.push_back (copy); });
        return copy;
    }
    // Menu duplicate: right after the original.
    std::shared_ptr<Clip> duplicateClip (const std::shared_ptr<Clip>& clip, int trackIndex)
    {
        if (clip == nullptr || trackIndex < 0 || trackIndex >= (int) tracks.size()) return nullptr;
        auto copy = cloneClip (clip);
        if (copy == nullptr) return nullptr;
        copy->startSample.store (clip->getEndSample (player.getRate()));
        tracks[(size_t) trackIndex]->modifyClips ([&] (auto& list) { list.push_back (copy); });
        updateTotalEnd();
        return copy;
    }
    // G: group the selected clips on each track into one long clip,
    // filling the gaps between them with silence.
    void groupSelectedClips()
    {
        if (selectedIds.size() < 2) return;
        pushUndo();
        const double rate = player.getRate();
        std::set<int> newSelected;
        for (auto& t : tracks)
        {
            std::vector<std::shared_ptr<Clip>> sel;
            for (auto& c : *t->loadClips())
                if (selectedIds.count (c->id) > 0) sel.push_back (c);
            if (sel.size() < 2) continue;
            std::sort (sel.begin(), sel.end(), [] (const auto& a, const auto& b)
                       { return a->startSample.load() < b->startSample.load(); });
            const int64_t ns = sel.front()->startSample.load();
            const int64_t ne = sel.back()->getEndSample (rate);
            const double groupRate = sel.front()->sampleRate;
            const int64_t newLen = (int64_t) std::llround ((ne - ns) * groupRate / rate);
            if (newLen <= 0) continue;
            auto grouped = std::make_shared<Clip>();
            grouped->id = nextClipId++;
            grouped->name = sel.front()->name;
            grouped->colour = sel.front()->colour;
            grouped->sampleRate = groupRate;
            grouped->startSample.store (ns);
            grouped->buffer.setSize (2, (int) juce::jmax<int64_t> (1, newLen));
            grouped->buffer.clear();
            for (auto& c : sel)
            {
                const int64_t off = (int64_t) std::llround ((c->startSample.load() - ns) * groupRate / rate);
                const int total = c->buffer.getNumSamples();
                const int srcChans = c->buffer.getNumChannels();
                for (int ch = 0; ch < 2; ++ch)
                {
                    const int srcCh = (srcChans == 1) ? 0 : juce::jmin (ch, srcChans - 1);
                    const float* d = c->buffer.getReadPointer (srcCh);
                    float* out = grouped->buffer.getWritePointer (ch);
                    for (int n = 0; n < total; ++n)
                    {
                        const int64_t dest = off + (int64_t) std::llround ((double) n * groupRate / c->sampleRate);
                        if (dest >= 0 && dest < newLen) out[dest] += d[n];
                    }
                }
            }
            grouped->buildPeaks();
            t->modifyClips ([&] (auto& list)
            {
                list.erase (std::remove_if (list.begin(), list.end(),
                    [&] (const auto& c) { return selectedIds.count (c->id) > 0; }), list.end());
                list.push_back (grouped);
            });
            newSelected.insert (grouped->id);
        }
        if (! newSelected.empty())
        {
            selectedIds = newSelected;
            selectedId = *newSelected.begin();
        }
        updateTotalEnd();
        repaint();
    }
    // Right-click menu on a clip: split, duplicate, group, rename, delete.
    void showClipMenu (std::shared_ptr<Clip> hit, int trackIndex, juce::Point<int> screenPos)
    {
        juce::PopupMenu menu;
        const double rate = player.getRate();
        const int64_t ph = player.playhead.load();
        const int64_t cs = hit->startSample.load();
        const int64_t ce = hit->getEndSample (rate);
        if (ph > cs && ph < ce)
            menu.addItem (1, "Split at playhead (S)");
        menu.addItem (2, "Duplicate");
        if (selectedIds.size() > 1)
            menu.addItem (3, "Group selected (G)");
        menu.addItem (4, "Rename...");
        menu.addSeparator();
        menu.addItem (5, "Delete");
        menu.showMenuAsync (juce::PopupMenu::Options().withTargetScreenArea (juce::Rectangle<int> (screenPos.x, screenPos.y, 1, 1)),
            [this, hit, trackIndex] (int result)
            {
                if (result == 1) splitSelectedAtPlayhead();
                else if (result == 2) { pushUndo(); duplicateClip (hit, trackIndex); repaint(); }
                else if (result == 3) groupSelectedClips();
                else if (result == 4) openClipRename (hit);
                else if (result == 5) deleteSelected();
            });
    }
    void openClipRename (std::shared_ptr<Clip> clip)
    {
        if (clip == nullptr) return;
        renameWindow = std::make_unique<ClipRenameWindow> (clip->name, [this, clip] (const juce::String& n)
        {
            if (n.isNotEmpty() && n != clip->name)
            {
                pushUndo();
                clip->name = n;
                repaint();
            }
        });
        renameWindow->toFront (true);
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
    std::function<void (double)> onZoomChanged;
    std::function<void()> onAddTrack;
    std::unique_ptr<ClipRenameWindow> renameWindow;
    double pxPerSec = 100.0;
    int selectedId = -1;
    int selectedTrack = -1;
    std::set<int> selectedIds;
    Tool activeTool = Tool::Select;
    std::vector<std::pair<std::shared_ptr<Clip>, int64_t>> dragClips;
    int dragStartX = 0;
    int dragTrack = -1; // track the dragged clips currently live on
    bool draggingClip = false;
    enum class TrimEdge { none, left, right };
    TrimEdge trimEdge = TrimEdge::none;
    std::shared_ptr<Clip> trimClip;
    int64_t trimStartSample = 0;
    int trimClipTotal = 0;
    bool trimming = false;
    // Fix 10: trim throttle — last applied / latest requested target, in
    // timeline samples at the player rate.
    int64_t lastTrimApplied = -1;
    int64_t lastTrimTarget = -1;
    bool fading = false;
    std::shared_ptr<Clip> fadeClip;
    bool fadeIsIn = true;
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
    std::vector<juce::String> undoFingerprints, redoFingerprints;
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
    enum class Icon { Return, Rewind, Stop, Play, FastForward, Loop, Pointer, Razor, Pencil };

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
            case Icon::Pencil:
                // Diagonal pencil: body + lead tip at the lower-left end.
                p.addQuadrilateral (cx + 2.0f, b.getY() + 1.0f, cx + 7.0f, b.getY() + 6.0f,
                                    cx - 3.0f, b.getY() + 15.0f, cx - 8.0f, b.getY() + 10.0f);
                p.addTriangle (cx - 8.0f, b.getY() + 10.0f, cx - 3.0f, b.getY() + 15.0f,
                               cx - 8.0f, b.getY() + 15.0f);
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

        // Zoom lives here now, not in the top bar: it belongs with the
        // transport, next to the master fader.
        zoomCaption.setText ("Zoom", juce::dontSendNotification);
        zoomCaption.setFont (10.0f);
        zoomCaption.setJustificationType (juce::Justification::centred);
        addAndMakeVisible (zoomCaption);
        zoomSlider.setSliderStyle (juce::Slider::LinearHorizontal);
        zoomSlider.setRange (20.0, 400.0, 1.0);
        zoomSlider.setValue (100.0, juce::dontSendNotification);
        zoomSlider.setTextBoxStyle (juce::Slider::NoTextBox, false, 0, 0);
        zoomSlider.addListener (this);
        addAndMakeVisible (zoomSlider);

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
        const int groupW = 44 + 44 + 44 + 48 + 44 + 48 + 56 + 84 + 140 + 160;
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
        auto tempoCol = group.removeFromLeft (84);
        tempoCaption.setBounds (tempoCol.removeFromTop (14));
        tempoLabel.setBounds (tempoCol);
        auto masterCol = group.removeFromLeft (140);
        masterCaption.setBounds (masterCol.removeFromTop (14));
        masterSlider.setBounds (masterCol);
        auto zoomCol = group.removeFromLeft (160);
        zoomCaption.setBounds (zoomCol.removeFromTop (14));
        zoomSlider.setBounds (zoomCol);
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
        else if (b == &metronomeButton)
        {
            // Tap tempo: click the Click button in rhythm and the tempo
            // follows. A lone click toggles the metronome as before.
            const double now = juce::Time::getMillisecondCounter() / 1000.0;
            if (lastTapTime > 0.0 && now - lastTapTime < 2.0)
            {
                tapTimes.push_back (now);
                if (tapTimes.size() > 8) tapTimes.erase (tapTimes.begin());
                if (tapTimes.size() >= 2)
                {
                    double sum = 0.0;
                    for (size_t i = 1; i < tapTimes.size(); ++i) sum += tapTimes[i] - tapTimes[i - 1];
                    const double avg = sum / (double) (tapTimes.size() - 1);
                    if (avg > 0.0)
                    {
                        state.tempoBpm.store (juce::jlimit (20.0, 300.0, 60.0 / avg));
                        state.metronomeEnabled.store (true);
                        metronomeButton.setToggleState (true, juce::dontSendNotification);
                    }
                }
                lastTapTime = now;
            }
            else
            {
                tapTimes.clear();
                tapTimes.push_back (now);
                lastTapTime = now;
                state.metronomeEnabled.store (metronomeButton.getToggleState());
            }
        }
        else if (b == &browserButton && onBrowserToggle != nullptr) onBrowserToggle();
        else if (b == &mixerButton && onMixerToggle != nullptr) onMixerToggle();
    }

    void sliderValueChanged (juce::Slider* s) override
    {
        if (s == &masterSlider) state.masterVolume.store ((float) (s->getValue() / 100.0));
        else if (s == &zoomSlider && onZoomChanged != nullptr) onZoomChanged (s->getValue());
    }

    void setBrowserOpen (bool open) { browserButton.setToggleState (open, juce::dontSendNotification); }
    void setMixerOpen (bool open) { mixerButton.setToggleState (open, juce::dontSendNotification); }
    void setZoomValue (double v) { zoomSlider.setValue (v, juce::dontSendNotification); }
    void setOnZoomChanged (std::function<void (double)> cb) { onZoomChanged = std::move (cb); }

    void timerCallback() override
    {
        // Keep the toggle buttons in sync with state changed elsewhere
        // ('/' key, double-click on the loop bar).
        loopButton.setToggleState (state.loopEnabled.load(), juce::dontSendNotification);
        metronomeButton.setToggleState (state.metronomeEnabled.load(), juce::dontSendNotification);
        masterSlider.setValue (state.masterVolume.load() * 100.0, juce::dontSendNotification);
        playButton.setPlaying (player.isPlaying());
        tempoLabel.refreshText(); // tap tempo changes the tempo behind this label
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
    double lastTapTime = -1.0;
    std::vector<double> tapTimes;
    juce::Label tempoCaption, masterCaption, zoomCaption;
    TempoLabel tempoLabel;
    juce::Slider masterSlider, zoomSlider;
    std::function<void (double)> onZoomChanged;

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

// VST locations: folders the future plugin scanner pulls VST3s from.
// Paths live in the app settings file, so they survive restarts.
// First run defaults to the standard VST3 folder for the OS.
// Shortcuts help overlay (v3.1): read-only list of every keyboard + mouse
// shortcut, opened from the Options menu.
class ShortcutsHelpWindow : public juce::DocumentWindow
{
public:
    ShortcutsHelpWindow()
        : DocumentWindow ("Keyboard shortcuts", juce::Colour (0xff232629), DocumentWindow::closeButton)
    {
        text.setMultiLine (true);
        text.setReadOnly (true);
        text.setCaretVisible (false);
        text.setColour (juce::TextEditor::backgroundColourId, juce::Colour (0xff232629));
        text.setColour (juce::TextEditor::textColourId, juce::Colours::white);
        text.setFont (juce::Font (13.0f));
        text.setText (juce::String (
            "KEYBOARD\n"
            "Space  Play / stop\n"
            "Ctrl+N  New song\n"
            "Ctrl+O  Open song\n"
            "Ctrl+S  Save song\n"
            "Ctrl+Z  Undo    Ctrl+Shift+Z / Ctrl+Y  Redo\n"
            "Ctrl+C  Copy selected clips    Ctrl+V  Paste at playhead\n"
            "Shift+T  Delete track\n"
            "Delete / Backspace  Delete selected clips\n"
            "S  Split selected clips at playhead\n"
            "G  Group selected clips into one\n"
            "P  Loop around selected clip\n"
            "/  Loop on / off\n"
            ".  Return playhead to start\n"
            "C  Metronome on / off\n"
            "X  Channel editor for selected track\n"
            "E  Zoom in    W  Zoom out\n"
            "F5  Show / hide browser\n"
            "\n"
            "MOUSE\n"
            "Drag across the loop bar  Set the loop range\n"
            "Click the ruler  Move the playhead (drag to scrub)\n"
            "Drag a clip edge  Trim the clip\n"
            "Drag a clip top corner  Fade in / out\n"
            "Alt-drag a clip  Copy it\n"
            "Drag a lane divider  Resize the lane\n"
            "Double-click a track name  Rename the track\n"
            "Drag the grip at a track header's left edge  Reorder the track\n"
            "Double-click the tempo  Type a BPM (wheel nudges it)\n"
            "Hold Shift while dragging  Bypass grid snap\n"
            "Drag a track header's right edge  Widen it (EQ, then compressor)\n"
            "Right-click empty timeline  Add a track\n"
            "Drag a clip to another lane  Move it to that track\n"
            "Pencil tool  Draw MIDI regions (coming soon)\n"
            "Double-click a plugin slot  Open its editor\n"));
        setContentOwned (&text, false);
        setResizable (true, true);
        centreWithSize (460, 520);
        setVisible (true);
    }
    void closeButtonPressed() override { setVisible (false); }
private:
    juce::TextEditor text;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ShortcutsHelpWindow)
};

class VstLocationsComponent : public juce::Component,
                              public juce::ListBoxModel,
                              public juce::Button::Listener
{
public:
    VstLocationsComponent()
    {
        paths = loadPaths();
        listBox.setModel (this);
        listBox.setRowHeight (24);
        addAndMakeVisible (listBox);
        addButton.setButtonText ("Add...");
        addButton.addListener (this);
        addAndMakeVisible (addButton);
        removeButton.setButtonText ("Remove");
        removeButton.addListener (this);
        addAndMakeVisible (removeButton);
        hint.setText ("Folders scanned for VST3 plugins. Close this window to scan new folders.", juce::dontSendNotification);
        hint.setColour (juce::Label::textColourId, juce::Colours::grey);
        addAndMakeVisible (hint);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (8);
        hint.setBounds (area.removeFromTop (20));
        auto buttons = area.removeFromBottom (32);
        addButton.setBounds (buttons.removeFromLeft (90));
        buttons.removeFromLeft (8);
        removeButton.setBounds (buttons.removeFromLeft (90));
        listBox.setBounds (area);
    }

    int getNumRows() override { return paths.size(); }
    void paintListBoxItem (int row, juce::Graphics& g, int w, int h, bool selected) override
    {
        if (selected)
            g.fillAll (juce::Colour (0xff2a5a8a));
        g.setColour (juce::Colours::white);
        g.setFont (13.0f);
        g.drawText (paths[row], 6, 0, w - 12, h, juce::Justification::centredLeft, true);
    }

    void buttonClicked (juce::Button* b) override
    {
        if (b == &addButton)
        {
            auto chooser = std::make_shared<juce::FileChooser> ("Add VST folder",
                juce::File::getSpecialLocation (juce::File::userHomeDirectory));
            chooser->launchAsync (juce::FileBrowserComponent::canSelectDirectories,
                [this, chooser] (const juce::FileChooser& fc)
                {
                    juce::File dir = fc.getResult();
                    if (dir == juce::File()) return;
                    juce::String p = dir.getFullPathName();
                    if (! paths.contains (p))
                    {
                        paths.add (p);
                        savePaths();
                        listBox.updateContent();
                    }
                });
        }
        else if (b == &removeButton)
        {
            int row = listBox.getSelectedRow();
            if (row >= 0 && row < paths.size())
            {
                paths.remove (row);
                savePaths();
                listBox.updateContent();
            }
        }
    }

    static juce::StringArray loadPaths()
    {
        juce::StringArray loaded;
        juce::String saved = getSettings().getValue ("vstSearchPaths");
        if (saved.isNotEmpty())
            loaded = juce::StringArray::fromTokens (saved, ";", "");
        if (loaded.isEmpty())
            loaded.add (defaultVstPath());
        return loaded;
    }

    static juce::String defaultVstPath()
    {
    #if JUCE_WINDOWS
        return "C:\\Program Files\\Common Files\\VST3";
    #else
        return juce::File::getSpecialLocation (juce::File::userHomeDirectory).getChildFile (".vst3").getFullPathName();
    #endif
    }

private:
    static juce::PropertiesFile& getSettings() { return getSimpleDAWSettings(); }

    void savePaths()
    {
        getSettings().setValue ("vstSearchPaths", paths.joinIntoString (";"));
        getSettings().saveIfNeeded();
    }

    juce::StringArray paths;
    juce::ListBox listBox;
    juce::TextButton addButton, removeButton;
    juce::Label hint;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (VstLocationsComponent)
};

class VstLocationsWindow : public juce::DocumentWindow
{
public:
    VstLocationsWindow()
        : DocumentWindow ("VST Locations", juce::Colour (0xff232629), DocumentWindow::allButtons)
    {
        setContentOwned (new VstLocationsComponent(), true);
        setResizable (true, true);
        centreWithSize (520, 320);
        setVisible (true);
    }
    void setOnClose (std::function<void()> cb) { onClose = std::move (cb); }
    void closeButtonPressed() override
    {
        setVisible (false);
        if (onClose != nullptr) onClose();
    }

private:
    std::function<void()> onClose;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (VstLocationsWindow)
};

// Searchable plugin window (opened by a mixer's Inserts + button).
// Lists the scanned VST3 effects (instruments are not inserts in v1).
// Double-click a plugin to add it to the track. Scan VSTs rescans the
// VST Locations folders (default: the standard VST3 folder).
class PluginSearchComponent : public juce::Component,
                              public juce::ListBoxModel,
                              public juce::TextEditor::Listener,
                              public juce::Button::Listener
{
public:
    PluginSearchComponent (juce::KnownPluginList& list,
                           std::function<void (const juce::PluginDescription&)> onChosen,
                           std::function<void()> onScan)
        : knownList (list), onPluginChosen (std::move (onChosen)), onRequestScan (std::move (onScan))
    {
        searchBox.setTextToShowWhenEmpty ("Search plugins...", juce::Colours::grey);
        searchBox.addListener (this);
        addAndMakeVisible (searchBox);
        scanButton.setButtonText ("Scan VSTs");
        scanButton.addListener (this);
        addAndMakeVisible (scanButton);
        statusLabel.setColour (juce::Label::textColourId, juce::Colours::grey);
        addAndMakeVisible (statusLabel);
        pluginList.setModel (this);
        pluginList.setRowHeight (22);
        addAndMakeVisible (pluginList);
        refreshList();
    }
    void setScanState (bool scanning, const juce::String& status)
    {
        isScanning = scanning;
        statusLabel.setText (status, juce::dontSendNotification);
        scanButton.setEnabled (! scanning);
        if (! scanning) refreshList();
    }
    void refreshList()
    {
        if (isScanning) return;
        filtered.clear();
        const juce::String query = searchBox.getText().trim().toLowerCase();
        // Locked copy: the scan thread reallocates the live list, so never
        // read it through the deprecated unlocked getType().
        const auto types = knownList.getTypes();
        for (auto& desc : types)
        {
            if (desc.isInstrument) continue; // inserts are effects only
            if (query.isNotEmpty() && ! desc.name.toLowerCase().contains (query)) continue;
            filtered.push_back (desc);
        }
        if (filtered.empty() && types.isEmpty())
            statusLabel.setText ("No plugins found yet - press Scan VSTs.", juce::dontSendNotification);
        else if (filtered.empty())
            statusLabel.setText ("No plugins match that search.", juce::dontSendNotification);
        else
            statusLabel.setText (juce::String (filtered.size()) + " plugins", juce::dontSendNotification);
        pluginList.updateContent();
        pluginList.repaint();
    }
    int getNumRows() override { return (int) filtered.size(); }
    void paintListBoxItem (int row, juce::Graphics& g, int w, int h, bool selected) override
    {
        if (row < 0 || row >= (int) filtered.size()) return;
        if (selected) g.fillAll (juce::Colour (0xff2a5a8a));
        g.setColour (juce::Colours::white);
        g.setFont (13.0f);
        g.drawText (filtered[(size_t) row].name, 8, 0, w - 16, h, juce::Justification::centredLeft, true);
    }
    void listBoxItemDoubleClicked (int row, const juce::MouseEvent&) override
    {
        if (row < 0 || row >= (int) filtered.size()) return;
        if (onPluginChosen != nullptr) onPluginChosen (filtered[(size_t) row]);
    }
    void textEditorTextChanged (juce::TextEditor&) override { refreshList(); }
    void buttonClicked (juce::Button* b) override
    {
        if (b == &scanButton && onRequestScan != nullptr) onRequestScan();
    }
    void resized() override
    {
        auto area = getLocalBounds().reduced (8);
        auto top = area.removeFromTop (28);
        searchBox.setBounds (top.removeFromLeft (top.getWidth() - 100));
        scanButton.setBounds (top.removeFromLeft (92).reduced (2, 0));
        statusLabel.setBounds (area.removeFromTop (20));
        pluginList.setBounds (area);
    }
private:
    juce::KnownPluginList& knownList;
    std::function<void (const juce::PluginDescription&)> onPluginChosen;
    std::function<void()> onRequestScan;
    juce::TextEditor searchBox;
    juce::TextButton scanButton;
    juce::Label statusLabel;
    juce::ListBox pluginList;
    std::vector<juce::PluginDescription> filtered;
    bool isScanning = false;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (PluginSearchComponent)
};

class PluginSearchWindow : public juce::DocumentWindow
{
public:
    PluginSearchWindow (juce::KnownPluginList& list,
                        std::function<void (int, const juce::PluginDescription&)> onChosen,
                        std::function<void()> onScan)
        : DocumentWindow ("Add Plugin", juce::Colour (0xff232629), DocumentWindow::allButtons),
          onPluginChosen (std::move (onChosen))
    {
        content = new PluginSearchComponent (list,
            [this] (const juce::PluginDescription& d)
            {
                if (onPluginChosen != nullptr) onPluginChosen (targetTrack, d);
            }, std::move (onScan));
        setContentOwned (content, true);
        setResizable (true, true);
        centreWithSize (420, 320);
        setVisible (true);
    }
    void setTargetTrack (int ti) { targetTrack = ti; }
    void setScanState (bool scanning, const juce::String& status) { if (content != nullptr) content->setScanState (scanning, status); }
    void refreshList() { if (content != nullptr) content->refreshList(); }
    void closeButtonPressed() override { setVisible (false); }
private:
    PluginSearchComponent* content = nullptr;
    std::function<void (int, const juce::PluginDescription&)> onPluginChosen;
    int targetTrack = -1;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (PluginSearchWindow)
};

// One plugin editor window. Closing it hides it; the plugin keeps running
// and reopening it brings the same window back.
class PluginEditorWindow : public juce::DocumentWindow
{
public:
    PluginEditorWindow (const juce::String& name, juce::AudioProcessorEditor* editor)
        : DocumentWindow (name, juce::Colour (0xff232629), juce::DocumentWindow::closeButton)
    {
        setContentOwned (editor, true);
        setResizable (true, true);
        centreWithSize (editor->getWidth(), editor->getHeight());
        setVisible (true);
    }
    void closeButtonPressed() override { setVisible (false); }
private:
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (PluginEditorWindow)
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
    std::function<void (int)> onOpenInsert;
    std::function<void (int)> onRemoveInsert;
    std::function<void (int)> onToggleInsertBypass;

    struct SlotRow : public juce::Component
    {
        SlotRow (const juce::String& name, bool bypassed, bool missing)
        {
            nameButton.setButtonText (name.isEmpty() ? "?" : name + (missing ? " (missing)" : ""));
            nameButton.setColour (juce::TextButton::buttonColourId, juce::Colours::transparentBlack);
            nameButton.setColour (juce::TextButton::textColourOffId, bypassed ? juce::Colours::grey : juce::Colours::white);
            addAndMakeVisible (nameButton);
            bypassButton.setButtonText ("B");
            bypassButton.setClickingTogglesState (true);
            bypassButton.setToggleState (bypassed, juce::dontSendNotification);
            bypassButton.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xff3d7ab8));
            addAndMakeVisible (bypassButton);
            removeButton.setButtonText ("x");
            addAndMakeVisible (removeButton);
        }
        void resized() override
        {
            auto area = getLocalBounds();
            removeButton.setBounds (area.removeFromRight (14).reduced (1));
            bypassButton.setBounds (area.removeFromRight (18).reduced (1));
            nameButton.setBounds (area);
        }
        juce::TextButton nameButton, bypassButton, removeButton;
    };

    void setInserts (const Track::InsertList& inserts)
    {
        slotRows.clear();
        for (size_t i = 0; i < inserts.size() && i < 4; ++i)
        {
            auto row = std::make_unique<SlotRow> (inserts[i].desc.name, inserts[i].bypassed, inserts[i].instance == nullptr);
            row->nameButton.addListener (this);
            row->bypassButton.addListener (this);
            row->removeButton.addListener (this);
            addAndMakeVisible (row.get());
            slotRows.push_back (std::move (row));
        }
        resized();
    }

    MixerStripComponent (TrackState& s, GlobalState& g, bool isMain)
        : state (&s), global (&g), main (isMain),
          meter (isMain ? g.masterPeak : s.trackPeak)
    {
        insertsLabel.setText ("Inserts", juce::dontSendNotification);
        insertsLabel.setFont (10.0f);
        addButton.setButtonText ("+");
        addButton.addListener (this);
        if (! main) { addAndMakeVisible (insertsLabel); addAndMakeVisible (addButton); }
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
        if (! main)
        {
            auto insRow = area.removeFromTop (20);
            insertsLabel.setBounds (insRow.removeFromLeft (52));
            addButton.setBounds (insRow.removeFromLeft (24).reduced (1));
            for (auto& row : slotRows)
                row->setBounds (area.removeFromTop (16));
        }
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
        else
        {
            for (size_t i = 0; i < slotRows.size(); ++i)
            {
                if (b == &slotRows[i]->nameButton && onOpenInsert != nullptr) { onOpenInsert ((int) i); return; }
                if (b == &slotRows[i]->bypassButton && onToggleInsertBypass != nullptr) { onToggleInsertBypass ((int) i); return; }
                if (b == &slotRows[i]->removeButton && onRemoveInsert != nullptr) { onRemoveInsert ((int) i); return; }
            }
        }
    }

    void sliderValueChanged (juce::Slider* s) override
    {
        if (s != &fader) return;
        double v = s->getValue();
        if (v < 3.0) { v = 0.0; s->setValue (0.0, juce::dontSendNotification); }
        const float fv = (float) (v / 100.0);
        if (main) global->masterVolume.store (fv);
        else if (state != nullptr) state->volume.store (fv);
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
    std::vector<std::unique_ptr<SlotRow>> slotRows;
    juce::Slider fader;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MixerStripComponent)
};

//==============================================================================
// Mixer: one channel strip per track, in track order, plus the separated Main.
class MixerComponent : public juce::Component
{
public:
    // Plugin callbacks into MainComponent (track index, slot index).
    std::function<void (int, const juce::PluginDescription&)> onPluginChosen;
    std::function<void (int, int)> onOpenPluginEditor;
    std::function<void (int, int)> onRemovePlugin;
    std::function<void (int, int)> onTogglePluginBypass;
    std::function<void()> onRequestPluginScan;
    juce::KnownPluginList* knownList = nullptr;

    MixerComponent (std::vector<std::shared_ptr<Track>>& t, GlobalState& g)
        : tracks (t), global (g)
    {
    }

    void rebuild()
    {
        strips.clear();
        for (size_t ti = 0; ti < tracks.size(); ++ti)
        {
            auto& t = tracks[ti];
            auto strip = std::make_unique<MixerStripComponent> (t->state, global, false);
            strip->setNameText (t->name);
            strip->onAddPlugin = [this, ti] { openPluginSearch ((int) ti); };
            if (auto ins = t->loadInserts()) strip->setInserts (*ins);
            strip->onOpenInsert = [this, ti] (int slot) { if (onOpenPluginEditor != nullptr) onOpenPluginEditor ((int) ti, slot); };
            strip->onRemoveInsert = [this, ti] (int slot) { if (onRemovePlugin != nullptr) onRemovePlugin ((int) ti, slot); };
            strip->onToggleInsertBypass = [this, ti] (int slot) { if (onTogglePluginBypass != nullptr) onTogglePluginBypass ((int) ti, slot); };
            addAndMakeVisible (strip.get());
            strips.push_back (std::move (strip));
        }
        TrackState& mainState = tracks.empty() ? dummyState : tracks[0]->state;
        mainStrip = std::make_unique<MixerStripComponent> (mainState, global, true);
        mainStrip->setNameText ("Main");
        addAndMakeVisible (mainStrip.get());
        resized();
        repaint();
    }

    void refreshPluginSearch() { if (pluginWindow != nullptr) pluginWindow->refreshList(); }
    void setPluginScanStatus (bool scanning, const juce::String& text)
    {
        scanRunning = scanning;
        if (pluginWindow != nullptr) pluginWindow->setScanState (scanning, text);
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

    void openPluginSearch (int trackIndex)
    {
        if (knownList == nullptr) return;
        if (pluginWindow == nullptr)
            pluginWindow = std::make_unique<PluginSearchWindow> (*knownList,
                [this] (int ti, const juce::PluginDescription& d)
                {
                    if (onPluginChosen != nullptr) onPluginChosen (ti, d);
                },
                [this] { if (onRequestPluginScan != nullptr) onRequestPluginScan(); });
        pluginWindow->setTargetTrack (trackIndex);
        // A picker opened mid-scan is born knowing a scan runs, so its list
        // build does not race the scan thread (Fix 3).
        pluginWindow->setScanState (scanRunning, scanRunning ? "Scanning VST folders..." : "");
        pluginWindow->setVisible (true);
        pluginWindow->toFront (true);
    }

private:
    std::vector<std::shared_ptr<Track>>& tracks;
    GlobalState& global;
    std::vector<std::unique_ptr<MixerStripComponent>> strips;
    std::unique_ptr<MixerStripComponent> mainStrip;
    std::unique_ptr<PluginSearchWindow> pluginWindow;
    bool scanRunning = false;
    TrackState dummyState;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MixerComponent)
};

//==============================================================================
// Browser panel (right side): FX / piano / folder tabs. No Home tab.
// FX = imported plugins later, piano = VST instruments later,
// folder = drum kits and imported samples later. All pages blank for now.
// Side browser panel: FX lists scanned VST3 effects, Piano lists scanned
// VST3 instruments, Folder stays a placeholder for drum kits and samples.
// Double-click an FX entry to add it to the selected track.
class BrowserComponent : public juce::Component, public juce::Button::Listener, public juce::ListBoxModel
{
public:
    BrowserComponent()
    {
        addTab (fxButton, "FX");
        addTab (pianoButton, "Piano");
        addTab (folderButton, "Folder");
        fxButton.setToggleState (true, juce::dontSendNotification);
        statusLabel.setJustificationType (juce::Justification::centredLeft);
        statusLabel.setColour (juce::Label::textColourId, juce::Colours::grey);
        addAndMakeVisible (statusLabel);
        pluginList.setModel (this);
        pluginList.setRowHeight (22);
        addAndMakeVisible (pluginList);
        updatePage();
    }
    void setKnownList (juce::KnownPluginList* l) { knownList = l; refreshLists(); }
    void setOnAddPlugin (std::function<void (const juce::PluginDescription&)> cb) { onAddPlugin = std::move (cb); }
    void setScanState (bool scanning, const juce::String& status)
    {
        isScanning = scanning;
        if (! scanning) refreshLists();
        else pluginList.updateContent();
        // Set the status AFTER the refresh: refreshLists writes its own
        // status text ("No effects found", "3 effects"), which used to
        // erase the crash message before Bryce ever saw it (v3.0.1 bug).
        statusLabel.setText (status, juce::dontSendNotification);
    }
    void refreshLists()
    {
        if (isScanning) return;
        shown.clear();
        if (currentTab == 2)
        {
            statusLabel.setText ("Folder - drum kits and imported samples will appear here.", juce::dontSendNotification);
        }
        else if (knownList == nullptr)
        {
            statusLabel.setText ("No plugins scanned yet.", juce::dontSendNotification);
        }
        else
        {
            const bool wantInstruments = (currentTab == 1);
            // v3.2.1 fix 3: locked copy — the scan thread reallocates the
            // live list, so never read it through the deprecated unlocked
            // getType(), same as PluginSearchComponent::refreshList.
            const auto types = knownList->getTypes();
            for (auto& desc : types)
            {
                if (desc.isInstrument != wantInstruments) continue;
                shown.push_back (desc);
            }
            if (shown.empty())
            {
                statusLabel.setText (wantInstruments
                    ? "No instruments found - add a folder in Options > VST Locations."
                    : "No effects found - add a folder in Options > VST Locations.", juce::dontSendNotification);
            }
            else
            {
                statusLabel.setText (juce::String ((int) shown.size()) + (wantInstruments ? " instruments" : " effects"), juce::dontSendNotification);
            }
        }
        pluginList.updateContent();
        pluginList.repaint();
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
        statusLabel.setBounds (area.removeFromTop (20).reduced (6, 0));
        pluginList.setBounds (area);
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
    int getNumRows() override { return (int) shown.size(); }
    void paintListBoxItem (int row, juce::Graphics& g, int w, int h, bool selected) override
    {
        if (row < 0 || row >= (int) shown.size()) return;
        if (selected) g.fillAll (juce::Colour (0xff2a5a8a));
        g.setColour (juce::Colours::white);
        g.setFont (13.0f);
        g.drawText (shown[(size_t) row].name, 8, 0, w - 16, h, juce::Justification::centredLeft, true);
    }
    void listBoxItemDoubleClicked (int row, const juce::MouseEvent&) override
    {
        if (row < 0 || row >= (int) shown.size()) return;
        if (currentTab == 1)
        {
            juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::InfoIcon, "Instruments",
                "Instrument tracks arrive in a later version.");
            return;
        }
        if (currentTab == 0 && onAddPlugin != nullptr) onAddPlugin (shown[(size_t) row]);
    }
private:
    void addTab (juce::TextButton& b, const juce::String& text)
    {
        b.setButtonText (text);
        b.setClickingTogglesState (true);
        b.addListener (this);
        addAndMakeVisible (b);
    }
    void updatePage() { refreshLists(); }
    int currentTab = 0;
    juce::TextButton fxButton, pianoButton, folderButton;
    juce::Label statusLabel;
    juce::ListBox pluginList;
    juce::KnownPluginList* knownList = nullptr;
    std::function<void (const juce::PluginDescription&)> onAddPlugin;
    std::vector<juce::PluginDescription> shown;
    bool isScanning = false;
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
    std::function<void (int, int)> onReorderTrack;
    std::function<void (int, juce::Point<int>)> onTrackMenu;

    // Drag bar on the header's right edge: drag left/right to widen the
    // track headers (adaptive header: EQ, then compressor, appear).
    struct HeaderResizeBar : public juce::Component
    {
        std::function<void()> onDragStart;
        std::function<void (int)> onDragDelta; // pixels dragged since mouseDown
        std::function<void()> onDragEnd;
        void paint (juce::Graphics& g) override
        {
            g.fillAll (juce::Colour (0xff2e3238));
            g.setColour (juce::Colour (0xff454a51));
            g.fillRect (2, 0, 2, getHeight());
        }
        void mouseEnter (const juce::MouseEvent&) override
        {
            setMouseCursor (juce::MouseCursor::LeftRightResizeCursor);
        }
        void mouseDown (const juce::MouseEvent& e) override
        {
            dragStartX = e.getScreenX();
            if (onDragStart != nullptr) onDragStart();
        }
        void mouseDrag (const juce::MouseEvent& e) override
        {
            if (onDragDelta != nullptr) onDragDelta (e.getScreenX() - dragStartX);
        }
        void mouseUp (const juce::MouseEvent&) override
        {
            if (onDragEnd != nullptr) onDragEnd();
        }
    private:
        int dragStartX = 0;
    };

    TracksAreaComponent (TimelineComponent& tl, std::vector<std::shared_ptr<Track>>& t)
        : timeline (tl), tracks (t)
    {
        addButton.setButtonText ("+");
        addButton.addListener (this);
        addAndMakeVisible (addButton);
        timelineViewport.setViewedComponent (&timeline, false);
        timelineViewport.setScrollBarsShown (false, true); // horizontal timeline scrolling
        addAndMakeVisible (timelineViewport);
        headerWidth = juce::jlimit (160, 520, getSimpleDAWSettings().getIntValue ("headerWidth", 240));
        headerResizeBar.onDragStart = [this] { dragStartHeaderWidth = headerWidth; };
        headerResizeBar.onDragDelta = [this] (int d)
        {
            headerWidth = juce::jlimit (160, 520, dragStartHeaderWidth + d);
            resized();
        };
        headerResizeBar.onDragEnd = [this]
        {
            getSimpleDAWSettings().setValue ("headerWidth", headerWidth);
            getSimpleDAWSettings().saveIfNeeded();
        };
        addAndMakeVisible (headerResizeBar);
    }

    void rebuildStrips()
    {
        strips.clear();
        for (int i = 0; i < (int) tracks.size(); ++i)
        {
            auto strip = std::make_unique<TrackStripComponent> (tracks[(size_t) i]->state);
            strip->setNameText (tracks[(size_t) i]->name);
            strip->onSelect = [this, i] { if (onSelectTrack != nullptr) onSelectTrack (i); };
            strip->trackIndex = i;
            strip->onReorderTo = [this, i] (int to) { if (onReorderTrack != nullptr) onReorderTrack (i, to); };
            strip->onTrackIndexAtY = [this] (int y) { return trackIndexAtY (y); };
            strip->onTrackMenu = [this, i] (juce::Point<int> p) { if (onTrackMenu != nullptr) onTrackMenu (i, p); };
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
    void renameTrack (int index)
    {
        if (index >= 0 && index < (int) strips.size()) strips[(size_t) index]->startRename();
    }
    int trackIndexAtY (int y) const
    {
        const int headerH = TimelineComponent::kLoopBarH + TimelineComponent::kRulerH;
        if (y < headerH) return -1;
        int yy = y - headerH;
        for (int i = 0; i < (int) tracks.size(); ++i)
        {
            const int lh = timeline.laneHeight (i);
            if (yy < lh) return i;
            yy -= lh;
        }
        return (int) tracks.size() - 1;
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
        auto left = area.removeFromLeft (headerWidth);
        addButton.setBounds (left.removeFromTop (TimelineComponent::kLoopBarH + TimelineComponent::kRulerH).reduced (2));
        for (int i = 0; i < (int) strips.size(); ++i)
            strips[(size_t) i]->setBounds (left.removeFromTop (timeline.laneHeight (i)));
        timelineViewport.setBounds (area);
        timeline.setSize (juce::jmax (timelineViewport.getWidth(), timeline.getWidth()),
                          getHeight());
        timeline.updateSize();
        headerResizeBar.setBounds (headerWidth - 3, 0, 6, getHeight());
        // Strips are created after the bar, so they sit above it — bring
        // the bar back to the front, or the drag never reaches it.
        headerResizeBar.toFront (false);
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
    HeaderResizeBar headerResizeBar;
    int headerWidth = 240;
    int dragStartHeaderWidth = 240;
    std::vector<std::unique_ptr<TrackStripComponent>> strips;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (TracksAreaComponent)
};

//==============================================================================
class MainComponent : public juce::Component,
                      public juce::Button::Listener,
                      public juce::ComboBox::Listener,
                      public juce::MenuBarModel,
                      public juce::Timer
{
public:
    // Thin drag bar: horizontal (drag up/down to resize the mixer) or
    // vertical (drag left/right to resize the browser panel).
    struct DragResizeBar : public juce::Component
    {
        bool vertical = false; // false = horizontal bar, resizes height
        std::function<void()> onDragStart;
        std::function<void (int)> onDragDelta; // pixels dragged since mouseDown
        std::function<void()> onDragEnd;
        void paint (juce::Graphics& g) override
        {
            g.fillAll (juce::Colour (0xff2e3238));
            g.setColour (juce::Colour (0xff454a51));
            if (vertical) g.fillRect (2, 0, 2, getHeight());
            else g.fillRect (0, 2, getWidth(), 2);
        }
        void mouseEnter (const juce::MouseEvent&) override
        {
            setMouseCursor (vertical ? juce::MouseCursor::LeftRightResizeCursor
                                     : juce::MouseCursor::UpDownResizeCursor);
        }
        void mouseDown (const juce::MouseEvent& e) override
        {
            dragStartX = e.getScreenX();
            dragStartY = e.getScreenY();
            if (onDragStart != nullptr) onDragStart();
        }
        void mouseDrag (const juce::MouseEvent& e) override
        {
            if (onDragDelta != nullptr)
                onDragDelta (vertical ? (e.getScreenX() - dragStartX) : (e.getScreenY() - dragStartY));
        }
        void mouseUp (const juce::MouseEvent&) override
        {
            if (onDragEnd != nullptr) onDragEnd();
        }
    private:
        int dragStartX = 0, dragStartY = 0;
    };

    MainComponent (juce::AudioDeviceManager& dm) : deviceManager (dm), timeline (clipPlayer, tracks, globalState),
                      tracksArea (timeline, tracks),
                      transport (clipPlayer, globalState, [this] { toggleBrowser(); }, [this] { toggleMixer(); }),
                      mixer (tracks, globalState)
    {
        clipPlayer.publishTracks (tracks);
        clipPlayer.setGlobalState (&globalState);
        selectButton.setClickingTogglesState (true);
        razorButton.setClickingTogglesState (true);
        pencilButton.setClickingTogglesState (true);
        selectButton.setToggleState (true, juce::dontSendNotification);
        selectButton.addListener (this);
        razorButton.addListener (this);
        pencilButton.addListener (this);
        addAndMakeVisible (selectButton);
        addAndMakeVisible (razorButton);
        addAndMakeVisible (pencilButton);
        deleteButton.setButtonText ("Delete");
        deleteButton.addListener (this);
        addAndMakeVisible (deleteButton);
        addTrackButton.setButtonText ("+");
        addTrackButton.addListener (this);
        addAndMakeVisible (addTrackButton);
        snapToggle.setButtonText ("Snap");
        snapToggle.setClickingTogglesState (true);
        snapToggle.setToggleState (true, juce::dontSendNotification);
        snapToggle.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xff4a90d9));
        snapToggle.addListener (this);
        addAndMakeVisible (snapToggle);
        followButton.setButtonText ("Follow");
        followButton.setClickingTogglesState (true);
        followButton.setToggleState (true, juce::dontSendNotification);
        followButton.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xff4a90d9));
        followButton.addListener (this);
        addAndMakeVisible (followButton);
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
        tracksArea.onReorderTrack = [this] (int from, int to) { moveTrack (from, to); };
        tracksArea.onTrackMenu = [this] (int i, juce::Point<int> p) { showTrackMenu (i, p); };
        timeline.setOnAddTrack ([this] { addTrack(); });
        timeline.setOnZoomChanged ([this] (double v) { transport.setZoomValue (v); });
        transport.setOnZoomChanged ([this] (double v) { timeline.setPixelsPerSecond (v); });
        tracksViewport.setViewedComponent (&tracksArea, false);
        tracksViewport.setScrollBarsShown (true, false); // vertical scrolling
        addAndMakeVisible (tracksViewport);
        addAndMakeVisible (mixer);
        addAndMakeVisible (transport);
        addAndMakeVisible (browser);
        browser.setVisible (false);
        mixerHeight = juce::jlimit (120, 420, getSimpleDAWSettings().getIntValue ("mixerHeight", 210));
        browserWidth = juce::jlimit (160, 420, getSimpleDAWSettings().getIntValue ("browserWidth", 220));
        mixerResizeBar.vertical = false;
        mixerResizeBar.onDragStart = [this] { dragStartSize = mixerHeight; };
        mixerResizeBar.onDragDelta = [this] (int d) { mixerHeight = juce::jlimit (120, 420, dragStartSize - d); resized(); };
        mixerResizeBar.onDragEnd = [this] { getSimpleDAWSettings().setValue ("mixerHeight", mixerHeight); getSimpleDAWSettings().saveIfNeeded(); };
        addAndMakeVisible (mixerResizeBar);
        browserResizeBar.vertical = true;
        browserResizeBar.onDragStart = [this] { dragStartSize = browserWidth; };
        browserResizeBar.onDragDelta = [this] (int d) { browserWidth = juce::jlimit (160, 420, dragStartSize - d); resized(); };
        browserResizeBar.onDragEnd = [this] { getSimpleDAWSettings().setValue ("browserWidth", browserWidth); getSimpleDAWSettings().saveIfNeeded(); };
        addAndMakeVisible (browserResizeBar);
        addTrack(); // Track 1
        setWantsKeyboardFocus (true);
        sourcePlayer.setSource (&clipPlayer);
        deviceManager.addAudioCallback (&sourcePlayer);
        formatManager.addDefaultFormats();
        loadKnownPlugins();
        timeline.onCreatePluginInstance = [this] (const juce::PluginDescription& d, const juce::String& st)
            { return createPluginInstance (d, st); };
        timeline.onRetirePluginInstance = [this] (std::shared_ptr<juce::AudioPluginInstance> p)
            { retirePluginInstance (std::move (p)); };
        mixer.onPluginChosen = [this] (int ti, const juce::PluginDescription& d) { addPluginToTrack (ti, d); };
        mixer.onOpenPluginEditor = [this] (int ti, int slot) { openPluginEditor (ti, slot); };
        mixer.onRemovePlugin = [this] (int ti, int slot) { removePluginFromTrack (ti, slot); };
        mixer.onTogglePluginBypass = [this] (int ti, int slot) { togglePluginBypass (ti, slot); };
        mixer.onRequestPluginScan = [this] { startPluginScan(); };
        mixer.knownList = &knownPlugins;
        browser.setKnownList (&knownPlugins);
        browser.setOnAddPlugin ([this] (const juce::PluginDescription& d) { addPluginToTrack (selectedTrack, d); });
        // If the last scan crashed mid-flight, the dead-man's-pedal file
        // still names the culprit (non-empty): skip the automatic scan this
        // launch so the app opens clean. The Scan VSTs button still works,
        // and the scanner blacklists the crashed plugin from the pedal file.
        // A clean scan leaves the pedal file empty (0 bytes), so size > 0 is
        // the crash signal, not mere existence.
        juce::File pedalAtStartup = getSimpleDAWSettings().getFile().getSiblingFile ("VstScanCrash.txt");
        if (pedalAtStartup.existsAsFile() && pedalAtStartup.getSize() > 0)
        {
            // Last line of the pedal file = the plugin being scanned when
            // the app died. Name it, so the bad plugin is visible in the
            // browser instead of hidden in AppData.
            juce::StringArray pedalLines;
            pedalAtStartup.readLines (pedalLines);
            pedalLines.removeEmptyStrings();
            juce::String culprit = pedalLines.isEmpty() ? juce::String()
                : juce::File (pedalLines[pedalLines.size() - 1]).getFileName();
            juce::String crashMsg = culprit.isNotEmpty()
                ? "Last VST scan crashed on " + culprit + " - skipped. Press Scan VSTs to retry."
                : "Last VST scan crashed - auto-scan off. Press Scan VSTs to retry.";
            browser.setScanState (false, crashMsg);
            mixer.setPluginScanStatus (false, "Last VST scan crashed - auto-scan off.");
        }
        else
        {
            startPluginScan(); // scan the VST locations at startup, in the background
        }
        lastSavedFingerprint = buildProjectFingerprint();
        startTimerHz (30);
        setSize (1200, 780); // LAST: setContentOwned resizes the window to fit this component
    }

    ~MainComponent() override
    {
        stopTimer();
        pluginScanCancel.store (true);
        if (pluginScanThread != nullptr && pluginScanThread->joinable())
            pluginScanThread->join();
        deviceManager.removeAudioCallback (&sourcePlayer);
        sourcePlayer.setSource (nullptr);
        saveKnownPlugins();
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
        timeline.setSelectedTrack (index);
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

    void duplicateSelectedTrack()
    {
        if (selectedTrack < 0 || selectedTrack >= (int) tracks.size()) return;
        auto& src = *tracks[(size_t) selectedTrack];
        auto track = std::make_shared<Track>();
        juce::String base = src.name + " copy";
        juce::String name = base;
        for (int n = 2; ; ++n)
        {
            bool taken = false;
            for (auto& t : tracks) if (t->name == name) { taken = true; break; }
            if (! taken) break;
            name = base + " " + juce::String (n);
        }
        track->name = name;
        track->state.volume.store (src.state.volume.load());
        track->state.pan.store (src.state.pan.load());
        track->state.muted.store (src.state.muted.load());
        track->state.solo.store (src.state.solo.load());
        track->state.eqLowDb.store (src.state.eqLowDb.load());
        track->state.eqMidDb.store (src.state.eqMidDb.load());
        track->state.eqHighDb.store (src.state.eqHighDb.load());
        track->state.compGainDb.store (src.state.compGainDb.load());
        track->state.compReduction.store (src.state.compReduction.load());
        timeline.beginEdit();
        for (auto& c : *src.loadClips())
        {
            auto nc = std::make_shared<Clip>();
            nc->id = timeline.allocateClipId();
            nc->name = c->name;
            nc->colour = c->colour;
            nc->sampleRate = c->sampleRate;
            nc->buffer.makeCopyOf (c->buffer);
            nc->startSample.store (c->startSample.load());
            nc->fadeInSec.store (c->fadeInSec.load());
            nc->fadeOutSec.store (c->fadeOutSec.load());
            nc->buildPeaks();
            track->modifyClips ([&] (auto& list) { list.push_back (nc); });
        }
        if (auto ins = src.loadInserts())
        {
            for (auto& slot : *ins)
            {
                juce::String stateBase64;
                if (slot.instance != nullptr)
                {
                    juce::MemoryBlock state;
                    slot.instance->getStateInformation (state);
                    if (state.getSize() > 0)
                        stateBase64 = juce::Base64::toBase64 (state.getData(), (int) state.getSize());
                }
                auto instance = createPluginInstance (slot.desc, stateBase64);
                if (instance == nullptr) continue;
                InsertSlot ns;
                ns.instance = instance;
                ns.desc = slot.desc;
                ns.bypassed = slot.bypassed;
                track->modifyInserts ([&] (auto& list) { list.push_back (std::move (ns)); });
            }
        }
        tracks.push_back (track);
        timeline.commitEdit();
        clipPlayer.publishTracks (tracks);
        tracksArea.rebuildStrips();
        mixer.rebuild();
        selectTrack ((int) tracks.size() - 1);
        resized();
    }

    void moveTrack (int from, int to)
    {
        if (from == to || from < 0 || to < 0 || from >= (int) tracks.size() || to >= (int) tracks.size()) return;
        timeline.beginEdit();
        auto t = tracks[(size_t) from];
        tracks.erase (tracks.begin() + from);
        tracks.insert (tracks.begin() + to, std::move (t));
        timeline.commitEdit();
        clipPlayer.publishTracks (tracks);
        tracksArea.rebuildStrips();
        mixer.rebuild();
        selectTrack (to);
        resized();
    }

    void showTrackMenu (int trackIndex, juce::Point<int> screenPos)
    {
        if (trackIndex < 0 || trackIndex >= (int) tracks.size()) return;
        selectTrack (trackIndex);
        juce::PopupMenu menu;
        menu.addItem (1, "Duplicate track");
        menu.addItem (2, "Rename track");
        menu.addItem (3, "Delete track");
        menu.showMenuAsync (juce::PopupMenu::Options().withTargetScreenArea (juce::Rectangle<int> (screenPos.x, screenPos.y, 1, 1)),
            [this, trackIndex] (int result)
            {
                if (result == 1) duplicateSelectedTrack();
                else if (result == 2) tracksArea.renameTrack (trackIndex);
                else if (result == 3) deleteSelectedTrack();
            });
    }

    void deleteSelectedTrack()
    {
        if (selectedTrack < 0 || selectedTrack >= (int) tracks.size()) return;
        timeline.pushUndo();
        // Retire the doomed track's VST instances BEFORE the erase, so the
        // audio thread never destroys them mid-callback (same retire rule
        // restore() follows). Drop their editor windows too.
        auto& doomed = *tracks[(size_t) selectedTrack];
        if (auto doomedIns = doomed.loadInserts())
        {
            for (auto& slot : *doomedIns)
            {
                if (slot.instance == nullptr) continue;
                retirePluginInstance (slot.instance);
                pluginEditorWindows.erase (std::remove_if (pluginEditorWindows.begin(), pluginEditorWindows.end(),
                    [&] (auto& e) { return e.instance == slot.instance; }), pluginEditorWindows.end());
            }
        }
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

    void openShortcutsHelp()
    {
        if (shortcutsWindow == nullptr)
            shortcutsWindow = std::make_unique<ShortcutsHelpWindow>();
        shortcutsWindow->setVisible (true);
        shortcutsWindow->toFront (true);
    }

    void openAudioSettings()
    {
        if (audioWindow == nullptr)
            audioWindow = std::make_unique<AudioSettingsWindow> (deviceManager);
        audioWindow->setVisible (true);
        audioWindow->toFront (true);
    }

    void openVstLocations()
    {
        if (vstLocationsWindow == nullptr)
        {
            vstLocationsWindow = std::make_unique<VstLocationsWindow>();
            vstLocationsWindow->setOnClose ([this]
            {
                if (VstLocationsComponent::loadPaths().joinIntoString (";") != vstPathsBeforeOpen.joinIntoString (";"))
                    startPluginScan();
            });
        }
        vstPathsBeforeOpen = VstLocationsComponent::loadPaths();
        vstLocationsWindow->setVisible (true);
        vstLocationsWindow->toFront (true);
    }

    // Known-plugin list: saved next to the settings file as XML.
    juce::File getKnownPluginsFile() const
    {
        return getSimpleDAWSettings().getFile().getSiblingFile ("KnownPlugins.xml");
    }
    void loadKnownPlugins()
    {
        juce::File f = getKnownPluginsFile();
        if (! f.existsAsFile()) return;
        if (auto xml = juce::XmlDocument::parse (f))
            knownPlugins.recreateFromXml (*xml);
    }
    void saveKnownPlugins()
    {
        auto f = getKnownPluginsFile();
        f.getParentDirectory().createDirectory(); // XmlElement::writeTo does not create it
        if (auto xml = knownPlugins.createXml())
            xml->writeTo (f);
    }

    std::shared_ptr<juce::AudioPluginInstance> createPluginInstance (const juce::PluginDescription& desc, const juce::String& stateBase64)
    {
        juce::String error;
        auto instance = formatManager.createPluginInstance (desc, clipPlayer.getRate(), clipPlayer.getLastBlockSize(), error);
        if (instance == nullptr) return nullptr;
        instance->prepareToPlay (clipPlayer.getRate(), clipPlayer.getLastBlockSize());
        if (stateBase64.isNotEmpty())
        {
            juce::MemoryBlock state;
            juce::MemoryOutputStream out (state, false);
            if (juce::Base64::convertFromBase64 (out, stateBase64))
            {
                out.flush();
                instance->setStateInformation (state.getData(), (int) state.getSize());
            }
        }
        return std::shared_ptr<juce::AudioPluginInstance> (std::move (instance));
    }
    void retirePluginInstance (std::shared_ptr<juce::AudioPluginInstance> instance)
    {
        if (instance == nullptr) return;
        retiredPlugins.push_back ({ std::move (instance), juce::Time::getMillisecondCounter() });
    }
    void flushRetiredPlugins()
    {
        const auto now = juce::Time::getMillisecondCounter();
        retiredPlugins.erase (std::remove_if (retiredPlugins.begin(), retiredPlugins.end(),
            [now] (auto& e)
            {
                if (now - e.second < 1000) return false;
                e.first->releaseResources();
                return true;
            }), retiredPlugins.end());
    }

    void addPluginToTrack (int trackIndex, const juce::PluginDescription& desc)
    {
        if (trackIndex < 0 || trackIndex >= (int) tracks.size()) return;
        if (desc.isInstrument)
        {
            juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::InfoIcon, "Instruments",
                "Instrument plugins need instrument tracks, which arrive in a later version.");
            return;
        }
        auto& track = *tracks[(size_t) trackIndex];
        if (auto ins = track.loadInserts())
            if (ins->size() >= 4)
            {
                juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::InfoIcon, "Insert limit",
                    "4 inserts per track in v1.");
                return;
            }
        auto instance = createPluginInstance (desc, "");
        if (instance == nullptr)
        {
            juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::WarningIcon, "Plugin failed",
                "Could not load " + desc.name + ".");
            return;
        }
        timeline.pushUndo();
        track.modifyInserts ([&] (Track::InsertList& list)
        {
            InsertSlot slot;
            slot.instance = instance;
            slot.desc = desc;
            slot.bypassed = false;
            list.push_back (std::move (slot));
        });
        mixer.rebuild();
        updateWindowTitle();
    }
    void removePluginFromTrack (int trackIndex, int slotIndex)
    {
        if (trackIndex < 0 || trackIndex >= (int) tracks.size()) return;
        auto& track = *tracks[(size_t) trackIndex];
        auto ins = track.loadInserts();
        if (ins == nullptr || slotIndex < 0 || slotIndex >= (int) ins->size()) return;
        timeline.pushUndo();
        std::shared_ptr<juce::AudioPluginInstance> removed;
        track.modifyInserts ([&] (Track::InsertList& list)
        {
            removed = list[(size_t) slotIndex].instance;
            list.erase (list.begin() + slotIndex);
        });
        if (removed != nullptr)
        {
            retirePluginInstance (removed);
            // Erase the editor entry too: hiding it kept a shared_ptr to the
            // instance alive forever, so removed plugins leaked.
            pluginEditorWindows.erase (std::remove_if (pluginEditorWindows.begin(), pluginEditorWindows.end(),
                [&] (auto& e) { return e.instance == removed; }), pluginEditorWindows.end());
        }
        mixer.rebuild();
        updateWindowTitle();
    }
    void togglePluginBypass (int trackIndex, int slotIndex)
    {
        if (trackIndex < 0 || trackIndex >= (int) tracks.size()) return;
        auto ins = tracks[(size_t) trackIndex]->loadInserts();
        if (ins == nullptr || slotIndex < 0 || slotIndex >= (int) ins->size()) return;
        timeline.pushUndo();
        tracks[(size_t) trackIndex]->modifyInserts ([&] (Track::InsertList& list)
        {
            list[(size_t) slotIndex].bypassed = ! list[(size_t) slotIndex].bypassed;
        });
        mixer.rebuild();
    }
    void openPluginEditor (int trackIndex, int slotIndex)
    {
        if (trackIndex < 0 || trackIndex >= (int) tracks.size()) return;
        auto ins = tracks[(size_t) trackIndex]->loadInserts();
        if (ins == nullptr || slotIndex < 0 || slotIndex >= (int) ins->size()) return;
        auto instance = (*ins)[(size_t) slotIndex].instance;
        if (instance == nullptr) return;
        for (auto& e : pluginEditorWindows)
        {
            if (e.instance == instance)
            {
                e.window->setVisible (true);
                e.window->toFront (true);
                return;
            }
        }
        juce::AudioProcessorEditor* editor = instance->createEditor();
        if (editor == nullptr)
            editor = new juce::GenericAudioProcessorEditor (*instance);
        OpenEditor entry;
        entry.instance = instance;
        entry.window = std::make_unique<PluginEditorWindow> (instance->getName(), editor);
        pluginEditorWindows.push_back (std::move (entry));
    }
    void startPluginScan()
    {
        if (pluginScanThread != nullptr && pluginScanThread->joinable())
        {
            mixer.setPluginScanStatus (true, "Scan already running - wait for it to finish.");
            browser.setScanState (true, "Scan already running - wait for it to finish.");
            return;
        }
        juce::AudioPluginFormat* vst3 = nullptr;
        for (int i = 0; i < formatManager.getNumFormats(); ++i)
            if (formatManager.getFormat (i)->getName() == "VST3") vst3 = formatManager.getFormat (i);
        if (vst3 == nullptr) return;
        mixer.setPluginScanStatus (true, "Scanning VST folders...");
        browser.setScanState (true, "Scanning VST folders...");
        pluginScanCancel.store (false);
        juce::FileSearchPath searchPaths (VstLocationsComponent::loadPaths().joinIntoString (";"));
        juce::File deadMansPedal = getSimpleDAWSettings().getFile().getSiblingFile ("VstScanCrash.txt");
        pluginScanThread = std::make_unique<std::thread> ([this, vst3, searchPaths, deadMansPedal]
        {
            juce::PluginDirectoryScanner scanner (knownPlugins, *vst3, searchPaths, true, deadMansPedal, false);
            juce::String name;
            while (! pluginScanCancel.load() && scanner.scanNextFile (true, name)) {}
            // The lambda may still be queued when the song closes and
            // this MainComponent is destroyed: guard it with a SafePointer.
            juce::Component::SafePointer<MainComponent> safeThis (this);
            juce::MessageManager::callAsync ([safeThis]
            {
                if (safeThis == nullptr) return;
                // The finished thread stays joinable until joined: join and
                // drop it here, or no later scan (button or locations change)
                // would ever start again.
                if (safeThis->pluginScanThread != nullptr && safeThis->pluginScanThread->joinable())
                    safeThis->pluginScanThread->join();
                safeThis->pluginScanThread.reset();
                safeThis->saveKnownPlugins();
                safeThis->mixer.setPluginScanStatus (false, "Scan finished.");
                safeThis->browser.setScanState (false, "Scan finished.");
                safeThis->mixer.refreshPluginSearch();
            });
        });
    }

    // Lightweight dirty check: metadata only, no audio copies. Plugin
    // parameter tweaks are not in the fingerprint (state blobs are too
    // heavy to hash every 30 seconds); arrangement and mixer edits are.
    juce::String buildProjectFingerprint() const
    {
        juce::String fp;
        fp << "tempo=" << juce::String (globalState.tempoBpm.load()) << ";";
        fp << "master=" << juce::String (globalState.masterVolume.load()) << ";";
        fp << "loop=" << (globalState.loopEnabled.load() ? "1" : "0") << ";";
        fp << "ls=" << juce::String (globalState.loopStartSec.load()) << ";";
        fp << "le=" << juce::String (globalState.loopEndSec.load()) << ";";
        fp << "met=" << (globalState.metronomeEnabled.load() ? "1" : "0") << ";";
        for (auto& t : tracks)
        {
            fp << "T[" << t->name << "," << juce::String (t->state.volume.load()) << "," << juce::String (t->state.pan.load())
               << "," << (t->state.muted.load() ? "1" : "0") << "," << (t->state.solo.load() ? "1" : "0")
               << "," << juce::String (t->state.eqLowDb.load()) << "," << juce::String (t->state.eqMidDb.load())
               << "," << juce::String (t->state.eqHighDb.load()) << "," << juce::String (t->state.compGainDb.load())
               << "," << juce::String (t->state.compReduction.load()) << "]";
            if (auto clips = t->loadClips())
                for (auto& c : *clips)
                    fp << "C[" << c->id << "," << c->name << "," << c->startSample.load() << "," << c->buffer.getNumSamples() << "," << c->sampleRate << "," << c->fadeInSec.load() << "," << c->fadeOutSec.load() << "]";
            if (auto ins = t->loadInserts())
                for (auto& slot : *ins)
                    fp << "P[" << slot.desc.fileOrIdentifier << "," << slot.desc.uniqueId << "," << (slot.bypassed ? "1" : "0") << "]";
        }
        return fp;
    }
    bool isDirty() const { return buildProjectFingerprint() != lastSavedFingerprint; }

    // Project JSON for save: tracks, clips (audio lives in the zip as
    // audio/N.wav, in the same order), inserts with live plugin state.
    juce::var buildProjectJson (const TimelineComponent::SongSnap& snap) const
    {
        auto* root = new juce::DynamicObject();
        root->setProperty ("app", "SimpleDAW");
        root->setProperty ("version", juce::JUCEApplication::getInstance()->getApplicationVersion());
        root->setProperty ("tempo", globalState.tempoBpm.load());
        root->setProperty ("masterVolume", globalState.masterVolume.load());
        root->setProperty ("loopEnabled", globalState.loopEnabled.load());
        root->setProperty ("loopStartSec", globalState.loopStartSec.load());
        root->setProperty ("loopEndSec", globalState.loopEndSec.load());
        root->setProperty ("metronome", globalState.metronomeEnabled.load());
        juce::Array<juce::var> trackArr;
        int audioIdx = 0;
        for (auto& ts : snap.tracks)
        {
            auto* tobj = new juce::DynamicObject();
            tobj->setProperty ("name", ts.name);
            tobj->setProperty ("volume", ts.volume);
            tobj->setProperty ("pan", ts.pan);
            tobj->setProperty ("muted", ts.muted);
            tobj->setProperty ("solo", ts.solo);
            tobj->setProperty ("eqLow", ts.eqLow);
            tobj->setProperty ("eqMid", ts.eqMid);
            tobj->setProperty ("eqHigh", ts.eqHigh);
            tobj->setProperty ("compGain", ts.compGain);
            tobj->setProperty ("compReduction", ts.compReduction);
            juce::Array<juce::var> clipArr;
            for (auto& cs : ts.clips)
            {
                auto* cobj = new juce::DynamicObject();
                cobj->setProperty ("id", cs.id);
                cobj->setProperty ("name", cs.name);
                cobj->setProperty ("startSample", (juce::int64) cs.startSample);
                cobj->setProperty ("sampleRate", cs.sampleRate);
                cobj->setProperty ("fadeInSec", cs.fadeInSec);
                cobj->setProperty ("fadeOutSec", cs.fadeOutSec);
                cobj->setProperty ("audio", "audio/" + juce::String (audioIdx++) + ".wav");
                clipArr.add (juce::var (cobj));
            }
            tobj->setProperty ("clips", clipArr);
            juce::Array<juce::var> insArr;
            for (auto& isn : ts.inserts)
            {
                auto* iobj = new juce::DynamicObject();
                iobj->setProperty ("format", isn.desc.pluginFormatName);
                iobj->setProperty ("name", isn.desc.name);
                iobj->setProperty ("file", isn.desc.fileOrIdentifier);
                iobj->setProperty ("uid", isn.desc.uniqueId);
                iobj->setProperty ("version", isn.desc.version);
                iobj->setProperty ("bypassed", isn.bypassed);
                iobj->setProperty ("state", isn.stateBase64);
                insArr.add (juce::var (iobj));
            }
            tobj->setProperty ("inserts", insArr);
            trackArr.add (juce::var (tobj));
        }
        root->setProperty ("tracks", trackArr);
        return juce::var (root);
    }

    static const juce::ZipFile::ZipEntry* findZipEntry (const juce::ZipFile& zip, const juce::String& path)
    {
        for (int i = 0; i < zip.getNumEntries(); ++i)
            if (auto* e = zip.getEntry (i))
                if (e->filename == path) return e;
        return nullptr;
    }

    // .sdaw file = a zip with project.json + audio/N.wav (32-bit float WAVs,
    // one per clip, in the same order as the json). Write to a temp file,
    // then rename over the target, so a crash mid-save never corrupts it.
    bool saveProjectToFile (const juce::File& file, bool isAutosave)
    {
        auto snap = timeline.capture (true);
        juce::String jsonText = juce::JSON::toString (buildProjectJson (snap), true);
        juce::File tempDir = juce::File::getSpecialLocation (juce::File::tempDirectory)
            .getChildFile ("SimpleDAW-save-" + juce::String (juce::Random::getSystemRandom().nextInt()));
        if (! tempDir.createDirectory()) return false;
        juce::File audioDir = tempDir.getChildFile ("audio");
        audioDir.createDirectory();
        int audioIdx = 0;
        juce::WavAudioFormat wavFormat;
        for (auto& ts : snap.tracks)
        {
            for (auto& cs : ts.clips)
            {
                juce::File wavFile = audioDir.getChildFile (juce::String (audioIdx++) + ".wav");
                std::unique_ptr<juce::AudioFormatWriter> writer (wavFormat.createWriterFor (
                    new juce::FileOutputStream (wavFile), cs.sampleRate,
                    (unsigned int) cs.buffer.getNumChannels(), 32, {}, 0));
                if (writer == nullptr) { tempDir.deleteRecursively(); return false; }
                if (! writer->writeFromAudioSampleBuffer (cs.buffer, 0, cs.buffer.getNumSamples()))
                { tempDir.deleteRecursively(); return false; }
            }
        }
        juce::File jsonFile = tempDir.getChildFile ("project.json");
        if (! jsonFile.replaceWithText (jsonText)) { tempDir.deleteRecursively(); return false; }
        juce::File tempSdaw = file.getSiblingFile (file.getFileName() + ".tmp");
        {
            juce::FileOutputStream out (tempSdaw);
            if (! out.openedOk()) { tempDir.deleteRecursively(); return false; }
            juce::ZipFile::Builder builder;
            builder.addFile (jsonFile, 9, "project.json");
            for (int i = 0; i < audioIdx; ++i)
                builder.addFile (audioDir.getChildFile (juce::String (i) + ".wav"), 9, "audio/" + juce::String (i) + ".wav");
            if (! builder.writeToStream (out, nullptr)) { tempDir.deleteRecursively(); tempSdaw.deleteFile(); return false; }
        }
        tempDir.deleteRecursively();
        if (! tempSdaw.moveFileTo (file)) { tempSdaw.deleteFile(); return false; }
        if (! isAutosave)
        {
            projectFile = file;
            lastSavedFingerprint = buildProjectFingerprint();
            lastAutosavedFingerprint = lastSavedFingerprint;
            getAutosaveFileFor (file).deleteFile();
            getUntitledAutosaveFile().deleteFile();
            addRecentSongFile (file);
            updateWindowTitle();
        }
        return true;
    }

    bool loadProjectFromFile (const juce::File& file, const juce::File& useAsProjectFile = juce::File())
    {
        juce::ZipFile zip (file);
        if (zip.getNumEntries() <= 0) return false;
        auto* jsonEntry = findZipEntry (zip, "project.json");
        if (jsonEntry == nullptr) return false;
        std::unique_ptr<juce::InputStream> jsonStream (zip.createStreamForEntry (*jsonEntry));
        if (jsonStream == nullptr) return false;
        juce::var parsed = juce::JSON::parse (jsonStream->readEntireStreamAsString());
        if (! parsed.isObject()) return false;
        auto* root = parsed.getDynamicObject();
        if (root == nullptr || root->getProperty ("app").toString() != "SimpleDAW") return false;
        TimelineComponent::SongSnap snap;
        snap.selectedTrack = 0;
        juce::WavAudioFormat wavFormat;
        if (auto* trackArr = root->getProperty ("tracks").getArray())
        {
            for (auto& tVar : *trackArr)
            {
                auto* tobj = tVar.getDynamicObject();
                if (tobj == nullptr) continue;
                TimelineComponent::TrackSnap ts;
                ts.name = tobj->getProperty ("name").toString();
                ts.volume = (float) tobj->getProperty ("volume");
                ts.pan = (float) tobj->getProperty ("pan");
                ts.eqLow = (float) tobj->getProperty ("eqLow");
                ts.eqMid = (float) tobj->getProperty ("eqMid");
                ts.eqHigh = (float) tobj->getProperty ("eqHigh");
                ts.compGain = (float) tobj->getProperty ("compGain");
                ts.compReduction = (float) tobj->getProperty ("compReduction");
                ts.muted = (bool) tobj->getProperty ("muted");
                ts.solo = (bool) tobj->getProperty ("solo");
                if (auto* clipArr = tobj->getProperty ("clips").getArray())
                {
                    for (auto& cVar : *clipArr)
                    {
                        auto* cobj = cVar.getDynamicObject();
                        if (cobj == nullptr) continue;
                        TimelineComponent::ClipSnap cs;
                        cs.id = (int) cobj->getProperty ("id");
                        cs.name = cobj->getProperty ("name").toString();
                        cs.colour = kPalette[(size_t) (cs.id % 8)];
                        cs.sampleRate = (double) cobj->getProperty ("sampleRate");
                        cs.startSample = (juce::int64) cobj->getProperty ("startSample");
                        cs.fadeInSec = (float) (double) cobj->getProperty ("fadeInSec");
                        cs.fadeOutSec = (float) (double) cobj->getProperty ("fadeOutSec");
                        auto* entry = findZipEntry (zip, cobj->getProperty ("audio").toString());
                        if (entry == nullptr) continue;
                        std::unique_ptr<juce::InputStream> audioStream (zip.createStreamForEntry (*entry));
                        if (audioStream == nullptr) continue;
                        std::unique_ptr<juce::AudioFormatReader> reader (wavFormat.createReaderFor (audioStream.release(), true));
                        if (reader == nullptr) continue;
                        if (audioExceedsCap (reader->lengthInSamples, reader->sampleRate)) continue;
                        cs.sampleRate = reader->sampleRate;
                        cs.buffer.setSize ((int) reader->numChannels, (int) reader->lengthInSamples);
                        reader->read (&cs.buffer, 0, (int) reader->lengthInSamples, 0, true, true);
                        ts.clips.push_back (std::move (cs));
                    }
                }
                if (auto* insArr = tobj->getProperty ("inserts").getArray())
                {
                    for (auto& iVar : *insArr)
                    {
                        auto* iobj = iVar.getDynamicObject();
                        if (iobj == nullptr) continue;
                        TimelineComponent::InsertSnap isn;
                        isn.desc.pluginFormatName = iobj->getProperty ("format").toString();
                        isn.desc.name = iobj->getProperty ("name").toString();
                        isn.desc.fileOrIdentifier = iobj->getProperty ("file").toString();
                        isn.desc.uniqueId = (int) iobj->getProperty ("uid");
                        isn.desc.version = iobj->getProperty ("version").toString();
                        isn.bypassed = (bool) iobj->getProperty ("bypassed");
                        isn.stateBase64 = iobj->getProperty ("state").toString();
                        ts.inserts.push_back (std::move (isn));
                    }
                }
                snap.tracks.push_back (std::move (ts));
            }
        }
        globalState.tempoBpm.store ((double) root->getProperty ("tempo"));
        globalState.masterVolume.store ((float) root->getProperty ("masterVolume"));
        globalState.loopEnabled.store ((bool) root->getProperty ("loopEnabled"));
        globalState.loopStartSec.store ((double) root->getProperty ("loopStartSec"));
        globalState.loopEndSec.store ((double) root->getProperty ("loopEndSec"));
        globalState.metronomeEnabled.store ((bool) root->getProperty ("metronome"));
        clipPlayer.stop();
        timeline.restore (snap);
        timeline.clearUndoRedo();
        selectTrack (0);
        resized();
        repaint();
        // Untitled recovery (or opening the untitled autosave directly):
        // do not adopt the autosave as the project file — leave it empty
        // so Save goes to Save As instead of writing into the autosave
        // and then deleting it (see saveProjectToFile).
        projectFile = useAsProjectFile != juce::File() ? useAsProjectFile
                      : (file == getUntitledAutosaveFile() ? juce::File() : file);
        // Recover path (useAsProjectFile set): the file is the autosave, not
        // the song. Leave the fingerprints alone, so the song reads dirty
        // and closeSong prompts to save instead of deleting the autosave —
        // the only copy of the recovered work.
        if (useAsProjectFile == juce::File())
        {
            lastSavedFingerprint = buildProjectFingerprint();
            lastAutosavedFingerprint = lastSavedFingerprint;
        }
        addRecentSongFile (projectFile);
        updateWindowTitle();
        juce::StringArray missingPlugins;
        for (auto& t : tracks)
            if (auto ins = t->loadInserts())
                for (auto& slot : *ins)
                    if (slot.instance == nullptr)
                        missingPlugins.addIfNotAlreadyThere (slot.desc.name);
        if (! missingPlugins.isEmpty())
            juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::WarningIcon, "Missing plugins",
                "These plugins could not be loaded:\n" + missingPlugins.joinIntoString ("\n"));
        return true;
    }

    // Runs onProceed only after unsaved changes are handled. Every dialog
    // here is async: this build has no modal loops (JUCE_MODAL_LOOPS_PERMITTED
    // is 0 on Linux), so nothing may block for a file or a button.
    void withSavedCheck (std::function<void()> onProceed)
    {
        if (! isDirty()) { onProceed(); return; }
        juce::AlertWindow::showAsync (
            juce::MessageBoxOptions()
                .withIconType (juce::AlertWindow::QuestionIcon)
                .withTitle ("Unsaved changes")
                .withMessage ("Save changes to " + getSongName() + " before continuing?")
                .withButton ("Save")
                .withButton ("Don't save")
                .withButton ("Cancel"),
            [this, onProceed] (int result)
            {
                // JUCE 3-button alert returns Save=1, Don't save=2, Cancel=0
                // (Escape/X also 0). The old code read 2 as Cancel and 1 as
                // Don't save, so Save discarded and Cancel saved.
                if (result == 0) return;                  // Cancel
                if (result == 2) { onProceed(); return; } // Don't save
                if (projectFile != juce::File())
                {
                    if (saveProjectToFile (projectFile, false)) onProceed();
                    else showSaveFailed();
                    return;
                }
                saveProjectAsAsync ([onProceed] (bool saved) { if (saved) onProceed(); });
            });
    }
    void showSaveFailed()
    {
        juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::WarningIcon, "Save failed",
            "The song could not be saved. Try Save As with a different folder.");
    }
    void saveProject()
    {
        if (projectFile != juce::File())
        {
            if (! saveProjectToFile (projectFile, false)) showSaveFailed();
            return;
        }
        saveProjectAsAsync ([] (bool) {});
    }
    void saveProjectAsAsync (std::function<void (bool)> onDone)
    {
        auto chooser = std::make_shared<juce::FileChooser> ("Save song as",
            juce::File::getSpecialLocation (juce::File::userDocumentsDirectory)
                .getChildFile (getSongName() + ".sdaw"), "*.sdaw");
        chooser->launchAsync (juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles,
            [this, chooser, onDone] (const juce::FileChooser& fc)
            {
                juce::File file = fc.getResult();
                if (file == juce::File()) { onDone (false); return; }
                if (file.getFileExtension().isEmpty()) file = file.withFileExtension ("sdaw");
                if (! saveProjectToFile (file, false)) { showSaveFailed(); onDone (false); return; }
                onDone (true);
            });
    }
    void newProject()
    {
        withSavedCheck ([this] { doNewProject(); });
    }
    void doNewProject()
    {
        TimelineComponent::SongSnap snap;
        TimelineComponent::TrackSnap ts;
        ts.name = "Track 1";
        snap.tracks.push_back (std::move (ts));
        snap.selectedTrack = 0;
        clipPlayer.stop();
        timeline.restore (snap);
        timeline.clearUndoRedo();
        projectFile = juce::File();
        lastSavedFingerprint = buildProjectFingerprint();
        selectTrack (0);
        resized();
        repaint();
        updateWindowTitle();
    }
    void openProject()
    {
        withSavedCheck ([this] { doOpenProject(); });
    }
    void doOpenProject()
    {
        auto chooser = std::make_shared<juce::FileChooser> ("Open song",
            juce::File::getSpecialLocation (juce::File::userDocumentsDirectory), "*.sdaw");
        chooser->launchAsync (juce::FileBrowserComponent::canSelectFiles,
            [this, chooser] (const juce::FileChooser& fc)
            {
                juce::File file = fc.getResult();
                if (file == juce::File()) return;
                if (! loadProjectFromFile (file))
                    juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::WarningIcon, "Open failed",
                        "That file could not be opened as a SimpleDAW song.");
            });
    }
    void closeSong()
    {
        withSavedCheck ([this]
        {
            // v3.2.1 fix 4: onProceed runs after Save (now clean), when
            // clean already, or after "Don't save" (still dirty). Only the
            // last case used to keep the autosave, so a discarded recovery
            // offered itself again on the start page. Delete it in every
            // case: the autosave is spent once the song is closed.
            getAutosaveFileFor (projectFile).deleteFile();
            // Untitled recovery (or a fresh never-saved song): there is no
            // project file, so the autosave is the only copy — delete it
            // on "Don't save" (still dirty), never after a save.
            if (isDirty() && (projectFile == getUntitledAutosaveFile()
                               || projectFile == juce::File()))
                getUntitledAutosaveFile().deleteFile();
            if (onRequestCloseSong != nullptr) onRequestCloseSong();
        });
    }
    void setOnRequestCloseSong (std::function<void()> cb) { onRequestCloseSong = std::move (cb); }
    juce::String getSongName() const
    {
        return projectFile == juce::File() ? "Untitled"
               : projectFile.getFileNameWithoutExtension();
    }
    void updateWindowTitle()
    {
        juce::String title = getSongName();
        if (isDirty()) title = "* " + title;
        title += " - SimpleDAW v" + juce::JUCEApplication::getInstance()->getApplicationVersion();
        if (auto* w = findParentComponentOfClass<juce::DocumentWindow>())
            w->setName (title);
    }

    static juce::PopupMenu::Item menuFileItem (const juce::String& text, int id, const juce::String& shortcut)
    {
        juce::PopupMenu::Item item (text);
        item.itemID = id;
        item.shortcutKeyDescription = shortcut;
        return item;
    }

    // File menu + Options menu (Options sits next to File).
    juce::StringArray getMenuBarNames() override { return { "File", "Options" }; }
    juce::PopupMenu getMenuForIndex (int topLevelMenuIndex, const juce::String&) override
    {
        juce::PopupMenu menu;
        if (topLevelMenuIndex == 0)
        {
            menu.addItem (menuFileItem ("New Song", 1, "Ctrl+N"));
            menu.addItem (menuFileItem ("Open Song...", 2, "Ctrl+O"));
            menu.addSeparator();
            menu.addItem (menuFileItem ("Save", 3, "Ctrl+S"));
            menu.addItem (menuFileItem ("Save As...", 4, ""));
            menu.addItem (menuFileItem ("Close Song", 5, ""));
            menu.addSeparator();
            menu.addItem (menuFileItem ("Export Mixdown...", 6, ""));
        }
        else if (topLevelMenuIndex == 1)
        {
            menu.addItem (10, "Audio Device...");
            menu.addItem (11, "VST Locations...");
            menu.addSeparator();
            menu.addItem (12, "Keyboard shortcuts...");
        }
        return menu;
    }
    void menuItemSelected (int menuItemID, int topLevelMenuIndex) override
    {
        if (topLevelMenuIndex == 0)
        {
            if (menuItemID == 1) newProject();
            else if (menuItemID == 2) openProject();
            else if (menuItemID == 3) saveProject();
            else if (menuItemID == 4) saveProjectAsAsync ([] (bool) {});
            else if (menuItemID == 5) closeSong();
            else if (menuItemID == 6) exportMixdown();
        }
        else if (topLevelMenuIndex == 1 && menuItemID == 10) openAudioSettings();
        else if (topLevelMenuIndex == 1 && menuItemID == 11) openVstLocations();
        else if (topLevelMenuIndex == 1 && menuItemID == 12) openShortcutsHelp();
    }

    void exportMixdown()
    {
        clipPlayer.stop();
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
        if (audioExceedsCap (totalSamples, rate)) return false; // corrupt loop range
        const int blockSize = 1024;
        // Plugins were prepared for the device block size; the export uses
        // 1024-sample blocks, so re-prepare for the larger of the two.
        for (auto& t : tracks)
            if (auto ins = t->loadInserts())
                for (auto& slot : *ins)
                    if (slot.instance != nullptr)
                    {
                        slot.instance->releaseResources();
                        slot.instance->prepareToPlay (rate, juce::jmax (clipPlayer.getLastBlockSize(), blockSize));
                    }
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
                            const float fg = clipFadeGain (*c, srcPos);
                            for (int ch = 0; ch < 2; ++ch)
                            {
                                const int srcCh = juce::jmin (ch, c->buffer.getNumChannels() - 1);
                                const float* d = c->buffer.getReadPointer (srcCh);
                                temp.addSample (ch, n, (d[i0] + (float) (frac * (d[i1] - d[i0]))) * fg);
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
                // VST inserts (pre-fader), same as the live path. The export
                // runs on the message thread, so processBlock is safe here.
                {
                    auto insertList = track.loadInserts();
                    if (insertList != nullptr && ! insertList->empty())
                    {
                        juce::AudioBuffer<float> ioBuffer (temp.getArrayOfWritePointers(), 2, 0, numSamples);
                        juce::MidiBuffer midi;
                        for (auto& slot : *insertList)
                        {
                            if (slot.bypassed || slot.instance == nullptr) continue;
                            slot.instance->processBlock (ioBuffer, midi);
                        }
                    }
                }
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
        pencilButton.setBounds (top.removeFromLeft (44).reduced (4));
        deleteButton.setBounds (top.removeFromLeft (80).reduced (4));
        snapToggle.setBounds (top.removeFromLeft (56).reduced (4));
        snapBox.setBounds (top.removeFromLeft (72).reduced (4));
        audioButton.setBounds (top.removeFromLeft (64).reduced (4));
        addTrackButton.setBounds (top.removeFromLeft (44).reduced (4));
        followButton.setBounds (top.removeFromLeft (64).reduced (4));
        transport.setBounds (area.removeFromBottom (64));
        if (mixerOpen)
        {
            auto mixerArea = area.removeFromBottom (mixerHeight);
            mixer.setBounds (mixerArea);
            mixerResizeBar.setBounds (mixerArea.getX(), mixerArea.getY() - 3, mixerArea.getWidth(), 6);
            mixerResizeBar.setVisible (true);
        }
        else
        {
            mixer.setVisible (false);
            mixerResizeBar.setVisible (false);
        }
        if (browserOpen)
        {
            auto browserArea = area.removeFromRight (browserWidth);
            browser.setBounds (browserArea);
            browserResizeBar.setBounds (browserArea.getX() - 3, browserArea.getY(), 6, browserArea.getHeight());
            browserResizeBar.setVisible (true);
        }
        else
        {
            browser.setVisible (false);
            browserResizeBar.setVisible (false);
        }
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
        else if (b == &pencilButton) setTool (TimelineComponent::Tool::Pencil);
        else if (b == &addTrackButton) addTrack();
        else if (b == &snapToggle) timeline.setSnapEnabled (snapToggle.getToggleState());
        else if (b == &followButton) followPlayhead = followButton.getToggleState();
        else if (b == &deleteButton) timeline.deleteSelected();
        else if (b == &audioButton) openAudioSettings();
    }

    void setTool (TimelineComponent::Tool t)
    {
        timeline.setTool (t);
        selectButton.setToggleState (t == TimelineComponent::Tool::Select, juce::dontSendNotification);
        razorButton.setToggleState (t == TimelineComponent::Tool::Razor, juce::dontSendNotification);
        pencilButton.setToggleState (t == TimelineComponent::Tool::Pencil, juce::dontSendNotification);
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
        if (ctrl && (kc == 'n' || kc == 'N')) { newProject(); return true; }
        if (ctrl && (kc == 'o' || kc == 'O')) { openProject(); return true; }
        if (ctrl && (kc == 's' || kc == 'S')) { saveProject(); return true; }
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
        // v3.2.1 fix 2: 'g' was missing here, so grouping failed whenever
        // MainComponent (not the timeline) held keyboard focus.
        if (kc == 'g' || kc == 'G')
        {
            timeline.groupSelectedClips();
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
        if (kc == 'e' || kc == 'E') { timeline.setPixelsPerSecond (timeline.getPixelsPerSecond() * 1.15); return true; }
        if (kc == 'w' || kc == 'W') { timeline.setPixelsPerSecond (timeline.getPixelsPerSecond() / 1.15); return true; }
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
        if (followPlayhead && clipPlayer.isPlaying())
            tracksArea.scrollTimelineTo (timeline.secondsToX (clipPlayer.getPositionSeconds()));
        flushRetiredPlugins();
        // Dirty star in the title, refreshed only when the state changes.
        juce::String fp = buildProjectFingerprint();
        if (fp != lastTitleFingerprint)
        {
            lastTitleFingerprint = fp;
            updateWindowTitle();
        }
        // Autosave: every 30 seconds (900 ticks at 30 Hz), only when the
        // song changed since the last save or autosave.
        if (++autosaveTickCounter >= 900)
        {
            autosaveTickCounter = 0;
            if (fp != lastSavedFingerprint && fp != lastAutosavedFingerprint)
            {
                juce::File autosave = projectFile == juce::File()
                    ? getUntitledAutosaveFile() : getAutosaveFileFor (projectFile);
                if (saveProjectToFile (autosave, true))
                    lastAutosavedFingerprint = fp;
            }
        }
    }

private:
    juce::AudioDeviceManager& deviceManager;
    GlobalState globalState;
    std::vector<std::shared_ptr<Track>> tracks;
    ClipPlayer clipPlayer;
    juce::AudioSourcePlayer sourcePlayer;
    TimelineComponent timeline;
    TracksAreaComponent tracksArea;
    TransportBarComponent transport;
    MixerComponent mixer;
    BrowserComponent browser;
    DragResizeBar mixerResizeBar, browserResizeBar;
    int mixerHeight = 210;
    int browserWidth = 220;
    int dragStartSize = 0;
    juce::Viewport tracksViewport;
    juce::MenuBarComponent menuBar;
    IconButton selectButton { IconButton::Icon::Pointer };
    IconButton razorButton { IconButton::Icon::Razor };
    IconButton pencilButton { IconButton::Icon::Pencil };
    juce::TextButton deleteButton, addTrackButton, audioButton;
    juce::TextButton snapToggle, followButton;
    bool followPlayhead = true;
    juce::ComboBox snapBox;
    int selectedTrack = 0;
    bool browserOpen = false;
    bool mixerOpen = true;
    std::unique_ptr<ChannelEditorWindow> channelEditor;
    std::unique_ptr<ShortcutsHelpWindow> shortcutsWindow;
    std::unique_ptr<AudioSettingsWindow> audioWindow;
    std::unique_ptr<VstLocationsWindow> vstLocationsWindow;
    juce::StringArray vstPathsBeforeOpen;
    // Project file (empty = never saved) + fingerprint at last save/load.
    juce::File projectFile;
    juce::String lastSavedFingerprint;
    juce::String lastAutosavedFingerprint;
    juce::String lastTitleFingerprint;
    int autosaveTickCounter = 0;
    // VST hosting: format manager + known-plugin list (persisted as XML).
    juce::AudioPluginFormatManager formatManager;
    juce::KnownPluginList knownPlugins;
    std::vector<std::pair<std::shared_ptr<juce::AudioPluginInstance>, juce::uint32>> retiredPlugins;
    struct OpenEditor
    {
        std::shared_ptr<juce::AudioPluginInstance> instance;
        std::unique_ptr<PluginEditorWindow> window;
    };
    std::vector<OpenEditor> pluginEditorWindows;
    std::unique_ptr<std::thread> pluginScanThread;
    std::atomic<bool> pluginScanCancel { false };
    std::function<void()> onRequestCloseSong;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MainComponent)
};

//==============================================================================
// Start page, copied from Studio One's start page: big logo on top, New Song
// and Open buttons under it, Recent Files on the left, Setup in the centre,
// Tips on the right. A click on a recent song opens it at once. Autosaves
// left by a crash show up as Recover rows above the recent list.
//==============================================================================
// SoundCloud feed (start page): native list of Bryce's tracks.
// Data source: SoundCloud public pages — no API key. The app fetches the
// profile page, reads the client_id out of its embedded __sc_hydration JSON
// (the same id SoundCloud's own web client uses), then calls api-v2 for the
// user's tracks. Results + artwork are cached under the app-data folder so
// the panel renders instantly and still shows rows offline.

struct SoundCloudTrack
{
    juce::String title, url, artworkUrl;
    juce::int64 id = 0;
    int playbackCount = 0;
    juce::Time createdAt;
    juce::Image artwork; // loaded from cache; flat square if missing
};

static juce::File getSoundCloudCacheFile()
{
    return getSimpleDAWSettings().getFile().getSiblingFile ("soundcloud-cache.json");
}

static juce::File getSoundCloudArtworkDir()
{
    return getSimpleDAWSettings().getFile().getParentDirectory().getChildFile ("sc-artwork");
}

// One HTTP GET via the system curl binary (ships with Windows 10+ and is
// present on Linux). JUCE's own URL class cannot do HTTPS on Linux without
// libcurl, and adding a libcurl build dependency would risk the Windows
// Actions build, so curl is the one code path on every platform.
static bool fetchUrlToString (const juce::String& url, juce::String& out)
{
    juce::ChildProcess cp;
    juce::StringArray args { "curl", "-s", "-L", "--max-time", "15",
        "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
        url };
    if (! cp.start (args)) return false;
    out = cp.readAllProcessOutput();
    return cp.getExitCode() == 0 && out.isNotEmpty();
}

static bool fetchUrlToFile (const juce::String& url, const juce::File& file)
{
    juce::ChildProcess cp;
    juce::StringArray args { "curl", "-s", "-L", "--max-time", "15", "-o", file.getFullPathName(), url };
    if (! cp.start (args)) return false;
    cp.readAllProcessOutput();
    return cp.getExitCode() == 0 && file.existsAsFile() && file.getSize() > 0;
}

// Newest first, capped at 12. Parses the api-v2 tracks response.
static juce::Array<SoundCloudTrack> parseSoundCloudTracks (const juce::String& jsonText)
{
    juce::Array<SoundCloudTrack> tracks;
    auto parsed = juce::JSON::parse (jsonText);
    if (auto* obj = parsed.getDynamicObject())
    {
        if (auto* coll = obj->getProperty ("collection").getArray())
        {
            for (auto& v : *coll)
            {
                if (auto* t = v.getDynamicObject())
                {
                    SoundCloudTrack track;
                    track.id = (juce::int64) t->getProperty ("id");
                    track.title = t->getProperty ("title").toString();
                    track.url = t->getProperty ("permalink_url").toString();
                    track.playbackCount = (int) t->getProperty ("playback_count");
                    track.createdAt = juce::Time::fromISO8601 (t->getProperty ("created_at").toString());
                    track.artworkUrl = t->getProperty ("artwork_url").toString();
                    if (track.title.isNotEmpty() && track.url.isNotEmpty())
                        tracks.add (track);
                }
            }
        }
    }
    std::sort (tracks.begin(), tracks.end(),
               [] (const SoundCloudTrack& a, const SoundCloudTrack& b) { return a.createdAt > b.createdAt; });
    while (tracks.size() > 12) tracks.removeLast();
    return tracks;
}

// Reads client_id + user id out of the profile page's __sc_hydration JSON.
static bool extractSoundCloudIds (const juce::String& html, juce::String& clientId, juce::String& userId)
{
    const int start = html.indexOf ("window.__sc_hydration");
    if (start < 0) return false;
    const int eq = html.indexOfChar (start, '=');
    const int arrStart = html.indexOfChar (eq, '[');
    const int arrEnd = html.indexOf (arrStart, "];");
    if (arrStart < 0 || arrEnd < 0) return false;
    auto parsed = juce::JSON::parse (html.substring (arrStart, arrEnd + 1));
    if (auto* items = parsed.getArray())
    {
        for (auto& v : *items)
        {
            if (auto* item = v.getDynamicObject())
            {
                const juce::String kind = item->getProperty ("hydratable").toString();
                if (auto* d = item->getProperty ("data").getDynamicObject())
                {
                    if (kind == "apiClient") clientId = d->getProperty ("id").toString();
                    else if (kind == "user") userId = d->getProperty ("id").toString();
                }
            }
        }
    }
    return clientId.isNotEmpty() && userId.isNotEmpty();
}

// Runs on a background thread. Returns true when fresh data was fetched
// (and cached); false means offline or unparsable — the caller falls back
// to the cached file.
static bool fetchSoundCloudTracks (juce::Array<SoundCloudTrack>& out)
{
    juce::String html;
    if (! fetchUrlToString ("https://soundcloud.com/prodbrycedai", html))
        return false;
    juce::String clientId, userId;
    extractSoundCloudIds (html, clientId, userId);
    if (clientId.isEmpty()) return false;
    if (userId.isEmpty()) userId = "385123196"; // his account id, public and stable
    juce::String apiJson;
    if (! fetchUrlToString ("https://api-v2.soundcloud.com/users/" + userId
                                + "/tracks?client_id=" + clientId + "&limit=20&linked_partitioning=1",
                            apiJson))
        return false;
    out = parseSoundCloudTracks (apiJson);
    if (out.isEmpty()) return false;
    getSoundCloudCacheFile().replaceWithText (apiJson);
    return true;
}

// Downloads missing artwork into the cache dir and loads images from disk.
// Runs on a background thread; local reads only, so it is fast.
static void loadSoundCloudArtwork (juce::Array<SoundCloudTrack>& tracks)
{
    auto dir = getSoundCloudArtworkDir();
    dir.createDirectory();
    for (auto& track : tracks)
    {
        if (track.artworkUrl.isEmpty() || track.id == 0) continue;
        auto file = dir.getChildFile (juce::String (track.id) + ".jpg");
        if (! file.existsAsFile())
            fetchUrlToFile (track.artworkUrl, file);
        if (file.existsAsFile())
            track.artwork = juce::ImageFileFormat::loadFrom (file);
    }
}

//==============================================================================
// Start-page pieces: a ListBox that reports its hovered row, the two button
// styles (filled primary / ghost secondary), the refresh icon button, and the
// bordered feed panel. All sizes come from the spec scales: type 12/14/16,
// spacing 8/16/24/32/48, 3 grays + 1 accent (#4A90D9).

class HoverListBox : public juce::ListBox
{
public:
    int hoverRow = -1;

    void mouseMove (const juce::MouseEvent& e) override
    {
        juce::ListBox::mouseMove (e);
        const int row = getRowContainingPosition (e.x, e.y);
        if (row != hoverRow) { hoverRow = row; repaint(); }
    }
    void mouseExit (const juce::MouseEvent&) override
    {
        if (hoverRow != -1) { hoverRow = -1; repaint(); }
    }
};

class StartPageButtonLookAndFeel : public juce::LookAndFeel_V4
{
public:
    explicit StartPageButtonLookAndFeel (bool filled_) : filled (filled_) {}

    void drawButtonBackground (juce::Graphics& g, juce::Button& b, const juce::Colour&,
                               bool isMouseOverButton, bool isButtonDown) override
    {
        auto bounds = b.getLocalBounds().toFloat().reduced (0.5f);
        if (filled)
        {
            // One accent, three tints: rest, hover, pressed.
            g.setColour (isButtonDown ? juce::Colour (0xff3d7ab8)
                        : isMouseOverButton ? juce::Colour (0xff5b9fe0)
                                            : juce::Colour (0xff4a90d9));
            g.fillRoundedRectangle (bounds, 10.0f);
        }
        else
        {
            if (isMouseOverButton)
            {
                g.setColour (juce::Colour (0xff2a2a2a));
                g.fillRoundedRectangle (bounds, 10.0f);
            }
            g.setColour (juce::Colour (0xff383838));
            g.drawRoundedRectangle (bounds, 10.0f, 1.0f);
        }
    }

    juce::Font getTextButtonFont (juce::TextButton&, int) override
    {
        return juce::Font (14.0f, juce::Font::bold);
    }

    void drawButtonText (juce::Graphics& g, juce::TextButton& b, bool, bool) override
    {
        g.setColour (filled ? juce::Colours::white : juce::Colour (0xffe8e8e8));
        g.setFont (getTextButtonFont (b, 0));
        g.drawText (b.getButtonText(), b.getLocalBounds(), juce::Justification::centred, true);
    }

private:
    bool filled;
};

// Icon-only refresh button: a circular arrow drawn with a path, no text.
class RefreshIconButton : public juce::Button
{
public:
    RefreshIconButton() : juce::Button ("") { setMouseCursor (juce::MouseCursor::PointingHandCursor); }

    void paintButton (juce::Graphics& g, bool, bool isDown) override
    {
        const auto c = getLocalBounds().toFloat().reduced (4.0f).getCentre();
        const float r = 7.0f;
        const float startAngle = 0.6f;
        const float endAngle = juce::MathConstants<float>::twoPi - 0.4f;
        juce::Path arc;
        arc.addArc (c.x - r, c.y - r, r * 2.0f, r * 2.0f, startAngle, endAngle);
        g.setColour (isDown ? juce::Colour (0xffe8e8e8) : juce::Colour (0xff9a9a9a));
        g.strokePath (arc, juce::PathStrokeType (1.5f));
        // Arrowhead at the arc end, pointing along the direction of travel.
        const float ex = c.x + r * std::cos (endAngle);
        const float ey = c.y + r * std::sin (endAngle);
        const float tx = -std::sin (endAngle), ty = std::cos (endAngle);
        juce::Path head;
        head.addTriangle (ex + tx * 5.0f, ey + ty * 5.0f,
                          ex - ty * 3.5f, ey + tx * 3.5f,
                          ex + ty * 3.5f, ey - tx * 3.5f);
        g.fillPath (head);
    }
};

// The feed panel: the only bordered panel on the page. The border is what
// marks this content as foreign (from the web) rather than part of the app.
class FeedPanel : public juce::Component
{
public:
    void paint (juce::Graphics& g) override
    {
        auto bounds = getLocalBounds().toFloat();
        g.setColour (juce::Colour (0xff2a2a2a));
        g.fillRoundedRectangle (bounds, 10.0f);
        // Subtle top edge light: one light source from above, tonal depth
        // instead of a drop shadow.
        juce::Path clip;
        clip.addRoundedRectangle (bounds, 10.0f);
        g.saveState();
        g.reduceClipRegion (clip);
        g.setColour (juce::Colour (0x14ffffff));
        g.fillRect (bounds.getX(), bounds.getY(), bounds.getWidth(), 1.0f);
        g.restoreState();
        g.setColour (juce::Colour (0xff383838));
        g.drawRoundedRectangle (bounds.reduced (0.5f), 10.0f, 1.0f);
    }
};

class SoundCloudFeedModel : public juce::ListBoxModel
{
public:
    juce::Array<SoundCloudTrack> tracks;
    HoverListBox* listBox = nullptr;
    std::function<void (const juce::String&)> onOpenTrack;

    int getNumRows() override { return tracks.size(); }

    void paintListBoxItem (int row, juce::Graphics& g, int w, int h, bool) override
    {
        if (row < 0 || row >= tracks.size()) return;
        const auto& t = tracks.getReference (row);
        if (listBox != nullptr && listBox->hoverRow == row)
        {
            g.setColour (juce::Colour (0xff323232));
            g.fillRoundedRectangle (4.0f, 4.0f, (float) (w - 8), (float) (h - 8), 8.0f);
        }
        // Artwork-forward: the artwork is the content, so it leads the row.
        juce::Rectangle<float> art (8.0f, 8.0f, 56.0f, 56.0f);
        if (t.artwork.isValid())
        {
            juce::Path clip;
            clip.addRoundedRectangle (art, 8.0f);
            g.saveState();
            g.reduceClipRegion (clip);
            g.drawImageWithin (t.artwork, 8, 8, 56, 56, juce::RectanglePlacement::stretchToFit);
            g.restoreState();
        }
        else
        {
            g.setColour (juce::Colour (0xff383838));
            g.fillRoundedRectangle (art, 8.0f);
        }
        g.setColour (juce::Colour (0xffe8e8e8));
        g.setFont (juce::Font (14.0f, juce::Font::bold));
        g.drawText (t.title, 72, 12, w - 80, 20, juce::Justification::centredLeft, true);
        g.setColour (juce::Colour (0xff9a9a9a));
        g.setFont (12.0f);
        g.drawText (juce::String (t.playbackCount) + (t.playbackCount == 1 ? " play  ·  " : " plays  ·  ")
                        + relativeDateString (t.createdAt),
                    72, 36, w - 80, 16, juce::Justification::centredLeft, true);
        g.setColour (juce::Colour (0xff383838));
        g.fillRect (0, h - 1, w, 1);
    }

    void listBoxItemClicked (int row, const juce::MouseEvent&) override
    {
        if (row < 0 || row >= tracks.size()) return;
        if (onOpenTrack != nullptr) onOpenTrack (tracks.getReference (row).url);
    }
};

//==============================================================================
class StartPageComponent : public juce::Component,
                           public juce::ListBoxModel,
                           public juce::Button::Listener
{
public:
    StartPageComponent (juce::AudioDeviceManager& dm,
                        std::function<void()> onNew,
                        std::function<void (const juce::File&, const juce::File&)> onOpen)
        : deviceManager (dm), onNewSong (std::move (onNew)), onOpenSong (std::move (onOpen)),
          filledLook (true), ghostLook (false)
    {
        newButton.setButtonText ("New Song");
        newButton.setLookAndFeel (&filledLook);
        newButton.addListener (this);
        addAndMakeVisible (newButton);
        openButton.setButtonText ("Open");
        openButton.setLookAndFeel (&ghostLook);
        openButton.addListener (this);
        addAndMakeVisible (openButton);
        recentLabel.setText ("RECENT", juce::dontSendNotification);
        recentLabel.setFont (juce::Font (12.0f, juce::Font::bold));
        recentLabel.setColour (juce::Label::textColourId, juce::Colour (0xff9a9a9a));
        addAndMakeVisible (recentLabel);
        recentList.setModel (this);
        recentList.setRowHeight (56);
        recentList.setColour (juce::ListBox::backgroundColourId, juce::Colours::transparentBlack);
        recentList.setColour (juce::ListBox::outlineColourId, juce::Colours::transparentBlack);
        recentList.getVerticalScrollBar().setColour (juce::ScrollBar::thumbColourId, juce::Colour (0xff555555));
        recentList.getVerticalScrollBar().setColour (juce::ScrollBar::backgroundColourId, juce::Colours::transparentBlack);
        recentList.getVerticalScrollBar().setColour (juce::ScrollBar::trackColourId, juce::Colours::transparentBlack);
        addAndMakeVisible (recentList);
        recentEmptyLabel.setText ("No recent songs yet", juce::dontSendNotification);
        recentEmptyLabel.setFont (12.0f);
        recentEmptyLabel.setColour (juce::Label::textColourId, juce::Colour (0xff9a9a9a));
        addAndMakeVisible (recentEmptyLabel);
        versionLabel.setJustificationType (juce::Justification::centredRight);
        versionLabel.setFont (12.0f);
        versionLabel.setColour (juce::Label::textColourId, juce::Colour (0xff9a9a9a));
        versionLabel.setText ("SimpleDAW v" + juce::JUCEApplication::getInstance()->getApplicationVersion(),
                              juce::dontSendNotification);
        addAndMakeVisible (versionLabel);
        feedLabel.setText ("SOUNDCLOUD", juce::dontSendNotification);
        feedLabel.setFont (juce::Font (12.0f, juce::Font::bold));
        feedLabel.setColour (juce::Label::textColourId, juce::Colour (0xff9a9a9a));
        feedPanel.addAndMakeVisible (feedLabel);
        refreshButton.addListener (this);
        feedPanel.addAndMakeVisible (refreshButton);
        feedModel = std::make_unique<SoundCloudFeedModel>();
        feedModel->listBox = &feedList;
        feedModel->onOpenTrack = [] (const juce::String& url)
        {
            juce::URL (url).launchInDefaultBrowser();
        };
        feedList.setModel (feedModel.get());
        feedList.setRowHeight (72);
        feedList.setColour (juce::ListBox::backgroundColourId, juce::Colours::transparentBlack);
        feedList.setColour (juce::ListBox::outlineColourId, juce::Colours::transparentBlack);
        feedList.getVerticalScrollBar().setColour (juce::ScrollBar::thumbColourId, juce::Colour (0xff555555));
        feedList.getVerticalScrollBar().setColour (juce::ScrollBar::backgroundColourId, juce::Colours::transparentBlack);
        feedList.getVerticalScrollBar().setColour (juce::ScrollBar::trackColourId, juce::Colours::transparentBlack);
        feedPanel.addAndMakeVisible (feedList);
        feedStatusLabel.setFont (12.0f);
        feedStatusLabel.setColour (juce::Label::textColourId, juce::Colour (0xff9a9a9a));
        feedPanel.addAndMakeVisible (feedStatusLabel);
        addAndMakeVisible (feedPanel);
        rebuildRecoveryRows();
        refreshRecents();
        loadFeedCache();
        startFeedFetch();
        setSize (1200, 780); // LAST: setContentOwned resizes the window to fit this component
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (32);
        auto versionStrip = area.removeFromBottom (24);
        versionLabel.setBounds (versionStrip.removeFromRight (200));
        // Two columns only: RECENT takes the freed space, the SoundCloud
        // panel keeps its width (348). No SETUP column — audio config lives
        // in the Options menu (audio device, VST locations).
        const int gap = 24;
        const int rightW = 348;
        auto right = area.removeFromRight (rightW);
        area.removeFromRight (gap);
        auto left = area;

        auto actions = left.removeFromTop (44);
        newButton.setBounds (actions.removeFromLeft (200));
        actions.removeFromLeft (16);
        openButton.setBounds (actions.removeFromLeft (200));
        left.removeFromTop (48);
        if (! recoveryRows.empty())
        {
            auto rec = left.removeFromTop (24 + (int) recoveryRows.size() * 36);
            recoveryLabel.setBounds (rec.removeFromTop (24));
            for (auto& row : recoveryRows)
            {
                auto r = rec.removeFromTop (36);
                row->label->setBounds (r.removeFromLeft (r.getWidth() - 170));
                row->recoverButton->setBounds (r.removeFromLeft (80).reduced (2));
                row->discardButton->setBounds (r.removeFromLeft (80).reduced (2));
            }
            left.removeFromTop (8);
        }
        recentLabel.setBounds (left.removeFromTop (24));
        recentList.setBounds (left);
        recentEmptyLabel.setBounds (recentList.getX(), recentList.getY(), recentList.getWidth(), 20);

        feedPanel.setBounds (right);
        const int pw = feedPanel.getWidth(), ph = feedPanel.getHeight();
        feedLabel.setBounds (16, 12, 200, 20);
        refreshButton.setBounds (pw - 40, 10, 24, 24);
        feedList.setBounds (16, 40, pw - 32, ph - 56);
        if (feedModel != nullptr && feedModel->tracks.isEmpty())
            feedStatusLabel.setBounds (16, 40, pw - 32, 20);
        else
            feedStatusLabel.setBounds (16, ph - 28, pw - 32, 16);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff232323));
    }

    int getNumRows() override { return (int) recents.size(); }
    void paintListBoxItem (int row, juce::Graphics& g, int w, int h, bool selected) override
    {
        if (row < 0 || row >= (int) recents.size()) return;
        if (selected)
        {
            g.setColour (juce::Colour (0xff2a5a8a));
            g.fillRoundedRectangle (4.0f, 4.0f, (float) (w - 8), (float) (h - 8), 8.0f);
        }
        else if (recentList.hoverRow == row)
        {
            g.setColour (juce::Colour (0xff2a2a2a));
            g.fillRoundedRectangle (4.0f, 4.0f, (float) (w - 8), (float) (h - 8), 8.0f);
        }
        juce::File f (recents[(size_t) row]);
        g.setColour (juce::Colour (0xffe8e8e8));
        g.setFont (juce::Font (14.0f, juce::Font::bold));
        g.drawText (f.getFileNameWithoutExtension(), 8, 6, w - 16, 20, juce::Justification::centredLeft, true);
        g.setColour (juce::Colour (0xff9a9a9a));
        g.setFont (12.0f);
        g.drawText (f.getFullPathName() + "  ·  " + relativeDateString (f.getLastModificationTime()),
                    8, 30, w - 16, 16, juce::Justification::centredLeft, true);
        g.setColour (juce::Colour (0xff383838));
        g.fillRect (0, h - 1, w, 1);
    }
    void listBoxItemClicked (int row, const juce::MouseEvent&) override
    {
        if (row < 0 || row >= (int) recents.size()) return;
        juce::File f (recents[(size_t) row]);
        if (! f.existsAsFile())
        {
            removeRecentSongFile (f);
            refreshRecents();
            return;
        }
        if (onOpenSong != nullptr) onOpenSong (f, juce::File());
    }

    void buttonClicked (juce::Button* b) override
    {
        if (b == &newButton)
        {
            if (onNewSong != nullptr) onNewSong();
        }
        else if (b == &openButton)
        {
            auto chooser = std::make_shared<juce::FileChooser> ("Open song",
                juce::File::getSpecialLocation (juce::File::userDocumentsDirectory), "*.sdaw");
            chooser->launchAsync (juce::FileBrowserComponent::canSelectFiles,
                [this, chooser] (const juce::FileChooser& fc)
                {
                    juce::File f = fc.getResult();
                    if (f != juce::File() && onOpenSong != nullptr) onOpenSong (f, juce::File());
                });
        }
        else if (b == &refreshButton)
        {
            startFeedFetch();
        }
        else
        {
            for (auto& row : recoveryRows)
            {
                if (b == row->recoverButton.get())
                {
                    if (onOpenSong != nullptr) onOpenSong (row->autosaveFile, row->projectFile);
                    return;
                }
                if (b == row->discardButton.get())
                {
                    row->autosaveFile.deleteFile();
                    rebuildRecoveryRows();
                    resized();
                    repaint();
                    return;
                }
            }
        }
    }

private:
    struct RecoveryRow
    {
        juce::File autosaveFile;
        juce::File projectFile; // empty = the song was never saved
        std::unique_ptr<juce::Label> label;
        std::unique_ptr<juce::TextButton> recoverButton, discardButton;
    };
    void rebuildRecoveryRows()
    {
        recoveryRows.clear();
        auto addRow = [this] (const juce::File& autosave, const juce::File& project)
        {
            auto row = std::make_unique<RecoveryRow>();
            row->autosaveFile = autosave;
            row->projectFile = project;
            row->label = std::make_unique<juce::Label>();
            row->label->setText ("Recovered: " + (project == juce::File() ? juce::String ("Untitled")
                                   : project.getFileNameWithoutExtension()), juce::dontSendNotification);
            row->label->setFont (14.0f);
            row->label->setColour (juce::Label::textColourId, juce::Colour (0xffe8e8e8));
            addAndMakeVisible (row->label.get());
            row->recoverButton = std::make_unique<juce::TextButton> ("Recover");
            row->recoverButton->setLookAndFeel (&ghostLook);
            row->recoverButton->addListener (this);
            addAndMakeVisible (row->recoverButton.get());
            row->discardButton = std::make_unique<juce::TextButton> ("Discard");
            row->discardButton->setLookAndFeel (&ghostLook);
            row->discardButton->addListener (this);
            addAndMakeVisible (row->discardButton.get());
            recoveryRows.push_back (std::move (row));
        };
        juce::File untitled = getUntitledAutosaveFile();
        if (untitled.existsAsFile()) addRow (untitled, juce::File());
        for (auto& path : getRecentSongFiles())
        {
            juce::File project (path);
            juce::File autosave = getAutosaveFileFor (project);
            if (autosave.existsAsFile() && autosave.getLastModificationTime() > project.getLastModificationTime())
                addRow (autosave, project);
        }
        recoveryLabel.setText (recoveryRows.empty() ? "" : "RECOVERED", juce::dontSendNotification);
        recoveryLabel.setFont (juce::Font (12.0f, juce::Font::bold));
        recoveryLabel.setColour (juce::Label::textColourId, juce::Colour (0xff9a9a9a));
        addAndMakeVisible (recoveryLabel);
    }
    void refreshRecents()
    {
        recents.clear();
        for (auto& path : getRecentSongFiles())
            if (juce::File (path).existsAsFile()) recents.add (path);
        recentEmptyLabel.setVisible (recents.isEmpty());
        recentList.updateContent();
        recentList.repaint();
    }
    // SoundCloud feed: cached rows render at once, then a background fetch
    // refreshes them in place. Offline shows cached rows + one quiet line.
    void loadFeedCache()
    {
        auto cacheFile = getSoundCloudCacheFile();
        if (! cacheFile.existsAsFile()) return;
        feedModel->tracks = parseSoundCloudTracks (cacheFile.loadFileAsString());
        loadSoundCloudArtwork (feedModel->tracks);
        feedList.updateContent();
        feedList.repaint();
    }
    void startFeedFetch()
    {
        if (feedFetching.exchange (true)) return;
        updateFeedStatus();
        juce::Component::SafePointer<StartPageComponent> safe (this);
        std::thread ([safe]()
        {
            juce::Array<SoundCloudTrack> tracks;
            bool fromCache = false;
            if (! fetchSoundCloudTracks (tracks))
            {
                auto cacheFile = getSoundCloudCacheFile();
                if (cacheFile.existsAsFile())
                {
                    tracks = parseSoundCloudTracks (cacheFile.loadFileAsString());
                    fromCache = ! tracks.isEmpty();
                }
            }
            loadSoundCloudArtwork (tracks);
            juce::MessageManager::callAsync ([safe, tracks, fromCache]() mutable
            {
                if (auto* p = safe.getComponent())
                    p->applyFeedTracks (std::move (tracks), fromCache);
            });
        }).detach();
    }
    void applyFeedTracks (juce::Array<SoundCloudTrack> tracks, bool fromCache)
    {
        feedFetching = false;
        feedOffline = fromCache;
        feedModel->tracks = std::move (tracks);
        feedList.updateContent();
        feedList.repaint();
        updateFeedStatus();
        resized();
    }
    void updateFeedStatus()
    {
        if (feedModel == nullptr) return;
        if (feedModel->tracks.isEmpty())
        {
            feedStatusLabel.setVisible (true);
            feedStatusLabel.setText (feedFetching ? "Loading" : "Offline", juce::dontSendNotification);
        }
        else if (feedOffline)
        {
            feedStatusLabel.setVisible (true);
            feedStatusLabel.setText ("Offline — cached", juce::dontSendNotification);
        }
        else
        {
            feedStatusLabel.setVisible (false);
        }
    }

    juce::AudioDeviceManager& deviceManager; // kept for the ctor signature; audio config lives in Options now
    std::function<void()> onNewSong;
    std::function<void (const juce::File&, const juce::File&)> onOpenSong;
    StartPageButtonLookAndFeel filledLook, ghostLook;
    juce::Label recentLabel, feedLabel;
    juce::Label recoveryLabel, versionLabel;
    juce::Label recentEmptyLabel, feedStatusLabel;
    juce::TextButton newButton, openButton;
    HoverListBox recentList, feedList;
    FeedPanel feedPanel;
    RefreshIconButton refreshButton;
    std::unique_ptr<SoundCloudFeedModel> feedModel;
    juce::StringArray recents;
    std::vector<std::unique_ptr<RecoveryRow>> recoveryRows;
    std::atomic<bool> feedFetching { false };
    bool feedOffline = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StartPageComponent)
};

//==============================================================================
class MainWindow : public juce::DocumentWindow
{
public:
    MainWindow (juce::String name)
        : DocumentWindow (name, juce::Colours::darkgrey, DocumentWindow::allButtons)
    {
        setUsingNativeTitleBar (true);
        deviceManager.initialiseWithDefaultDevices (0, 2);
        showStartPage();
        setResizable (true, true);
        centreWithSize (1200, 780);
        setVisible (true);
    }

    void showStartPage()
    {
        setContentOwned (new StartPageComponent (deviceManager,
            [this] { openNewSong(); },
            [this] (const juce::File& f, const juce::File& p) { openSongFile (f, p); }), true);
        setName ("SimpleDAW v" + juce::JUCEApplication::getInstance()->getApplicationVersion());
    }
    void openNewSong()
    {
        auto* song = new MainComponent (deviceManager);
        song->setOnRequestCloseSong ([this] { showStartPage(); });
        setContentOwned (song, true);
        setName ("Untitled - SimpleDAW v" + juce::JUCEApplication::getInstance()->getApplicationVersion());
    }
    void openSongFile (const juce::File& file, const juce::File& useAsProjectFile = juce::File())
    {
        // Copy first: setContentOwned below deletes the start page, which owns
        // the recovery row these references point into (Recover crash fix).
        juce::File fileToOpen = file;
        juce::File projectToUse = useAsProjectFile;
        auto* song = new MainComponent (deviceManager);
        song->setOnRequestCloseSong ([this] { showStartPage(); });
        setContentOwned (song, true);
        if (! song->loadProjectFromFile (fileToOpen, projectToUse))
        {
            juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::WarningIcon, "Open failed",
                "That file could not be opened as a SimpleDAW song.");
            showStartPage();
        }
    }

    void closeButtonPressed() override
    {
        if (auto* song = dynamic_cast<MainComponent*> (getContentComponent()))
        {
            song->withSavedCheck ([this] { juce::JUCEApplication::getInstance()->systemRequestedQuit(); });
            return;
        }
        juce::JUCEApplication::getInstance()->systemRequestedQuit();
    }

private:
    juce::AudioDeviceManager deviceManager;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MainWindow)
};

//==============================================================================
class SimpleDAWApplication : public juce::JUCEApplication
{
public:
    const juce::String getApplicationName() override { return "SimpleDAW"; }
    const juce::String getApplicationVersion() override { return "3.2.2"; }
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
