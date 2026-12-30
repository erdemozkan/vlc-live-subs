# VLC Live AI Subtitles: User Manual

Live subtitles for any stream or video file in VLC, made on your own computer. Nothing is sent to the internet.

- [1. What your computer needs](#1-what-your-computer-needs)
- [2. Which AI model to pick](#2-which-ai-model-to-pick)
- [3. First run: the AI models download once](#3-first-run-the-ai-models-download-once)
- [4. Choosing your languages (up to 3)](#4-choosing-your-languages-up-to-3)
- [5. One language is the fastest](#5-one-language-is-the-fastest)
- [6. Opening the extension and changing its settings](#6-opening-the-extension-and-changing-its-settings)
- [7. Switching subtitle languages while you watch](#7-switching-subtitle-languages-while-you-watch)
- [8. Video files](#8-video-files)
- [9. Troubleshooting](#9-troubleshooting)

---

## 1. What your computer needs

| | Minimum (works) | Recommended (smooth with 3 languages) |
|---|---|---|
| **Computer** | 64-bit, 4-core processor from 2018 or newer, with AVX2 (most have it; some Pentium and Celeron models don't) | Apple Silicon Mac (M1 or newer), or a PC with a graphics card |
| **Memory (RAM)** | 8 GB | 16 GB |
| **Graphics** | Not needed with the NLLB engine | Apple Silicon, or a graphics card with 4 GB+ of its own memory (DirectX 12 or Vulkan) |
| **Free disk space** | 2 GB | 5 GB (room for two engines) |
| **System** | macOS 11+, Windows 10/11 (64-bit), Linux (x86-64 or ARM64) | |
| **VLC** | VLC 3.0 or newer | |
| **Internet** | Only once, to download the AI models | |

Measured on an Apple M3 with 16 GB, using TranslateGemma-4B with English, Turkish and Spanish:
- **Two live streams at once** ran smoothly for 5 minutes, with no frozen video.
- **A Spanish video file** showed 36 of 39 sentences in sync, in both English and Turkish.
- **Speech recognition** took about 0.7 s per chunk of speech.

Older or smaller computers should use fewer languages or a lighter engine; see the next two sections.

## 2. Which AI model to pick

Pick the engine in the extension's **AI Translation Engine** list.

| Your computer | Engine | Languages |
|---|---|---|
| Apple Silicon Mac with 16 GB+, or a PC with a graphics card with 6 GB+ | **TranslateGemma-4B** (best quality) | up to 3 |
| Apple Silicon Mac with 8 GB, or a graphics card with 4 GB | **TranslateGemma-4B** with **1 language**, or **NLLB-200** for 2–3 | 1, or 2–3 with NLLB |
| No graphics card, older laptop, or the video stutters | **NLLB-200** (fast, runs on the processor) | 1–2 |
| Low memory but you want an AI chat-style model | **Gemma-3-1B** | 1 only |

What we saw in tests:

| Engine | Download | Speed | Quality |
|---|---|---|---|
| **TranslateGemma-4B** | ~2.3 GB | ~2.5 s per sentence for 1 language, 4–5 s for 3 | Best: natural sentences, handles idioms |
| **NLLB-200** | ~616 MB | Fastest; easily keeps up with 3 languages | Good, more literal |
| **Gemma-3-1B** | ~806 MB | Fast | Weakest: sometimes answers in the wrong language. Use for 1 language only |

**Speech recognition** (Whisper "small") works with every engine and needs no choice from you.

## 3. First run: the AI models download once

The AI models are not inside the installer. They download the first time they are needed, then stay on your computer and work offline.

1. **During setup:** the installer downloads the speech model (about **182 MB**), plus FFmpeg if your computer doesn't have it. A progress bar shows how far it is. On Mac and Windows you can also choose a full preload, which downloads TranslateGemma-4B as well.
2. **The first time you click Start with a translation engine,** that engine downloads:
   - TranslateGemma-4B: about **2.3 GB**
   - NLLB-200: about **616 MB**
   - Gemma-3-1B: about **806 MB**

   The video starts playing straight away, and the download progress shows as a subtitle on the video. For example: `[AI Setup] Downloading TranslateGemma-4B: 42% (985 / 2350 MB)`. Translated subtitles take over when the download is done.
3. **After that,** the engine list shows **[Ready - Cached]** next to each engine that is already downloaded. No internet is needed any more.

Keep the computer awake and online during the first download. If it is interrupted, it continues where it stopped the next time you click Start.

## 4. Choosing your languages (up to 3)

### During setup

Setup asks: **"Which languages should subtitles be translated into? Pick up to 3."**

- **Mac (.dmg):** a window asks for the languages after you choose Fast Install or Full Preload.
- **Windows (setup .exe):** a **Subtitle languages** page in the setup wizard.
- **Terminal (`install.sh` or `install.ps1`):** the question appears in the terminal; press Enter to keep the suggestion.
- **Linux .deb:** this installer can't ask. Run `vlc-live-subs --install` afterwards, or set the languages in the extension.

Type the language codes separated by commas, for example `en,tr,es`. These codes work during setup and in the extension:

#### All 43 languages

| Code | Language | Code | Language | Code | Language |
|---|---|---|---|---|---|
| `ar` | Arabic | `de` | German | `ru` | Russian |
| `hy` | Armenian | `el` | Greek | `sr` | Serbian |
| `az` | Azerbaijani | `he` | Hebrew | `sk` | Slovak |
| `bn` | Bengali | `hi` | Hindi | `es` | Spanish |
| `bg` | Bulgarian | `hu` | Hungarian | `sw` | Swahili |
| `ca` | Catalan | `id` | Indonesian | `sv` | Swedish |
| `zh` | Chinese | `it` | Italian | `tl` | Tagalog |
| `hr` | Croatian | `ja` | Japanese | `ta` | Tamil |
| `cs` | Czech | `ko` | Korean | `th` | Thai |
| `da` | Danish | `ms` | Malay | `tr` | Turkish |
| `nl` | Dutch | `no` | Norwegian | `uk` | Ukrainian |
| `en` | English | `fa` | Persian | `ur` | Urdu |
| `fi` | Finnish | `pl` | Polish | `vi` | Vietnamese |
| `fr` | French | `pt` | Portuguese |  |  |
| `ka` | Georgian | `ro` | Romanian |  |  |

English, Turkish and Spanish are tested the most. The extension's **Spoken Audio Language** list has the same languages.

The extension starts with these languages. Run setup again at any time to change them, or give them directly: `vlc-live-subs --install --subtitle-langs en,tr`.

### In the extension

The **Subtitle Tracks** field holds the same list with `orig` in front, for example `orig,en,tr,es`:

- `orig` is a track with the words as spoken, without translation. It costs almost nothing.
- Then add **up to 3** languages to translate into. The extension refuses more than 3, because each extra language adds translation time to every sentence and most computers would fall behind the speech.
- A language that matches the spoken language costs nothing either. For an English stream, `en` simply repeats what is said.

The extension remembers what you used last time.

## 5. One language is the fastest

Every sentence is translated into every language on the list, one after another. One language means the least work, so subtitles arrive sooner and the computer stays cooler:

- **Fastest:** `orig,tr` gives the original words plus Turkish.
- **Balanced:** `orig,en,tr` gives two translations.
- **Most:** `orig,en,tr,es`. Needs the recommended computer with TranslateGemma, or use NLLB.

If subtitles come late, have gaps, or the fan gets loud: first remove languages, then try NLLB-200.

## 6. Opening the extension and changing its settings

1. Play a stream or a video file in VLC.
2. Open the extension:
   - **Mac:** menu **VLC → Extensions → Live AI Subtitles**
   - **Windows and Linux:** menu **View → Live AI Subtitles**
3. The **Live AI Subtitles** window opens:

| Setting | What it does |
|---|---|
| **Media URL** | Filled in from what VLC is playing. You can also paste a stream address. |
| **Spoken Audio Language** | Leave on **Auto-detect**, or pick the language that is spoken. Picking it avoids wrong guesses on short phrases. If the language isn't in the list, use **Auto-detect**. |
| **Audio Track** | For video files with several audio tracks. **Same as playing in VLC** uses the one you hear, so pick it in VLC (**Audio → Audio Track**) first, or choose a track from this list. Playback starts with the track the subtitles are made from. |
| **Subtitle Tracks** | `orig` plus up to 3 languages (see section 4). |
| **AI Translation Engine** | TranslateGemma-4B, NLLB-200 or Gemma-3-1B (see section 2). |
| **Sync Delay Buffer (ms)** | How far the video is held back so subtitles can be ready on time. 7000 (7 s) is right for most. Use 10000 on a slower computer. |
| **Local Service Address** | Leave as `http://127.0.0.1:8787`. |

4. Click **Start Live Subtitles**. VLC restarts the video through the subtitle helper.

**To change settings later:** open the extension again (step 2), change what you need, and click **Start Live Subtitles** again.

If the extension is missing from the menu, quit VLC completely and open it again. If it is still missing, run the installer again.

## 7. Switching subtitle languages while you watch

All your languages are ready at the same time as separate subtitle tracks. You can switch between them at any moment without stopping the video.

> **The Subtitle Track menu stays greyed out until you start Live Subtitles.** A video opened the normal way has no Live AI tracks. First click **Start Live Subtitles** in the extension (section 6). VLC then restarts the video as *Live AI Subtitles [orig,en,…]*, and the tracks appear in the menu.


- **Mac:** menu **Subtitles → Subtitle Track →** pick **Live AI (Turkish)**, for example. Or press **S** to step through the tracks.
- **Windows and Linux:** menu **Subtitle → Sub Track →** pick a track. Or press **V** to step through them.
- **Windows and Linux, quick way:** right-click the video, then **Subtitle → Sub Track**.

The tracks are named after their language, for example **Live AI (English) - [English]**. **Live AI (Original - as spoken)** shows the original words.

**Video files with several audio tracks:** you can switch what you hear at any time in **Audio → Audio Track**. The subtitles keep following the track they were started with. To make them from another one, start them again on the original video.

[![Switching subtitle languages in VLC: Subtitles → Subtitle Track → Live AI (English)](assets/switch-languages.jpg)](https://bristolwrites.com/vlclivesubs/img/switch-languages.mp4)

▶ [Watch the 27-second clip](https://bristolwrites.com/vlclivesubs/img/switch-languages.mp4): live subtitles switching from Spanish to English to Turkish.

## 8. Video files

Live AI Subtitles also works with video files on your computer:

- Subtitles appear only when they are **in sync** with the picture. A subtitle that would come late is left out.
- The first 20–30 seconds may have no subtitles while the AI models load. After that, the helper reads the speech ahead of the picture, and subtitles keep up.
- You can't skip forward or back while live subtitles are on, and the video always starts from the beginning: VLC receives it as a live stream.
- With 3 languages, a sentence is sometimes skipped to stay in sync. Fewer languages means fewer skips.

## 9. Troubleshooting

| Problem | What to do |
|---|---|
| *"Background service offline"* in the extension | Run the installer again. It restarts the helper. |
| *"This computer's processor is too old"* | The processor lacks AVX2 (Intel/AMD) or dot-product instructions (ARM), which speech recognition needs. |
| Setup says a download failed | Everything else is installed. Press **Start Live Subtitles** in VLC to try the download again, and check your firewall and free disk space. |
| Subtitle Track menu greyed out | Live Subtitles isn't running for this video yet: open the extension and click **Start Live Subtitles**. |
| No subtitles at first | Normal for the first seconds, or while a model downloads (progress shows on the video). |
| Subtitles late or with gaps | Use fewer languages (section 5), then try NLLB-200. On live streams, raise the delay to 10000. |
| Wrong language recognised | Set **Spoken Audio Language** instead of Auto-detect. |
| Only one audio track is left in VLC's menu during live subtitles | Web streams always carry one. A video file keeps all its tracks, unless one of them starts later than the others or can't be converted. |
| Subtitles come from the wrong audio track | Open the original video again, open the extension, pick the track under **Audio Track** and click **Start Live Subtitles**. If the list is empty, click **Refresh URL and Progress** while the video plays. |
| Video stutters | Close other heavy apps, use fewer languages, or switch to NLLB-200. |
| Remove everything | Mac and Linux: `vlc-live-subs --uninstall`. Windows: Settings → Apps → VLC Live AI Subtitles → Uninstall. |

Questions or problems: [open an issue on GitHub](https://github.com/erdemozkan/vlc-live-subs/issues).
