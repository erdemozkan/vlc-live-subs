-- Live AI Subtitles — VLC Extension (v1.2.3)
-- Talks to the local on-demand `vlc-live-subs` background service (Whisper + Silero VAD +
-- NLLB-200 / TranslateGemma-4B wgpu). Injects multiple synced tx3g subtitle tracks directly
-- into VLC's native Subtitles -> Sub Track menu with non-blocking model downloads & live % on video.

local dlg = nil
local input_url = nil
local input_proxy = nil
local input_delay = nil
local dd_src_lang = nil
local dd_audio = nil
local input_langs = nil
local dd_engine = nil
local lbl_status = nil
local last_health = nil

local ENGINES = {
    {
        id = 1,
        translator = "llm",
        llm_model = "translategemma-4b",
        cache_key = "translategemma_4b_cached",
        size_hint = "~2.3 GB",
        base_label = "TranslateGemma-4B (Idiomatic AI — Best Quality)"
    },
    {
        id = 2,
        translator = "nllb",
        llm_model = "",
        cache_key = "nllb_cached",
        size_hint = "~616 MB",
        base_label = "NLLB-200 INT8 (Fast and Lightweight CPU)"
    },
    {
        id = 3,
        translator = "llm",
        llm_model = "gemma3-1b",
        cache_key = "gemma3_1b_cached",
        size_hint = "~806 MB",
        base_label = "Gemma-3-1B (Compact GPU LLM)"
    },
}

-- Every language in src/languages.rs, in alphabetical order (a test there compares the two lists).
-- The saved choice is the id, so never renumber: give a new language the next free id.
local SRC_LANGS = {
    { id = 1,  code = "auto", label = "Auto-detect" },
    { id = 11, code = "ar",   label = "Arabic (ar)" },
    { id = 42, code = "hy",   label = "Armenian (hy)" },
    { id = 40, code = "az",   label = "Azerbaijani (az)" },
    { id = 37, code = "bn",   label = "Bengali (bn)" },
    { id = 31, code = "bg",   label = "Bulgarian (bg)" },
    { id = 35, code = "ca",   label = "Catalan (ca)" },
    { id = 10, code = "zh",   label = "Chinese (zh)" },
    { id = 32, code = "hr",   label = "Croatian (hr)" },
    { id = 26, code = "cs",   label = "Czech (cs)" },
    { id = 23, code = "da",   label = "Danish (da)" },
    { id = 14, code = "nl",   label = "Dutch (nl)" },
    { id = 2,  code = "en",   label = "English (en)" },
    { id = 24, code = "fi",   label = "Finnish (fi)" },
    { id = 6,  code = "fr",   label = "French (fr)" },
    { id = 41, code = "ka",   label = "Georgian (ka)" },
    { id = 3,  code = "de",   label = "German (de)" },
    { id = 25, code = "el",   label = "Greek (el)" },
    { id = 29, code = "he",   label = "Hebrew (he)" },
    { id = 17, code = "hi",   label = "Hindi (hi)" },
    { id = 28, code = "hu",   label = "Hungarian (hu)" },
    { id = 18, code = "id",   label = "Indonesian (id)" },
    { id = 4,  code = "it",   label = "Italian (it)" },
    { id = 8,  code = "ja",   label = "Japanese (ja)" },
    { id = 9,  code = "ko",   label = "Korean (ko)" },
    { id = 36, code = "ms",   label = "Malay (ms)" },
    { id = 22, code = "no",   label = "Norwegian (no)" },
    { id = 30, code = "fa",   label = "Persian (fa)" },
    { id = 16, code = "pl",   label = "Polish (pl)" },
    { id = 13, code = "pt",   label = "Portuguese (pt)" },
    { id = 27, code = "ro",   label = "Romanian (ro)" },
    { id = 12, code = "ru",   label = "Russian (ru)" },
    { id = 33, code = "sr",   label = "Serbian (sr)" },
    { id = 34, code = "sk",   label = "Slovak (sk)" },
    { id = 5,  code = "es",   label = "Spanish (es)" },
    { id = 43, code = "sw",   label = "Swahili (sw)" },
    { id = 21, code = "sv",   label = "Swedish (sv)" },
    { id = 44, code = "tl",   label = "Tagalog (tl)" },
    { id = 39, code = "ta",   label = "Tamil (ta)" },
    { id = 20, code = "th",   label = "Thai (th)" },
    { id = 7,  code = "tr",   label = "Turkish (tr)" },
    { id = 15, code = "uk",   label = "Ukrainian (uk)" },
    { id = 38, code = "ur",   label = "Urdu (ur)" },
    { id = 19, code = "vi",   label = "Vietnamese (vi)" },
}

function descriptor()
    return {
        title = "Live AI Subtitles",
        version = "1.2.3",
        author = "vlc-live-subs",
        shortdesc = "Live multilingual AI subtitles (TranslateGemma-4B or NLLB-200)",
        description = "On-demand live multilingual subtitles injected natively into VLC's Subtitles -> Sub Track menu.",
        capabilities = {}
    }
end

local function url_encode(str)
    if not str then return "" end
    str = string.gsub(str, "\n", "\r\n")
    str = string.gsub(str, "([^%w%-_%.~])", function(c)
        return string.format("%%%02X", string.byte(c))
    end)
    return str
end

local function current_media_uri()
    local item = vlc.input.item()
    if item then
        return item:uri() or ""
    end
    return ""
end

local function is_local_media(uri)
    return string.sub(uri, 1, 7) == "file://" or string.sub(uri, 1, 1) == "/" or string.match(uri, "^%a:[/\\]") ~= nil
end

-- Audio tracks of the video file VLC is playing, in the file's order: their names, and which one
-- is on. Empty for web streams and when VLC cannot tell.
local function vlc_audio_tracks()
    local names, current = {}, nil
    if not is_local_media(current_media_uri()) then return names, current end
    pcall(function()
        local input = vlc.object.input()
        if not input then return end
        local ids, labels = vlc.var.get_list(input, "audio-es")
        local on = vlc.var.get(input, "audio-es")
        for i, id in ipairs(ids) do
            if id >= 0 then -- -1 is VLC's own "Disable" entry
                table.insert(names, tostring(labels[i] or ""))
                if id == on then current = #names end
            end
        end
    end)
    return names, current
end

-- Entry 1 follows VLC; entry n + 1 is audio track n.
local function fill_audio_dropdown()
    dd_audio:clear()
    dd_audio:add_value("Same as playing in VLC", 1)
    local names = vlc_audio_tracks()
    if #names > 1 then
        for i, name in ipairs(names) do
            dd_audio:add_value(string.format("%d: %s", i, name), i + 1)
        end
    end
end

-- The audio track number to ask the service for, or nil to leave the choice to it.
local function wanted_audio_track(src)
    if src ~= current_media_uri() then return nil end
    local names, current = vlc_audio_tracks()
    if #names < 2 then return nil end
    local entry = dd_audio:get_value() -- on its own line: VLC returns the entry's text as well
    local picked = (tonumber(entry) or 1) - 1
    if picked >= 1 and picked <= #names then return picked end
    return current
end

local function lookup_item(tbl, selected_id)
    for _, item in ipairs(tbl) do
        if item.id == selected_id then
            return item
        end
    end
    return tbl[1]
end

local function json_bool(raw, field)
    return string.find(raw, "\"" .. field .. "\":true", 1, true) ~= nil
end

local function json_string(raw, field)
    local pat = "\"" .. field .. "\":\"([^\"]*)\""
    return string.match(raw, pat)
end

local MANUAL_URL = "https://bristolwrites.com/vlclivesubs/manual/"
local MAX_LANGS = 3

-- Settings are remembered between sessions in VLC's own user data folder.
local function settings_path()
    local ok, dir = pcall(function() return vlc.config.userdatadir() end)
    if not ok or not dir or dir == "" then return nil end
    return dir .. "/live_subs_settings.txt"
end

local function load_settings()
    local out = {}
    local path = settings_path()
    if not path then return out end
    local f = io.open(path, "r")
    if not f then return out end
    for line in f:lines() do
        local k, v = string.match(line, "^([%w_]+)=(.*)$")
        if k then out[k] = v end
    end
    f:close()
    return out
end

local function save_settings(t)
    local path = settings_path()
    if not path then return end
    local f = io.open(path, "w")
    if not f then return end
    for k, v in pairs(t) do
        f:write(k .. "=" .. tostring(v) .. "\n")
    end
    f:close()
end

-- "orig, EN,tr" -> "orig,en,tr" plus how many translated languages it asks for.
local function clean_langs(raw)
    local seen, list, count = {}, {}, 0
    for tok in string.gmatch(string.lower(raw or ""), "[^,%s;]+") do
        if not seen[tok] then
            seen[tok] = true
            table.insert(list, tok)
            if tok ~= "orig" then count = count + 1 end
        end
    end
    return table.concat(list, ","), count
end

local function fetch_service_health(base_url)
    local ok, s = pcall(function()
        return vlc.stream(base_url .. "/health")
    end)
    if not ok or not s then
        return { online = false }
    end
    local raw = s:readline() or ""
    if string.find(raw, "\"ok\"", 1, true) == nil then
        return { online = false }
    end
    return {
        online = true,
        whisper_cached = json_bool(raw, "whisper_cached"),
        vad_cached = json_bool(raw, "vad_cached"),
        nllb_cached = json_bool(raw, "nllb_cached"),
        translategemma_4b_cached = json_bool(raw, "translategemma_4b_cached"),
        gemma3_1b_cached = json_bool(raw, "gemma3_1b_cached"),
        setup_active = json_bool(raw, "setup_active"),
        setup_status = json_string(raw, "setup_status"),
        preferred_langs = json_string(raw, "preferred_langs"),
    }
end

local function engine_dropdown_label(item, h)
    if h and h.online then
        if h[item.cache_key] then
            return item.base_label .. " [Ready - Cached]"
        else
            return item.base_label .. " [" .. item.size_hint .. " auto-download on 1st use]"
        end
    end
    return item.base_label .. " (" .. item.size_hint .. ")"
end

local function format_health_banner(h)
    if not h or not h.online then
        return "Background service offline on 127.0.0.1:8787 — run the VLC Live Subtitles installer once."
    end
    if h.setup_status and h.setup_status ~= "" then
        return h.setup_status
    end
    local speech_state = h.whisper_cached and "Speech AI cached" or "Speech AI (~182 MB) auto-downloads on 1st use"
    if h.translategemma_4b_cached or h.nllb_cached or h.gemma3_1b_cached then
        return "Service Ready (" .. speech_state .. "). Video starts immediately; switch languages anytime via Subtitles -> Sub Track (or press S on Mac, V on Windows/Linux)."
    end
    return "Service Ready (" .. speech_state .. "). First time you start translation, video plays immediately while live % download progress shows right on screen!"
end

function activate()
    dlg = vlc.dialog("Live AI Subtitles")
    local saved = load_settings()
    last_health = fetch_service_health(saved.proxy or "http://127.0.0.1:8787")
    -- Languages: last used here, else the ones picked during setup, else en,tr,es.
    local start_langs = saved.langs
    if not start_langs or start_langs == "" then
        if last_health.preferred_langs and last_health.preferred_langs ~= "" then
            start_langs = "orig," .. last_health.preferred_langs
        else
            start_langs = "orig,en,tr,es"
        end
    end

    dlg:add_label("Media URL (auto-filled from active VLC stream/file):", 1, 1, 2, 1)
    input_url = dlg:add_text_input(current_media_uri(), 1, 2, 2, 1)

    dlg:add_label("Spoken Audio Language:", 1, 3, 1, 1)
    dd_src_lang = dlg:add_dropdown(2, 3, 1, 1)
    -- The saved choice goes first so the dropdown opens on it.
    local saved_src = tonumber(saved.src_lang_id)
    local saved_src_item = saved_src and lookup_item(SRC_LANGS, saved_src)
    if saved_src_item then dd_src_lang:add_value(saved_src_item.label, saved_src_item.id) end
    for _, item in ipairs(SRC_LANGS) do
        if not saved_src_item or item.id ~= saved_src_item.id then
            dd_src_lang:add_value(item.label, item.id)
        end
    end

    dlg:add_label("Audio Track:", 1, 4, 1, 1)
    dd_audio = dlg:add_dropdown(2, 4, 1, 1)
    fill_audio_dropdown()

    dlg:add_label("Subtitle Tracks (up to 3 + orig):", 1, 5, 1, 1)
    input_langs = dlg:add_text_input(start_langs, 2, 5, 1, 1)

    dlg:add_label("AI Translation Engine:", 1, 6, 1, 1)
    dd_engine = dlg:add_dropdown(2, 6, 1, 1)
    local saved_eng = tonumber(saved.engine_id)
    local saved_eng_item = saved_eng and lookup_item(ENGINES, saved_eng)
    if saved_eng_item then dd_engine:add_value(engine_dropdown_label(saved_eng_item, last_health), saved_eng_item.id) end
    for _, item in ipairs(ENGINES) do
        if not saved_eng_item or item.id ~= saved_eng_item.id then
            dd_engine:add_value(engine_dropdown_label(item, last_health), item.id)
        end
    end

    dlg:add_label("Sync Delay Buffer (ms):", 1, 7, 1, 1)
    input_delay = dlg:add_text_input(saved.delay_ms or "7000", 2, 7, 1, 1)

    dlg:add_label("Local Service Address:", 1, 8, 1, 1)
    input_proxy = dlg:add_text_input(saved.proxy or "http://127.0.0.1:8787", 2, 8, 1, 1)

    dlg:add_button("Start Live Subtitles", start_proxy, 1, 9, 1, 1)
    dlg:add_button("Refresh URL and Progress", refresh_url, 2, 9, 1, 1)

    lbl_status = dlg:add_label(format_health_banner(last_health), 1, 10, 2, 1)
    dlg:add_label('<a href="' .. MANUAL_URL .. '">User manual: which model to pick, languages, switching subtitles</a>', 1, 11, 2, 1)
end

function refresh_url()
    if input_url then
        local cur = current_media_uri()
        if cur and cur ~= "" then
            input_url:set_text(cur)
        end
    end
    if dd_audio then fill_audio_dropdown() end
    if lbl_status and input_proxy then
        last_health = fetch_service_health(input_proxy:get_text())
        lbl_status:set_text(format_health_banner(last_health))
    end
end

function start_proxy()
    local src = input_url:get_text()
    local base = input_proxy:get_text()
    local delay = tonumber(input_delay:get_text()) or 7000
    local src_item = lookup_item(SRC_LANGS, dd_src_lang:get_value())
    local eng_item = lookup_item(ENGINES, dd_engine:get_value())
    local langs, lang_count = clean_langs(input_langs:get_text())
    if langs == "" then
        langs = "orig,en,tr,es"
        lang_count = 3
    end
    if lang_count > MAX_LANGS then
        lbl_status:set_text(string.format(
            "Please pick at most %d translated languages (you have %d), e.g. orig,en,tr,es. More would fall behind the speech.",
            MAX_LANGS, lang_count
        ))
        return
    end
    input_langs:set_text(langs)
    save_settings({
        langs = langs,
        src_lang_id = dd_src_lang:get_value(),
        engine_id = dd_engine:get_value(),
        delay_ms = tostring(delay),
        proxy = base,
    })

    if not src or src == "" then
        lbl_status:set_text("No media URL detected. Play a stream/file first or paste a URL above.")
        return
    end

    if string.find(src, base, 1, true) == 1 then
        lbl_status:set_text("Already playing through Live AI Subtitles!")
        return
    end

    local realtime = "false"
    if is_local_media(src) then
        realtime = "true"
    end

    local proxied = string.format(
        "%s/stream.mp4?url=%s&delay_ms=%d&realtime=%s&src_lang=%s&langs=%s&translator=%s",
        base,
        url_encode(src),
        delay,
        realtime,
        url_encode(src_item.code),
        url_encode(langs),
        url_encode(eng_item.translator)
    )
    if eng_item.llm_model and eng_item.llm_model ~= "" then
        proxied = proxied .. "&llm_model=" .. url_encode(eng_item.llm_model)
    end

    local audio_track = wanted_audio_track(src)
    if audio_track then
        proxied = proxied .. "&audio_track=" .. audio_track
    end

    last_health = fetch_service_health(base)
    local is_cached = last_health and last_health.online and last_health[eng_item.cache_key] and last_health.whisper_cached
    if is_cached then
        lbl_status:set_text(string.format(
            "Starting [%s] (models cached — instant offline mode). Switch languages via Subtitles -> Sub Track (or press S on Mac, V on Windows/Linux).",
            langs
        ))
    else
        lbl_status:set_text(string.format(
            "Video starting immediately! Downloading %s in background — watch live %% progress as subtitles right on the video!",
            eng_item.size_hint
        ))
    end

    vlc.playlist.add({
        {
            path = proxied,
            name = string.format("Live AI Subtitles [%s]", langs),
            -- The stream may carry all of a video's audio tracks. No preferred language here, so
            -- that VLC starts with the one marked as default: the one the subtitles are made from.
            options = { "sub-track=0", "audio-language=" }
        }
    })
end

function deactivate()
    if dlg then
        dlg:delete()
        dlg = nil
    end
end

function close()
    vlc.deactivate()
end
