-- Live AI Subtitles — VLC Extension (v1.2.2)
-- Talks to the local on-demand `vlc-live-subs` background service (Whisper + Silero VAD +
-- NLLB-200 / TranslateGemma-4B wgpu). Injects multiple synced tx3g subtitle tracks directly
-- into VLC's native Subtitles -> Sub Track menu with non-blocking model downloads & live % on video.

local dlg = nil
local input_url = nil
local input_proxy = nil
local initial_proxy = nil
local input_delay = nil
local dd_src_lang = nil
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

local SRC_LANGS = {
    { id = 1,  code = "auto", label = "Auto-detect" },
    { id = 2,  code = "en",   label = "English (en)" },
    { id = 3,  code = "de",   label = "German (de)" },
    { id = 4,  code = "it",   label = "Italian (it)" },
    { id = 5,  code = "es",   label = "Spanish (es)" },
    { id = 6,  code = "fr",   label = "French (fr)" },
    { id = 7,  code = "tr",   label = "Turkish (tr)" },
    { id = 8,  code = "ja",   label = "Japanese (ja)" },
    { id = 9,  code = "ko",   label = "Korean (ko)" },
    { id = 10, code = "zh",   label = "Chinese (zh)" },
    { id = 11, code = "ar",   label = "Arabic (ar)" },
    { id = 12, code = "ru",   label = "Russian (ru)" },
    { id = 13, code = "pt",   label = "Portuguese (pt)" },
}

function descriptor()
    return {
        title = "Live AI Subtitles",
        version = "1.2.2",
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
    initial_proxy = saved.proxy or "http://127.0.0.1:8787"
    last_health = fetch_service_health(initial_proxy)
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

    dlg:add_label("Subtitle Tracks (up to 3 + orig):", 1, 4, 1, 1)
    input_langs = dlg:add_text_input(start_langs, 2, 4, 1, 1)

    dlg:add_label("AI Translation Engine:", 1, 5, 1, 1)
    dd_engine = dlg:add_dropdown(2, 5, 1, 1)
    local saved_eng = tonumber(saved.engine_id)
    local saved_eng_item = saved_eng and lookup_item(ENGINES, saved_eng)
    if saved_eng_item then dd_engine:add_value(engine_dropdown_label(saved_eng_item, last_health), saved_eng_item.id) end
    for _, item in ipairs(ENGINES) do
        if not saved_eng_item or item.id ~= saved_eng_item.id then
            dd_engine:add_value(engine_dropdown_label(item, last_health), item.id)
        end
    end

    dlg:add_label("Sync Delay Buffer (ms):", 1, 6, 1, 1)
    input_delay = dlg:add_text_input(saved.delay_ms or "7000", 2, 6, 1, 1)

    dlg:add_label("Local Service Address:", 1, 7, 1, 1)
    input_proxy = dlg:add_text_input(initial_proxy, 2, 7, 1, 1)

    dlg:add_button("Start Live Subtitles", start_proxy, 1, 8, 1, 1)
    dlg:add_button("Refresh URL and Progress", refresh_url, 2, 8, 1, 1)

    lbl_status = dlg:add_label(format_health_banner(last_health), 1, 9, 2, 1)
    dlg:add_label('<a href="' .. MANUAL_URL .. '">User manual: which model to pick, languages, switching subtitles</a>', 1, 10, 2, 1)
end

function refresh_url()
    if input_url then
        local cur = current_media_uri()
        if cur and cur ~= "" then
            input_url:set_text(cur)
        end
    end
    if lbl_status and input_proxy then
        last_health = fetch_service_health(input_proxy:get_text())
        lbl_status:set_text(format_health_banner(last_health))
    end
end

local function service_path(uri, base)
    if string.find(uri, base .. "/", 1, true) == 1 then
        return string.match(string.sub(uri, #base + 1), "^[^?]+")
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

    -- The auto-filled URL can still point at the service used before editing its address.
    local endpoint = service_path(src, initial_proxy) or service_path(src, base)
    if endpoint then
        if endpoint ~= "/stream.mp4" and endpoint ~= "/stream.mkv" then
            lbl_status:set_text("Already playing through Live AI Subtitles!")
            return
        end
        local encoded_source = string.match(src, "[?&]url=([^&]+)")
        src = encoded_source and vlc.strings.decode_uri(encoded_source)
        if not src or src == "" or service_path(src, initial_proxy) or service_path(src, base) then
            lbl_status:set_text("No original media URL found. Play a stream/file first or paste a URL above.")
            return
        end
    end

    local realtime = "false"
    if string.sub(src, 1, 7) == "file://" or string.sub(src, 1, 1) == "/" or string.match(src, "^%a:[/\\]") then
        realtime = "true"
    end

    local proxied = string.format(
        "%s?url=%s&delay_ms=%d&realtime=%s&src_lang=%s&langs=%s&translator=%s",
        base .. (endpoint or "/stream.mp4"),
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
    -- A dialog still showing the original URL can retry a failed model setup.
    if endpoint and proxied == current_media_uri() then
        lbl_status:set_text("Already playing through Live AI Subtitles!")
        return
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
            options = { "sub-track=0" }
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
