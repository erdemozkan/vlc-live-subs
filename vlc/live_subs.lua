-- Live AI Subtitles — VLC Extension (v1.0.0)
-- Talks to the local on-demand `vlc-live-subs` background service (Whisper + Silero VAD +
-- NLLB-200 / TranslateGemma-4B wgpu). Injects multiple synced tx3g subtitle tracks directly
-- into VLC's native Subtitles -> Sub Track menu with zero Terminal commands needed.

local dlg = nil
local input_url = nil
local input_proxy = nil
local input_delay = nil
local dd_src_lang = nil
local input_langs = nil
local dd_engine = nil
local lbl_status = nil

local ENGINES = {
    {
        id = 1,
        translator = "llm",
        llm_model = "translategemma-4b",
        label = "TranslateGemma-4B (Idiomatic AI — Best Quality, ~2.5 GB GPU)"
    },
    {
        id = 2,
        translator = "nllb",
        llm_model = "",
        label = "NLLB-200 INT8 (Fast & Lightweight — ~600 MB CPU)"
    },
    {
        id = 3,
        translator = "llm",
        llm_model = "gemma3-1b",
        label = "Gemma-3-1B (Compact GPU LLM — ~950 MB GPU)"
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
        version = "1.0.0",
        author = "vlc-live-subs",
        shortdesc = "Live multilingual AI subtitles (TranslateGemma-4B & NLLB-200)",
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

local function check_service_health(base_url)
    local ok, s = pcall(function()
        return vlc.stream(base_url .. "/health")
    end)
    if not ok or not s then
        return false
    end
    local line = s:readline()
    return line ~= nil and string.find(line, "\"ok\"", 1, true) ~= nil
end

function activate()
    dlg = vlc.dialog("Live AI Subtitles")

    dlg:add_label("Media URL (auto-filled from active VLC stream/file):", 1, 1, 2, 1)
    input_url = dlg:add_text_input(current_media_uri(), 1, 2, 2, 1)

    dlg:add_label("Spoken Audio Language:", 1, 3, 1, 1)
    dd_src_lang = dlg:add_dropdown(2, 3, 1, 1)
    for _, item in ipairs(SRC_LANGS) do
        dd_src_lang:add_value(item.label, item.id)
    end

    dlg:add_label("Subtitle Tracks (VLC Menu):", 1, 4, 1, 1)
    input_langs = dlg:add_text_input("orig,tr,es", 2, 4, 1, 1)

    dlg:add_label("AI Translation Engine:", 1, 5, 1, 1)
    dd_engine = dlg:add_dropdown(2, 5, 1, 1)
    for _, item in ipairs(ENGINES) do
        dd_engine:add_value(item.label, item.id)
    end

    dlg:add_label("Sync Delay Buffer (ms):", 1, 6, 1, 1)
    input_delay = dlg:add_text_input("7000", 2, 6, 1, 1)

    dlg:add_label("Local Service Address:", 1, 7, 1, 1)
    input_proxy = dlg:add_text_input("http://127.0.0.1:8787", 2, 7, 1, 1)

    dlg:add_button("Start Live Subtitles", start_proxy, 1, 8, 1, 1)
    dlg:add_button("Refresh Current URL", refresh_url, 2, 8, 1, 1)

    local healthy = check_service_health("http://127.0.0.1:8787")
    local init_msg = healthy
        and "Ready (background AI service active). Switch tracks anytime via Subtitles -> Sub Track (or press V)."
        or "Background service offline on 127.0.0.1:8787 — run the VLC Live Subtitles installer once."
    lbl_status = dlg:add_label(init_msg, 1, 9, 2, 1)
end

function refresh_url()
    if input_url then
        input_url:set_text(current_media_uri())
    end
    if lbl_status and input_proxy then
        if check_service_health(input_proxy:get_text()) then
            lbl_status:set_text("Background AI service is online and ready.")
        else
            lbl_status:set_text("Cannot reach " .. input_proxy:get_text() .. " — check that vlc-live-subs is installed.")
        end
    end
end

function start_proxy()
    local src = input_url:get_text()
    local base = input_proxy:get_text()
    local delay = tonumber(input_delay:get_text()) or 7000
    local src_item = lookup_item(SRC_LANGS, dd_src_lang:get_value())
    local eng_item = lookup_item(ENGINES, dd_engine:get_value())
    local langs = input_langs:get_text()
    if not langs or langs == "" then
        langs = "orig,tr,es"
    end

    if not src or src == "" then
        lbl_status:set_text("No media URL detected. Play a stream/file first or paste a URL above.")
        return
    end

    if string.find(src, base, 1, true) == 1 then
        lbl_status:set_text("Already playing through Live AI Subtitles!")
        return
    end

    local realtime = "false"
    if string.sub(src, 1, 7) == "file://" or string.sub(src, 1, 1) == "/" or string.match(src, "^%a:[/\\]") then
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

    lbl_status:set_text(string.format(
        "Starting [%s] via %s (first run auto-downloads models; switch via Subtitles -> Sub Track)...",
        langs,
        eng_item.translator:upper()
    ))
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
