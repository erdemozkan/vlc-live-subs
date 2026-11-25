-- Live AI Subtitles — VLC Extension Bridge
-- Talks to the local `vlc-live-subs` Rust delay-proxy (Whisper + Silero VAD + NLLB-200).
-- Injects multiple live subtitle tracks directly into VLC's native Subtitles -> Sub Track menu.

local dlg = nil
local input_url = nil
local input_proxy = nil
local input_delay = nil
local dd_src_lang = nil
local input_langs = nil
local dd_translator = nil
local lbl_status = nil

local TRANSLATORS = {
    { id = 1, code = "nllb", label = "NLLB-200 (Fast & Safe — Recommended)" },
    { id = 2, code = "llm",  label = "Local LLM (Start proxy with --translator llm)" },
}

local SRC_LANGS = {
    { id = 1, code = "auto", label = "Auto-detect" },
    { id = 2, code = "en",   label = "English (en)" },
    { id = 3, code = "de",   label = "German (de)" },
    { id = 4, code = "it",   label = "Italian (it)" },
    { id = 5, code = "es",   label = "Spanish (es)" },
    { id = 6, code = "fr",   label = "French (fr)" },
    { id = 7, code = "tr",   label = "Turkish (tr)" },
    { id = 8, code = "ja",   label = "Japanese (ja)" },
    { id = 9, code = "ko",   label = "Korean (ko)" },
    { id = 10, code = "zh",  label = "Chinese (zh)" },
    { id = 11, code = "ar",  label = "Arabic (ar)" },
    { id = 12, code = "ru",  label = "Russian (ru)" },
    { id = 13, code = "pt",  label = "Portuguese (pt)" },
}

function descriptor()
    return {
        title = "Live AI Subtitles (Rust Proxy)",
        version = "0.5.1",
        author = "vlc-live-subs",
        shortdesc = "Live multilingual Whisper + NLLB-200 subtitles in VLC menu",
        description = "Routes the active stream or video through the local Rust delay-proxy to inject multiple synced tx3g subtitle tracks selectable directly from VLC's Subtitles -> Sub Track menu.",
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

local function lookup_code(tbl, selected_id, fallback)
    for _, item in ipairs(tbl) do
        if item.id == selected_id then
            return item.code
        end
    end
    return fallback
end

function activate()
    dlg = vlc.dialog("Live AI Subtitles (Multi-Track)")

    dlg:add_label("Media URL (auto-filled from VLC):", 1, 1, 2, 1)
    input_url = dlg:add_text_input(current_media_uri(), 1, 2, 2, 1)

    dlg:add_label("Audio Language:", 1, 3, 1, 1)
    dd_src_lang = dlg:add_dropdown(2, 3, 1, 1)
    for _, item in ipairs(SRC_LANGS) do
        dd_src_lang:add_value(item.label, item.id)
    end

    dlg:add_label("Subtitle Tracks (VLC Menu):", 1, 4, 1, 1)
    input_langs = dlg:add_text_input("orig,en,tr,es", 2, 4, 1, 1)

    dlg:add_label("Translator Engine:", 1, 5, 1, 1)
    dd_translator = dlg:add_dropdown(2, 5, 1, 1)
    for _, item in ipairs(TRANSLATORS) do
        dd_translator:add_value(item.label, item.id)
    end

    dlg:add_label("Delay Buffer (ms):", 1, 6, 1, 1)
    input_delay = dlg:add_text_input("7000", 2, 6, 1, 1)

    dlg:add_label("Rust Proxy Address:", 1, 7, 1, 1)
    input_proxy = dlg:add_text_input("http://127.0.0.1:8787", 2, 7, 1, 1)

    dlg:add_button("Start Live Subtitles", start_proxy, 1, 8, 1, 1)
    dlg:add_button("Refresh Current URL", refresh_url, 2, 8, 1, 1)

    lbl_status = dlg:add_label("Switch languages anytime via VLC -> Subtitles -> Sub Track (or press V).", 1, 9, 2, 1)
end

function refresh_url()
    if input_url then
        input_url:set_text(current_media_uri())
    end
end

function start_proxy()
    local src = input_url:get_text()
    local base = input_proxy:get_text()
    local delay = tonumber(input_delay:get_text()) or 7000
    local src_lang = lookup_code(SRC_LANGS, dd_src_lang:get_value(), "auto")
    local translator = lookup_code(TRANSLATORS, dd_translator:get_value(), "nllb")
    local langs = input_langs:get_text()
    if not langs or langs == "" then
        langs = "orig,en,tr,es"
    end

    if not src or src == "" then
        lbl_status:set_text("No media URL detected. Open a video/stream or paste a URL above.")
        return
    end

    if string.find(src, base, 1, true) == 1 then
        lbl_status:set_text("Already playing via the Rust proxy!")
        return
    end

    local realtime = "false"
    if string.sub(src, 1, 7) == "file://" or string.sub(src, 1, 1) == "/" then
        realtime = "true"
    end

    local proxied = string.format(
        "%s/stream.mp4?url=%s&delay_ms=%d&realtime=%s&src_lang=%s&langs=%s&translator=%s",
        base,
        url_encode(src),
        delay,
        realtime,
        url_encode(src_lang),
        url_encode(langs),
        url_encode(translator)
    )

    lbl_status:set_text(string.format("Starting [%s] (%d ms delay) — switch via Subtitles -> Sub Track!", langs, delay))
    vlc.playlist.add({
        {
            path = proxied,
            name = string.format("Live Subtitles [%s]", langs),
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
