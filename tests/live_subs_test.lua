-- From the repository root: lua tests/live_subs_test.lua
local playing
local inputs, buttons, opened

local function text_widget(text)
    return {
        get_text = function() return text end,
        set_text = function(_, value) text = value end,
    }
end

local function decode_uri(uri)
    return (uri:gsub("%%(%x%x)", function(hex)
        return string.char(tonumber(hex, 16))
    end))
end

vlc = {
    config = { userdatadir = function() return nil end },
    dialog = function()
        return {
            add_label = function(_, text) return text_widget(text) end,
            add_text_input = function(_, text, _, row)
                inputs[row] = text_widget(text)
                return inputs[row]
            end,
            add_dropdown = function()
                local selected
                return {
                    add_value = function(_, _, id) selected = selected or id end,
                    get_value = function() return selected end,
                }
            end,
            add_button = function(_, label, callback) buttons[label] = callback end,
            delete = function() end,
        }
    end,
    input = { item = function() return { uri = function() return playing end } end },
    playlist = { add = function(items) opened[#opened + 1] = items[1].path end },
    stream = function() return nil end,
    strings = { decode_uri = decode_uri },
}

dofile("vlc/live_subs.lua")

local function check_settings_change(original, realtime, container)
    inputs, buttons, opened = {}, {}, {}
    playing = original
    activate()
    buttons["Start Live Subtitles"]()
    assert(#opened == 1, "starting subtitles should open a proxy stream")
    assert(opened[1]:find("/stream.mp4?", 1, true))

    playing = opened[1]:gsub("/stream%.mp4", "/stream." .. container)
    deactivate()
    activate()
    buttons["Start Live Subtitles"]()
    assert(#opened == 1, "unchanged settings should leave playback alone")

    inputs[4]:set_text("orig,ja")
    inputs[6]:set_text("10000")
    buttons["Start Live Subtitles"]()
    assert(#opened == 2, "starting with changed settings should reopen the source")
    assert(opened[2]:find("/stream." .. container .. "?", 1, true))
    assert(decode_uri(assert(opened[2]:match("[?&]url=([^&]+)"))) == original)
    assert(opened[2]:find("&langs=orig%2Cja", 1, true))
    assert(opened[2]:find("&delay_ms=10000&realtime=" .. realtime .. "&", 1, true))

    playing = opened[2]
    buttons["Start Live Subtitles"]()
    assert(#opened == 2, "starting again with the same settings should not restart playback")
    buttons["Refresh URL and Progress"]()
    inputs[7]:set_text("http://127.0.0.1:8788")
    buttons["Start Live Subtitles"]()
    assert(#opened == 3 and opened[3]:find("http://127.0.0.1:8788/stream." .. container .. "?", 1, true) == 1)
    assert(decode_uri(assert(opened[3]:match("[?&]url=([^&]+)"))) == original)
    deactivate()
end

for _, container in ipairs({ "mp4", "mkv" }) do
    check_settings_change("https://example.test/show%20one?season=1&name=a+b", "false", container)
    check_settings_change("file:///tmp/%E6%B5%8B%E8%AF%95%20clip.mp4", "true", container)
end

inputs, buttons, opened = {}, {}, {}
playing = "file:///tmp/retry-test.mp4"
activate()
buttons["Start Live Subtitles"]()
assert(#opened == 1)
-- A failed model setup leaves the video playing through the helper.
playing = opened[1]
buttons["Start Live Subtitles"]()
assert(#opened == 2, "Start with the original URL still in the dialog should retry setup")
assert(opened[2] == opened[1], "retry should request the same source and settings")
deactivate()

for _, path in ipairs({
    "/stream.mp4?delay_ms=7000", "/stream.mkv?url=", "/test.mp4", "/test.mkv",
    "/stream.mp4?url=http%3A%2F%2F127.0.0.1%3A8787%2Ftest.mkv",
}) do
    playing = "http://127.0.0.1:8787" .. path
    inputs, buttons, opened = {}, {}, {}
    activate()
    buttons["Start Live Subtitles"]()
    assert(#opened == 0, "a missing or nested source must not be proxied again")
    deactivate()
end
print("Live subtitle settings tests passed")
