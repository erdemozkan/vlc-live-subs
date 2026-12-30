#!/usr/bin/env bash
# Builds a zero-Terminal double-clickable macOS `.dmg` installer containing:
#   - "Install VLC Live Subtitles.app" (native Cocoa progress-bar installer compiled via osacompile)
#   - "Uninstall VLC Live Subtitles.command"
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
BIN_PATH="${1:-$ROOT_DIR/target/release/vlc-live-subs}"
ARCH_LABEL="${2:-$(uname -m)}"
OUT_DIR="${3:-$ROOT_DIR/dist}"

if [[ ! -f "$BIN_PATH" ]]; then
    echo "Error: release binary not found at $BIN_PATH (run 'cargo build --release' first)" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/dmg"
APP_NAME="Install VLC Live Subtitles.app"
APP_DIR="$STAGE/dmg/$APP_NAME"
APPLESCRIPT_SRC="$STAGE/installer.applescript"

cat > "$APPLESCRIPT_SRC" << 'APPLESCRIPT'
on run
    set resPath to POSIX path of (path to resource "vlc-live-subs")
    set choiceDialog to display dialog "Install VLC Live AI Subtitles?" & return & return & "• Installs the VLC Extension (VLC -> Extensions -> Live AI Subtitles)" & return & "• Starts the zero-RAM on-demand AI service (~11 MB idle)" & return & "• Configures FFmpeg & downloads Core Speech AI (~182 MB)" & return & return & "Larger translation models (TranslateGemma-4B ~2.3 GB or NLLB-200 ~616 MB) download automatically on first use inside VLC while video plays with live % progress on screen — or choose Full Preload below." buttons {"Cancel", "Full Preload (~2.5 GB)", "Fast Install (~182 MB)"} default button "Fast Install (~182 MB)" with title "VLC Live AI Subtitles (v1.2)"
    set btn to button returned of choiceDialog
    if btn is "Cancel" then
        return
    end if

    set extraArg to ""
    if btn is "Full Preload (~2.5 GB)" then
        set extraArg to " --prefetch-translator translategemma-4b"
    end if

    -- Preferred subtitle languages (up to 3), remembered by the VLC extension.
    set knownLangs to {"ar", "hy", "az", "bn", "bg", "ca", "zh", "hr", "cs", "da", "nl", "en", "fi", "fr", "ka", "de", "el", "he", "hi", "hu", "id", "it", "ja", "ko", "ms", "no", "fa", "pl", "pt", "ro", "ru", "sr", "sk", "es", "sw", "sv", "tl", "ta", "th", "tr", "uk", "ur", "vi"}
    set langPrompt to "Which languages should subtitles be translated into? Pick up to 3, separated by commas." & return & return & "All 43 languages: ar Arabic · hy Armenian · az Azerbaijani · bn Bengali · bg Bulgarian · ca Catalan · zh Chinese · hr Croatian · cs Czech · da Danish · nl Dutch · en English · fi Finnish · fr French · ka Georgian · de German · el Greek · he Hebrew · hi Hindi · hu Hungarian · id Indonesian · it Italian · ja Japanese · ko Korean · ms Malay · no Norwegian · fa Persian · pl Polish · pt Portuguese · ro Romanian · ru Russian · sr Serbian · sk Slovak · es Spanish · sw Swahili · sv Swedish · tl Tagalog · ta Tamil · th Thai · tr Turkish · uk Ukrainian · ur Urdu · vi Vietnamese" & return & return & "One language keeps things fastest. You can change this any time in the VLC extension."
    set langAnswer to "en,tr,es"
    repeat
        set langDialog to display dialog langPrompt default answer langAnswer buttons {"Cancel", "Continue"} default button "Continue" with title "Subtitle Languages"
        set langAnswer to text returned of langDialog
        set AppleScript's text item delimiters to ","
        set langItems to text items of langAnswer
        set AppleScript's text item delimiters to ""
        set cleanLangs to {}
        set langsOk to true
        repeat with oneLang in langItems
            set code to do shell script "printf %s " & quoted form of (oneLang as text) & " | tr -d ' ' | tr '[:upper:]' '[:lower:]'"
            if code is not "" then
                if knownLangs contains code then
                    if cleanLangs does not contain code then set end of cleanLangs to code
                else
                    set langsOk to false
                end if
            end if
        end repeat
        if langsOk and (count of cleanLangs) is greater than 0 and (count of cleanLangs) is less than 4 then exit repeat
        display dialog "Please enter 1 to 3 of the language codes listed, for example: en,tr,es" buttons {"OK"} default button "OK" with title "Subtitle Languages"
    end repeat
    set AppleScript's text item delimiters to ","
    set extraArg to extraArg & " --subtitle-langs " & (cleanLangs as text)
    set AppleScript's text item delimiters to ""

    set progFile to "/tmp/vlc-live-subs-install.progress"
    set logFile to "/tmp/vlc-live-subs-install.log"
    set statusFile to "/tmp/vlc-live-subs-install.exit"
    set pidFile to "/tmp/vlc-live-subs-install.pid"

    do shell script "rm -f " & quoted form of progFile & " " & quoted form of logFile & " " & quoted form of statusFile & " " & quoted form of pidFile
    do shell script "( " & quoted form of resPath & " --install --progress-file " & quoted form of progFile & extraArg & " >" & quoted form of logFile & " 2>&1; echo $? >" & quoted form of statusFile & " ) </dev/null >/dev/null 2>&1 & echo $! >" & quoted form of pidFile

    set progress total steps to 100
    set progress completed steps to 2
    set progress description to "Installing VLC Live AI Subtitles..."
    set progress additional description to "Starting setup..."

    repeat
        delay 0.25
        try
            set rawLine to do shell script "cat " & quoted form of progFile & " 2>/dev/null || true"
            if rawLine is not "" then
                set AppleScript's text item delimiters to tab
                set parts to text items of rawLine
                set AppleScript's text item delimiters to ""
                if (count of parts) ≥ 3 then
                    set pctVal to (item 1 of parts) as integer
                    set progress completed steps to pctVal
                    set progress description to (item 2 of parts)
                    set progress additional description to (item 3 of parts)
                end if
            end if
        end try

        set doneFlag to do shell script "if [ -f " & quoted form of statusFile & " ]; then cat " & quoted form of statusFile & "; else echo running; fi"
        if doneFlag is not "running" then
            exit repeat
        end if
    end repeat

    set progress completed steps to 100
    if doneFlag is "0" then
        display dialog "VLC Live AI Subtitles is installed and ready!" & return & return & "1. Open (or restart) VLC Media Player." & return & "2. Play any live stream or video." & return & "3. Click VLC -> Extensions -> Live AI Subtitles." & return & return & "(Any uncached translation model downloads automatically while your video plays, showing live % progress right on screen!)" buttons {"OK"} default button "OK" with title "Installation Complete"
    else
        set errTail to do shell script "tail -n 10 " & quoted form of logFile & " 2>/dev/null || echo 'Unknown installer error'"
        display alert "Installation Failed" message errTail as critical
    end if
end run
APPLESCRIPT

/usr/bin/osacompile -o "$APP_DIR" "$APPLESCRIPT_SRC"
mkdir -p "$APP_DIR/Contents/Resources"
cp "$BIN_PATH" "$APP_DIR/Contents/Resources/vlc-live-subs"
chmod 755 "$APP_DIR/Contents/Resources/vlc-live-subs"

# Ad-hoc sign the bundle so macOS Apple Silicon launches it cleanly
codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true

cat > "$STAGE/dmg/Uninstall VLC Live Subtitles.command" << 'UNINSTALL'
#!/usr/bin/env bash
set -euo pipefail
BIN="$HOME/Library/Application Support/vlc-live-subs/bin/vlc-live-subs"
if [[ -x "$BIN" ]]; then
    "$BIN" --uninstall
else
    launchctl bootout "gui/$(id -u)/com.vlclivesubs.agent" 2>/dev/null || true
    rm -f "$HOME/Library/LaunchAgents/com.vlclivesubs.agent.plist"
    rm -f "$HOME/Library/Application Support/org.videolan.vlc/lua/extensions/live_subs.lua"
    rm -rf "$HOME/Library/Application Support/vlc-live-subs"
    echo "Uninstalled VLC Live AI Subtitles."
fi
echo ""
read -r -p "Press Enter to close..." _
UNINSTALL
chmod 755 "$STAGE/dmg/Uninstall VLC Live Subtitles.command"

DMG_OUT="$OUT_DIR/vlc-live-subs-macos-${ARCH_LABEL}.dmg"
rm -f "$DMG_OUT"
hdiutil create -volname "VLC Live AI Subtitles" -srcfolder "$STAGE/dmg" -ov -format UDZO "$DMG_OUT" >/dev/null
echo "Built macOS DMG installer: $DMG_OUT"
