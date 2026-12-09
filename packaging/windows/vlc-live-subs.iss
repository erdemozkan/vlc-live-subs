; Inno Setup Script for VLC Live AI Subtitles (Windows 10 & Windows 11)
; Builds a 1-click user-mode `vlc-live-subs-windows-x86_64-setup.exe` (no UAC admin prompt needed).
#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif
#ifndef MyBinPath
  #define MyBinPath "..\..\target\release\vlc-live-subs.exe"
#endif
#ifndef MyOutDir
  #define MyOutDir "..\..\dist"
#endif

[Setup]
AppId={{8E92D6F4-4B73-4F0D-9E6A-2C51B9D74A10}
AppName=VLC Live AI Subtitles
AppVersion={#MyAppVersion}
AppPublisher=vlc-live-subs
DefaultDirName={localappdata}\vlc-live-subs\bin
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir={#MyOutDir}
OutputBaseFilename=vlc-live-subs-windows-x86_64-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Files]
Source: "{#MyBinPath}"; DestDir: "{app}"; Flags: ignoreversion

[Run]
Filename: "{app}\vlc-live-subs.exe"; Parameters: "--install"; StatusMsg: "Configuring VLC Extension, ffmpeg, and on-demand AI background service..."; Flags: runhidden waituntilterminated

[UninstallRun]
Filename: "{app}\vlc-live-subs.exe"; Parameters: "--uninstall"; Flags: runhidden waituntilterminated; RunOnceId: "UninstallVLCLiveSubs"
