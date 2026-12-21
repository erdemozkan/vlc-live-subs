; Inno Setup Script for VLC Live AI Subtitles (Windows 10 & Windows 11)
; Builds a 1-click user-mode `vlc-live-subs-windows-x86_64-setup.exe` (no UAC admin prompt needed)
; with live download progress for Core Speech AI (~182 MB) and optional full offline preload.
#ifndef MyAppVersion
  #define MyAppVersion "1.2.1"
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
DisableWelcomePage=no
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

[Messages]
WelcomeLabel2=This will install [name/ver] on your computer.%n%n• Installs the VLC Extension (View -> Live AI Subtitles)%n• Starts the zero-RAM on-demand AI helper (~11 MB idle)%n• Auto-downloads FFmpeg (if missing) and Core Speech AI (~182 MB) with a live progress bar%n%nLarger translation models (TranslateGemma-4B ~2.3 GB or NLLB-200 ~616 MB) download automatically on first use inside VLC while your video plays, showing live %% progress right on screen!

[Tasks]
Name: "preload_gemma"; Description: "Also pre-download TranslateGemma-4B Idiomatic AI (~2.3 GB) during setup for instant offline translation"; Flags: unchecked
Name: "preload_nllb"; Description: "Also pre-download NLLB-200 Fast CPU Translator (~616 MB) during setup"; Flags: unchecked

[Files]
Source: "{#MyBinPath}"; DestDir: "{app}"; Flags: ignoreversion

[Run]
Filename: "{app}\vlc-live-subs.exe"; Parameters: "--install --subtitle-langs {code:GetSubtitleLangs}"; StatusMsg: "Downloading Core Speech AI (~182 MB) and configuring VLC Extension (see progress window)..."; Tasks: not preload_gemma and not preload_nllb; Flags: waituntilterminated
Filename: "{app}\vlc-live-subs.exe"; Parameters: "--install --subtitle-langs {code:GetSubtitleLangs} --prefetch-translator translategemma-4b"; StatusMsg: "Downloading Core Speech AI + TranslateGemma-4B (~2.5 GB) (see live progress window)..."; Tasks: preload_gemma; Flags: waituntilterminated
Filename: "{app}\vlc-live-subs.exe"; Parameters: "--install --subtitle-langs {code:GetSubtitleLangs} --prefetch-translator nllb"; StatusMsg: "Downloading Core Speech AI + NLLB-200 (~800 MB) (see live progress window)..."; Tasks: preload_nllb and not preload_gemma; Flags: waituntilterminated

[UninstallRun]
Filename: "{app}\vlc-live-subs.exe"; Parameters: "--uninstall"; Flags: runhidden waituntilterminated; RunOnceId: "UninstallVLCLiveSubs"

[Code]
const
  KnownLangs = ',en,de,it,es,fr,tr,ja,ko,zh,ar,ru,pt,';
var
  LangPage: TInputQueryWizardPage;

procedure InitializeWizard;
begin
  LangPage := CreateInputQueryPage(wpSelectTasks,
    'Subtitle languages',
    'Which languages should subtitles be translated into?',
    'Pick up to 3, separated by commas. One language keeps things fastest; you can change this any time in the VLC extension.'#13#10#13#10 +
    'en English, de German, it Italian, es Spanish, fr French, tr Turkish, ja Japanese, ko Korean, zh Chinese, ar Arabic, ru Russian, pt Portuguese');
  LangPage.Add('Languages:', False);
  LangPage.Values[0] := 'en,tr,es';
end;

{ Returns the codes as "en,tr,es", or '' when the entry is not 1 to 3 known codes. }
function CleanLangs(Raw: String): String;
var
  Rest, Code: String;
  P, Count: Integer;
begin
  Result := '';
  Count := 0;
  Rest := Lowercase(Raw) + ',';
  StringChangeEx(Rest, ' ', '', True);
  while Rest <> '' do
  begin
    P := Pos(',', Rest);
    Code := Copy(Rest, 1, P - 1);
    Delete(Rest, 1, P);
    if Code = '' then
      continue;
    if Pos(',' + Code + ',', KnownLangs) = 0 then
    begin
      Result := '';
      exit;
    end;
    if Pos(',' + Code + ',', ',' + Result + ',') = 0 then
    begin
      if Result <> '' then
        Result := Result + ',';
      Result := Result + Code;
      Count := Count + 1;
    end;
  end;
  if Count > 3 then
    Result := '';
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = LangPage.ID) and (CleanLangs(LangPage.Values[0]) = '') then
  begin
    MsgBox('Please enter 1 to 3 of the language codes listed, for example: en,tr,es', mbError, MB_OK);
    Result := False;
  end;
end;

function GetSubtitleLangs(Param: String): String;
begin
  Result := CleanLangs(LangPage.Values[0]);
  if Result = '' then
    Result := 'en,tr,es';
end;
