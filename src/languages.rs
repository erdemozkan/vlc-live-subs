/// Language mapping entry bridging Whisper codes, NLLB-200 Flores-200 codes, and MP4 ISO-639-2 tags.
#[derive(Debug, Clone, Copy)]
pub struct LanguageInfo {
    /// Short ISO-639-1 / Whisper code (e.g. "tr", "es", "de", "it", "en")
    pub code: &'static str,
    /// Human-readable name (lowercase for matching)
    pub name: &'static str,
    /// NLLB-200 Flores-200 token (e.g. "tur_Latn", "spa_Latn", "deu_Latn")
    pub nllb: &'static str,
    /// ISO-639-2 3-letter tag for MP4 `mdhd` track language (e.g. "tur", "spa", "deu")
    pub iso639_2: &'static str,
}

pub const LANGUAGES: &[LanguageInfo] = &[
    LanguageInfo { code: "en", name: "english", nllb: "eng_Latn", iso639_2: "eng" },
    LanguageInfo { code: "tr", name: "turkish", nllb: "tur_Latn", iso639_2: "tur" },
    LanguageInfo { code: "es", name: "spanish", nllb: "spa_Latn", iso639_2: "spa" },
    LanguageInfo { code: "de", name: "german", nllb: "deu_Latn", iso639_2: "deu" },
    LanguageInfo { code: "it", name: "italian", nllb: "ita_Latn", iso639_2: "ita" },
    LanguageInfo { code: "fr", name: "french", nllb: "fra_Latn", iso639_2: "fra" },
    LanguageInfo { code: "pt", name: "portuguese", nllb: "por_Latn", iso639_2: "por" },
    LanguageInfo { code: "nl", name: "dutch", nllb: "nld_Latn", iso639_2: "nld" },
    LanguageInfo { code: "ru", name: "russian", nllb: "rus_Cyrl", iso639_2: "rus" },
    LanguageInfo { code: "uk", name: "ukrainian", nllb: "ukr_Cyrl", iso639_2: "ukr" },
    LanguageInfo { code: "pl", name: "polish", nllb: "pol_Latn", iso639_2: "pol" },
    LanguageInfo { code: "ar", name: "arabic", nllb: "arb_Arab", iso639_2: "ara" },
    LanguageInfo { code: "ja", name: "japanese", nllb: "jpn_Jpan", iso639_2: "jpn" },
    LanguageInfo { code: "ko", name: "korean", nllb: "kor_Hang", iso639_2: "kor" },
    LanguageInfo { code: "zh", name: "chinese", nllb: "zho_Hans", iso639_2: "zho" },
    LanguageInfo { code: "hi", name: "hindi", nllb: "hin_Deva", iso639_2: "hin" },
    LanguageInfo { code: "id", name: "indonesian", nllb: "ind_Latn", iso639_2: "ind" },
    LanguageInfo { code: "vi", name: "vietnamese", nllb: "vie_Latn", iso639_2: "vie" },
    LanguageInfo { code: "th", name: "thai", nllb: "tha_Thai", iso639_2: "tha" },
    LanguageInfo { code: "sv", name: "swedish", nllb: "swe_Latn", iso639_2: "swe" },
    LanguageInfo { code: "no", name: "norwegian", nllb: "nob_Latn", iso639_2: "nor" },
    LanguageInfo { code: "da", name: "danish", nllb: "dan_Latn", iso639_2: "dan" },
    LanguageInfo { code: "fi", name: "finnish", nllb: "fin_Latn", iso639_2: "fin" },
    LanguageInfo { code: "el", name: "greek", nllb: "ell_Grek", iso639_2: "ell" },
    LanguageInfo { code: "cs", name: "czech", nllb: "ces_Latn", iso639_2: "ces" },
    LanguageInfo { code: "ro", name: "romanian", nllb: "ron_Latn", iso639_2: "ron" },
    LanguageInfo { code: "hu", name: "hungarian", nllb: "hun_Latn", iso639_2: "hun" },
    LanguageInfo { code: "he", name: "hebrew", nllb: "heb_Hebr", iso639_2: "heb" },
    LanguageInfo { code: "fa", name: "persian", nllb: "pes_Arab", iso639_2: "fas" },
    LanguageInfo { code: "bg", name: "bulgarian", nllb: "bul_Cyrl", iso639_2: "bul" },
    LanguageInfo { code: "hr", name: "croatian", nllb: "hrv_Latn", iso639_2: "hrv" },
    LanguageInfo { code: "sr", name: "serbian", nllb: "srp_Cyrl", iso639_2: "srp" },
    LanguageInfo { code: "sk", name: "slovak", nllb: "slk_Latn", iso639_2: "slk" },
    LanguageInfo { code: "ca", name: "catalan", nllb: "cat_Latn", iso639_2: "cat" },
    LanguageInfo { code: "ms", name: "malay", nllb: "zsm_Latn", iso639_2: "msa" },
    LanguageInfo { code: "bn", name: "bengali", nllb: "ben_Beng", iso639_2: "ben" },
    LanguageInfo { code: "ur", name: "urdu", nllb: "urd_Arab", iso639_2: "urd" },
    LanguageInfo { code: "ta", name: "tamil", nllb: "tam_Taml", iso639_2: "tam" },
    LanguageInfo { code: "az", name: "azerbaijani", nllb: "azj_Latn", iso639_2: "aze" },
    LanguageInfo { code: "ka", name: "georgian", nllb: "kat_Geor", iso639_2: "kat" },
    LanguageInfo { code: "hy", name: "armenian", nllb: "hye_Armn", iso639_2: "hye" },
    LanguageInfo { code: "sw", name: "swahili", nllb: "swh_Latn", iso639_2: "swa" },
    LanguageInfo { code: "tl", name: "tagalog", nllb: "tgl_Latn", iso639_2: "tgl" },
];

/// Look up a language by ISO-639-1 code ("tr"), ISO-639-2 code ("tur"), name ("turkish"),
/// or NLLB Flores-200 tag ("tur_Latn").
pub fn find_language(input: &str) -> Option<&'static LanguageInfo> {
    let mut norm = input.trim().to_ascii_lowercase();
    // Bokmål and Nynorsk both count as Norwegian.
    if matches!(norm.as_str(), "nb" | "nn" | "nob" | "nno") {
        norm = "no".to_string();
    }
    LANGUAGES.iter().find(|l| {
        l.code == norm
            || l.iso639_2 == norm
            || l.name == norm
            || l.nllb.eq_ignore_ascii_case(&norm)
    })
}

/// Convert any supported language identifier to its NLLB-200 Flores-200 token (e.g. "tur_Latn").
/// Also passes through raw Flores-200 tags (like "yue_Hant" or "eus_Latn") for all 200 NLLB languages.
pub fn to_nllb_code(input: &str) -> Option<String> {
    let trimmed = input.trim();
    if let Some(info) = find_language(trimmed) {
        return Some(info.nllb.to_string());
    }
    // Accept raw Flores-200 codes like `xxx_Yyyy` directly for all 200 NLLB languages.
    if trimmed.len() == 8 && trimmed.as_bytes().get(3) == Some(&b'_') {
        return Some(trimmed.to_string());
    }
    None
}

/// Convert any supported language identifier to Whisper's short code (e.g. "de", "it", "tr").
pub fn to_whisper_code(input: &str) -> Option<String> {
    let trimmed = input.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return None;
    }
    if let Some(info) = find_language(trimmed) {
        return Some(info.code.to_string());
    }
    Some(trimmed.to_ascii_lowercase())
}

/// Human-friendly capitalized display name for VLC's Subtitles menu (e.g. "tr" -> "Turkish").
pub fn display_name(input: &str) -> String {
    if let Some(info) = find_language(input) {
        let mut chars = info.name.chars();
        if let Some(first) = chars.next() {
            return format!("{}{}", first.to_ascii_uppercase(), chars.as_str());
        }
    }
    input.trim().to_string()
}

/// Convert any language identifier to a 3-letter ISO-639-2 tag for MP4 `mdhd` headers.
pub fn to_iso639_2(input: &str) -> String {
    if let Some(info) = find_language(input) {
        return info.iso639_2.to_string();
    }
    let clean: String = input
        .trim()
        .chars()
        .take(3)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if clean.len() == 3 {
        clean
    } else {
        "und".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_german_spanish_italian_turkish() {
        assert_eq!(to_nllb_code("de").as_deref(), Some("deu_Latn"));
        assert_eq!(to_nllb_code("spanish").as_deref(), Some("spa_Latn"));
        assert_eq!(to_nllb_code("it").as_deref(), Some("ita_Latn"));
        assert_eq!(to_nllb_code("tr").as_deref(), Some("tur_Latn"));
        assert_eq!(to_nllb_code("eus_Latn").as_deref(), Some("eus_Latn"));
        assert_eq!(to_iso639_2("tr"), "tur");
        assert_eq!(to_iso639_2("es"), "spa");
        assert_eq!(to_whisper_code("nb").as_deref(), Some("no"));
        assert_eq!(to_nllb_code("nn").as_deref(), Some("nob_Latn"));
        assert_eq!(to_nllb_code("nno_Latn").as_deref(), Some("nno_Latn"));
    }
    /// The extension's "Spoken Audio Language" list must offer exactly the languages above, each with
    /// its own id and a code Whisper accepts; ids 1 to 13 are fixed because saved choices use them.
    #[test]
    fn vlc_spoken_language_list_matches() {
        let lua = include_str!("../vlc/live_subs.lua");
        let list = lua.split("local SRC_LANGS = {").nth(1).unwrap().split("\n}").next().unwrap();
        let field = |row: &str, key: &str| {
            let rest = row.split(&format!("{key} = ")).nth(1).unwrap();
            rest.split([',', '}']).next().unwrap().trim().trim_matches('"').to_string()
        };
        let rows: Vec<(usize, String, String)> = list
            .lines()
            .filter(|l| l.contains("id ="))
            .map(|l| (field(l, "id").parse().unwrap(), field(l, "code"), field(l, "label")))
            .collect();
        assert_eq!(rows[0], (1, "auto".to_string(), "Auto-detect".to_string()));

        let mut ids: Vec<usize> = rows.iter().map(|r| r.0).collect();
        ids.sort_unstable();
        assert_eq!(ids, (1..=rows.len()).collect::<Vec<_>>());
        let released = ["auto", "en", "de", "it", "es", "fr", "tr", "ja", "ko", "zh", "ar", "ru", "pt"];
        for (i, code) in released.iter().enumerate() {
            assert!(rows.iter().any(|r| r.0 == i + 1 && r.1 == *code), "id {} must stay {code}", i + 1);
        }

        assert_eq!(rows.len(), LANGUAGES.len() + 1);
        for lang in LANGUAGES {
            let row = rows.iter().find(|r| r.1 == lang.code).expect(lang.code);
            assert_eq!(row.2, format!("{} ({})", display_name(lang.code), lang.code));
            assert!(whisper_rs::get_lang_id(lang.code).is_some(), "Whisper has no {}", lang.code);
        }
    }
}
