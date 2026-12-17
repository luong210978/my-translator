"""Model checkpoints and translation prompt shared by offline setup and inference."""

ASR_MODEL = ("mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit", "7279359e4481b5e9e185a318bd618e429c6d86cd")
TRANSLATION_MODEL = ("netprojects/Hy-MT3-1.8B-MLX-4bit", "a572655f84438b228263a278e4da57e79c3a3806")
SPEAKER_PACKAGE = "sherpa-onnx==2.0.4"
SPEAKER_MODEL = (
    "models/speakers.onnx",
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    28281165,
    "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
)

# Hy-MT3 takes the target language by its English name.
LANGUAGE_NAMES = {
    "vi": "Vietnamese", "en": "English", "ja": "Japanese", "ko": "Korean", "zh": "Chinese",
    "fr": "French", "de": "German", "es": "Spanish", "th": "Thai", "id": "Indonesian",
    "af": "Afrikaans", "sq": "Albanian", "ar": "Arabic", "az": "Azerbaijani", "eu": "Basque",
    "be": "Belarusian", "bn": "Bengali", "bs": "Bosnian", "bg": "Bulgarian", "ca": "Catalan",
    "hr": "Croatian", "cs": "Czech", "da": "Danish", "nl": "Dutch", "et": "Estonian",
    "fi": "Finnish", "gl": "Galician", "el": "Greek", "gu": "Gujarati", "he": "Hebrew",
    "hi": "Hindi", "hu": "Hungarian", "it": "Italian", "kn": "Kannada", "kk": "Kazakh",
    "lv": "Latvian", "lt": "Lithuanian", "mk": "Macedonian", "ms": "Malay", "ml": "Malayalam",
    "mr": "Marathi", "no": "Norwegian", "fa": "Persian", "pl": "Polish", "pt": "Portuguese",
    "pa": "Punjabi", "ro": "Romanian", "ru": "Russian", "sr": "Serbian", "sk": "Slovak",
    "sl": "Slovenian", "sw": "Swahili", "sv": "Swedish", "tl": "Tagalog", "ta": "Tamil",
    "te": "Telugu", "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu", "cy": "Welsh",
}


def translation_prompt(text, target_lang):
    """The default Hy-MT3 instruction. The model detects the source language itself."""
    return (
        f"Translate the following text into {LANGUAGE_NAMES[target_lang]}. Note that you should "
        f"only output the translated result without any additional explanation:\n\n{text}"
    )
