import unicodedata

# Older text spells chillu letters as consonant + virama + ZWJ.
CHILLU = {"ണ": "ൺ", "ന": "ൻ", "ര": "ർ", "ല": "ൽ", "ള": "ൾ", "ക": "ൿ"}


def normalize(text):
    """Keeps Malayalam vowel signs; drops punctuation and zero-width characters."""
    text = unicodedata.normalize("NFC", text)
    for base, chillu in CHILLU.items():
        text = text.replace(base + "\u0d4d\u200d", chillu)
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = "".join(c for c in text if not unicodedata.category(c).startswith("P"))
    return " ".join(text.lower().split())
