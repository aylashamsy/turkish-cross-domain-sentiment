"""Text cleaning and contact anonymization for HUMIR reviews."""

import html
import re
import unicodedata

import pandas as pd


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace and trim the ends of the review."""
    return re.sub(r"\s+", " ", text).strip()


def clean_html(text: str) -> str:
    """Decode entities and remove tags and malformed artifacts."""

    # Decode valid HTML entities
    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove known malformed HTML entities
    text = re.sub(r"&#\s*;", " ", text)

    # Normalize whitespace
    text = normalize_whitespace(text)

    return text


def normalize_unicode(text: str) -> str:
    """Normalize Unicode to NFC."""
    return unicodedata.normalize("NFC", text)


def turkish_lowercase(text: str) -> str:
    """Apply Turkish dotted and dotless I casing."""

    translation_table = str.maketrans({
        "I": "ı",
        "İ": "i"
    })

    text = text.translate(translation_table)

    return text.lower()


# Known e-mail providers
EMAIL_PROVIDERS = (
    r"hotmail|gmail|yahoo|outlook|"
    r"msn|mynet|live|icloud|yandex|"
    r"aol|protonmail|mail"
)

# Common domain extensions
DOMAIN_EXTENSIONS = (
    r"com|net|org|edu|gov|tr|info|biz"
)

# 1. Standard and spaced e-mail addresses
standard_email_pattern = (
    r"\b[A-Za-z0-9._%+-]+"
    r"\s*@\s*"
    r"[A-Za-z0-9-]+"
    r"(?:\s*\.\s*[A-Za-z0-9-]+)*"
    r"\s*\.\s*[A-Za-z]{2,}\b"
)

# 2. E-mail addresses with missing dots
malformed_email_pattern = (
    r"\b[A-Za-z0-9._%+-]+"
    r"\s*@\s*"
    r"[A-Za-z0-9-]+"
    r"\s+"
    rf"(?:{DOMAIN_EXTENSIONS})"
    r"(?:\s*\.\s*[A-Za-z]{2,})*"
    r"\b"
)

# 3. Incomplete e-mail addresses
incomplete_email_pattern = (
    r"\b[A-Za-z0-9._%+-]+"
    r"\s*@\s*"
    rf"(?:{EMAIL_PROVIDERS})"
    r"\b"
    r"(?!\s*\.[A-Za-z0-9])"
)

# 4. E-mails concatenated with another word
attached_email_pattern = (
    r"(?i:\b[A-Za-z0-9._%+-]+"
    r"\s*@\s*"
    rf"(?:{EMAIL_PROVIDERS})"
    r"\.(?:com|net))"
    r"(?=[A-ZÇĞİÖŞÜ])"
)

# Combined e-mail pattern
email_pattern = (
    rf"(?:{attached_email_pattern}|"
    rf"{standard_email_pattern}|"
    rf"{malformed_email_pattern}|"
    rf"{incomplete_email_pattern})"
)


# 1. Standard URLs with protocol or www
url_pattern = (
    r"(?:https?://|www\.)"
    r"[^\s<>\"']+"
)

# 2. URLs without protocol or www
bare_domain_pattern = (
    r"(?<![\w@])"
    r"(?:[A-Za-z0-9-]+\.)+"
    rf"(?:{DOMAIN_EXTENSIONS})"
    r"\b"
    r"(?:/[^\s<>\"']*)?"
)


mention_pattern = r"(?<![\w@:])@\w+"


def anonymize_contact_info(text: str) -> str:
    """Replace contacts in the original precedence order."""

    # Replace URLs while preserving trailing punctuation
    def replace_url(match: re.Match[str]) -> str:
        url = match.group()

        trailing = url[
            len(url.rstrip(".,!?;:)")):
        ]

        return " [url]" + trailing + " "

    # 1. Explicit URLs
    text = re.sub(
        url_pattern,
        replace_url,
        text,
        flags=re.IGNORECASE
    )

    # 2. Attached e-mail addresses
    text = re.sub(
        attached_email_pattern,
        " [email] ",
        text
    )

    # 3. Standard e-mail addresses
    text = re.sub(
        standard_email_pattern,
        " [email] ",
        text,
        flags=re.IGNORECASE
    )

    # 4. Malformed e-mail addresses
    text = re.sub(
        malformed_email_pattern,
        " [email] ",
        text,
        flags=re.IGNORECASE
    )

    # 5. Incomplete e-mail addresses
    text = re.sub(
        incomplete_email_pattern,
        " [email] ",
        text,
        flags=re.IGNORECASE
    )

    # 6. Bare domain URLs
    text = re.sub(
        bare_domain_pattern,
        replace_url,
        text,
        flags=re.IGNORECASE
    )

    # 7. User mentions
    text = re.sub(
        mention_pattern,
        " [user] ",
        text
    )

    # 8. Whitespace normalization
    text = normalize_whitespace(text)

    return text


def clean_text(text: object) -> str:
    """Clean one review in the established preprocessing order."""

    if pd.isna(text):
        return ""

    text = str(text)

    # 1. HTML cleaning
    text = clean_html(text)

    # 2. Unicode normalization
    text = normalize_unicode(text)

    # 3. Contact information anonymization
    text = anonymize_contact_info(text)

    # 4. Turkish lowercase conversion
    text = turkish_lowercase(text)

    # 5. Whitespace normalization
    text = normalize_whitespace(text)

    return text
