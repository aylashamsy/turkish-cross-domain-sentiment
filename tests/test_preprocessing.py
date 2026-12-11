import unittest

from src.preprocessing import (
    anonymize_contact_info,
    clean_html,
    clean_text,
    normalize_unicode,
    turkish_lowercase,
)


contact_test_cases = [

    # Standard e-mails
    ("user@hotmail.com", "[email]"),
    ("user@example.com.tr", "[email]"),
    ("user@example.de", "[email]"),
    ("user@example.co.uk", "[email]"),

    # Malformed e-mails
    ("user@hotmail com", "[email]"),
    ("user @ hotmail com", "[email]"),
    ("user @ gmail.com", "[email]"),
    ("user@gmail . com", "[email]"),

    # Incomplete e-mails
    ("user@hotmail", "[email]"),
    ("user@gmail", "[email]"),
    ("user @ yahoo", "[email]"),

    # Attached e-mails
    ("user@hotmail.comGeleceğe",
     "[email] Geleceğe"),

    # URLs
    ("https://example.com", "[url]"),
    ("www.example.com", "[url]"),
    ("imdb.com", "[url]"),
    ("example.com.tr", "[url]"),
    ("imdb.com/title/123", "[url]"),
    ("www.example.com!", "[url]!"),

    # User mentions
    ("@example_user haklısın.",
     "[user] haklısın."),

    # Meaningful special character usage
    ("D@bbe", "D@bbe"),
    ("intik@m", "intik@m"),
    ("g@türdüğü", "g@türdüğü"),
    ("t@m@men", "t@m@men"),
    ("z@mansa", "z@mansa"),
    ("b@mbaşka", "b@mbaşka"),

    # Emoticons and emojis
    (":@", ":@"),
    (":@sırf", ":@sırf"),
    ("@@@@@@", "@@@@@@"),
    ("Harika! 😊", "Harika! 😊"),

    # Sentiment preservation
    ("Bu film güzel değil.",
     "Bu film güzel değil.")
]


class PreprocessingTests(unittest.TestCase):
    def test_turkish_lowercase(self):
        self.assertEqual(turkish_lowercase("I İ ÇĞÖŞÜ"), "ı i çğöşü")

    def test_html_cleaning(self):
        self.assertEqual(clean_html("&lt;b&gt;güzel&lt;/b&gt; &amp; &# ;"), "güzel &")

    def test_unicode_normalization(self):
        self.assertEqual(normalize_unicode("güzel"), "güzel")

    def test_existing_contact_examples(self):
        for original, expected in contact_test_cases:
            with self.subTest(original=original):
                self.assertEqual(anonymize_contact_info(original), expected)

    def test_pipeline_preserves_sentiment_punctuation_and_emoji(self):
        self.assertEqual(
            clean_text("<b>İYİ değil!</b> 😊 :@"),
            "iyi değil! 😊 :@",
        )
        self.assertEqual(clean_text(None), "")
