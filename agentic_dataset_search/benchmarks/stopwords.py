"""Vendored NLTK English stopwords.

Checked in so the list can't drift with the installed nltk_data version.
"""

import pathlib

STOPWORDS_PATH = pathlib.Path(__file__).parent / "stopwords.txt"
STOPWORDS = frozenset(STOPWORDS_PATH.read_text().split())
