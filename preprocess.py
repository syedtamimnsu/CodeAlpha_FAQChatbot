"""
preprocess.py
-------------
NLP preprocessing pipeline for the FAQ Chatbot.

Steps applied to both FAQ questions and user input:
  1. Lowercase
  2. Tokenize (NLTK word_tokenize)
  3. Remove punctuation and stopwords
  4. Lemmatize (WordNetLemmatizer)
  5. Rejoin into a cleaned string

Also builds and returns a fitted TF-IDF vectorizer on the FAQ questions,
and the corresponding TF-IDF matrix used for cosine similarity matching.
"""

import re
import json
import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer


# ------------------------------------------------------------------
# Ensure required NLTK data is present (auto-downloads on first run)
# ------------------------------------------------------------------

def download_nltk_data() -> None:
    """Download NLTK corpora silently if not already present."""
    resources = {
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for path, name in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            print(f"[Preprocess] Downloading NLTK resource: {name} ...")
            nltk.download(name, quiet=True)


# Run at import time so the rest of the module can use NLTK safely
download_nltk_data()

# Initialise once at module level to avoid repeated construction
_lemmatizer = WordNetLemmatizer()
_stop_words  = set(stopwords.words("english"))


# ------------------------------------------------------------------
# Core preprocessing function
# ------------------------------------------------------------------

def preprocess_text(text: str) -> str:
    """
    Clean and normalise a text string using NLP techniques.

    Pipeline:
        lowercase -> remove non-alpha chars -> tokenize
        -> remove stopwords -> lemmatize -> rejoin

    Args:
        text: Raw input string (FAQ question or user message).

    Returns:
        Cleaned, lemmatized string ready for TF-IDF vectorisation.
        Returns an empty string if input is empty or whitespace-only.
    """
    if not text or not text.strip():
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove punctuation and special characters (keep letters and spaces)
    text = re.sub(r"[^a-z\s]", " ", text)

    # 3. Tokenize
    tokens = word_tokenize(text)

    # 4. Remove stopwords and single-character tokens
    tokens = [t for t in tokens if t not in _stop_words and len(t) > 1]

    # 5. Lemmatize
    tokens = [_lemmatizer.lemmatize(t) for t in tokens]

    return " ".join(tokens)


# ------------------------------------------------------------------
# FAQ loading and vectorizer building
# ------------------------------------------------------------------

class FAQPreprocessor:
    """
    Loads FAQ data, preprocesses questions, and fits a TF-IDF vectorizer.

    Attributes:
        faqs (list[dict]):         Raw FAQ list loaded from JSON.
        questions (list[str]):     Raw question strings.
        answers (list[str]):       Corresponding answer strings.
        clean_questions (list[str]):  Preprocessed question strings.
        vectorizer (TfidfVectorizer): Fitted TF-IDF vectorizer.
        tfidf_matrix (np.ndarray):    TF-IDF matrix of FAQ questions.
    """

    def __init__(self, faq_path: str = "faq_data.json"):
        """
        Args:
            faq_path: Path to the JSON file containing FAQ pairs.
        """
        self.faq_path = faq_path
        self.faqs: list         = []
        self.questions: list    = []
        self.answers: list      = []
        self.clean_questions: list = []
        self.vectorizer         = None
        self.tfidf_matrix       = None

        self._load_and_fit()

    def _load_and_fit(self) -> None:
        """Load FAQ JSON and build the TF-IDF matrix."""
        # Load FAQ pairs
        try:
            with open(self.faq_path, "r", encoding="utf-8") as f:
                self.faqs = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"[Error] FAQ data file not found at '{self.faq_path}'."
            )

        self.questions = [faq["question"] for faq in self.faqs]
        self.answers   = [faq["answer"]   for faq in self.faqs]

        # Preprocess each FAQ question
        self.clean_questions = [preprocess_text(q) for q in self.questions]

        # Build TF-IDF vectorizer on cleaned FAQ questions
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),   # unigrams + bigrams for better coverage
            min_df=1,
            max_df=0.95,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.clean_questions)

        print(f"[Preprocess] Loaded {len(self.faqs)} FAQ pairs.")
        print(f"[Preprocess] TF-IDF matrix shape: {self.tfidf_matrix.shape}")

    def transform_query(self, user_input: str) -> np.ndarray:
        """
        Preprocess and vectorize a user query using the fitted vectorizer.

        Args:
            user_input: Raw user question string.

        Returns:
            Sparse TF-IDF vector for the user query.
        """
        cleaned = preprocess_text(user_input)
        return self.vectorizer.transform([cleaned])
