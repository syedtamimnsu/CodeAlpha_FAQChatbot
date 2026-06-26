"""
matcher.py
----------
Cosine similarity matching engine for the FAQ Chatbot.

Given a user query:
  1. Transform it to a TF-IDF vector using the fitted vectorizer.
  2. Compute cosine similarity against all FAQ question vectors.
  3. Return the best-matching answer and its confidence score.
  4. If the top score falls below a threshold, return a fallback message.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from preprocess import FAQPreprocessor


# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

SIMILARITY_THRESHOLD = 0.3   # minimum score to return a real answer
FALLBACK_MESSAGE = (
    "Sorry, I don't have an answer for that. "
    "Try rephrasing your question, or ask something about ML basics, "
    "deep learning, NLP, Python libraries, or AI careers."
)


# ------------------------------------------------------------------
# Matcher class
# ------------------------------------------------------------------

class FAQMatcher:
    """
    Matches a user question to the most similar FAQ using TF-IDF cosine similarity.

    Usage:
        matcher = FAQMatcher()
        answer, score = matcher.get_answer("What is gradient descent?")
    """

    def __init__(self, faq_path: str = "faq_data.json"):
        """
        Args:
            faq_path: Path to the FAQ JSON file passed to FAQPreprocessor.
        """
        self.preprocessor = FAQPreprocessor(faq_path=faq_path)

    def get_answer(self, user_input: str) -> tuple:
        """
        Find the best-matching FAQ answer for a user query.

        Args:
            user_input: Raw user question string.

        Returns:
            A tuple (answer: str, confidence: float) where:
              - answer is the matched FAQ answer or the fallback message.
              - confidence is the cosine similarity score (0.0 – 1.0).
                Returns 0.0 when the fallback is triggered.
        """
        # Handle empty or whitespace-only input
        if not user_input or not user_input.strip():
            return "Please type a question so I can help you!", 0.0

        # Handle very short inputs (less than 2 chars) that can't be vectorised
        if len(user_input.strip()) < 2:
            return "Your question seems too short. Could you elaborate?", 0.0

        # Vectorize user query
        query_vec = self.preprocessor.transform_query(user_input)

        # Compute cosine similarity against all FAQ vectors
        similarities = cosine_similarity(query_vec, self.preprocessor.tfidf_matrix).flatten()

        # Find the best match
        best_idx   = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])

        if best_score >= SIMILARITY_THRESHOLD:
            answer = self.preprocessor.answers[best_idx]
            return answer, round(best_score, 3)
        else:
            return FALLBACK_MESSAGE, 0.0

    def get_top_matches(self, user_input: str, top_n: int = 3) -> list:
        """
        Return the top N matching FAQ entries (for debugging/inspection).

        Args:
            user_input: Raw user question string.
            top_n:      Number of top matches to return.

        Returns:
            List of dicts with keys: 'question', 'answer', 'score'.
        """
        if not user_input or not user_input.strip():
            return []

        query_vec    = self.preprocessor.transform_query(user_input)
        similarities = cosine_similarity(query_vec, self.preprocessor.tfidf_matrix).flatten()
        top_indices  = np.argsort(similarities)[::-1][:top_n]

        return [
            {
                "question": self.preprocessor.questions[i],
                "answer":   self.preprocessor.answers[i],
                "score":    round(float(similarities[i]), 4),
            }
            for i in top_indices
        ]
