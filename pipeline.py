"""
Main Pipeline: Orchestrates sentiment analysis, emotion detection,
priority classification, and response generation.
"""
import json
import time
from models.sentiment_analyzer import SentimentAnalyzer
from models.emotion_detector import EmotionDetector
from models.priority_classifier import PriorityClassifier
from models.response_generator import ResponseGenerator
from config import SENTIMENT_MODEL, EMOTION_MODEL, RESPONSE_MODEL, RULEBOOK_PATH


class TicketPipeline:
    """End to end ticket analysis and response generation pipeline."""

    def __init__(self):
        self._initialized = False
        self.sentiment_analyzer = None
        self.emotion_detector = None
        self.priority_classifier = None
        self.response_generator = None
        self.rulebook = None

    def initialize(self, progress_callback=None):
        """Load all models. Accepts optional callback for progress updates."""
        if self._initialized:
            return

        steps = [
            ("Loading Sentiment Model (RoBERTa)...", self._load_sentiment),
            ("Loading Emotion Model (DistilRoBERTa)...", self._load_emotion),
            ("Loading Priority Classifier...", self._load_priority),
            ("Loading Response Generator (Flan-T5)...", self._load_response),
            ("Loading Rulebook...", self._load_rulebook),
        ]

        for i, (msg, func) in enumerate(steps):
            if progress_callback:
                progress_callback(msg, (i + 1) / len(steps))
            func()

        self._initialized = True

    def _load_sentiment(self):
        self.sentiment_analyzer = SentimentAnalyzer(SENTIMENT_MODEL)

    def _load_emotion(self):
        self.emotion_detector = EmotionDetector(EMOTION_MODEL)

    def _load_priority(self):
        self.priority_classifier = PriorityClassifier(RULEBOOK_PATH)

    def _load_response(self):
        self.response_generator = ResponseGenerator(RESPONSE_MODEL, RULEBOOK_PATH)

    def _load_rulebook(self):
        with open(RULEBOOK_PATH, "r") as f:
            self.rulebook = json.load(f)

    def process_ticket(self, text: str, ticket_info: dict = None) -> dict:
        """
        Process a single customer ticket through the full pipeline.

        Args:
            text: Customer message text
            ticket_info: Optional dict with order_id, product, amount, etc.

        Returns:
            Complete analysis result dict
        """
        if not self._initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")

        start_time = time.time()

        # Step 1: Sentiment Analysis
        sentiment_result = self.sentiment_analyzer.analyze(text)

        # Step 2: Emotion Detection
        emotion_result = self.emotion_detector.detect(text)

        # Step 3: Category Classification
        category_result = self.priority_classifier.classify_category(text)

        # Step 4: Priority Classification
        priority_result = self.priority_classifier.classify_priority(
            text, sentiment_result, emotion_result
        )

        # Step 5: Response Generation
        response_result = self.response_generator.generate(
            customer_text=text,
            sentiment_result=sentiment_result,
            emotion_result=emotion_result,
            priority_result=priority_result,
            category_result=category_result,
            ticket_info=ticket_info,
        )

        processing_time = time.time() - start_time

        return {
            "input_text": text,
            "ticket_info": ticket_info or {},
            "sentiment": sentiment_result,
            "emotion": emotion_result,
            "category": category_result,
            "priority": priority_result,
            "response": response_result,
            "processing_time_seconds": round(processing_time, 2),
        }

    def process_batch(self, tickets: list) -> list:
        """Process multiple tickets."""
        results = []
        for ticket in tickets:
            text = ticket.get("text", "")
            info = {k: v for k, v in ticket.items() if k != "text"}
            result = self.process_ticket(text, info)
            results.append(result)
        return results
