"""
Configuration for the Ticket Classification System.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Paths
RULEBOOK_PATH = os.path.join(BASE_DIR, "rulebook.json")
DATASET_PATH = os.path.join(BASE_DIR, "data", "customer_tickets.json")

# Model configs
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
RESPONSE_MODEL = "google/flan-t5-base"

# Priority weights
SENTIMENT_WEIGHT = 0.4
EMOTION_WEIGHT = 0.4
KEYWORD_WEIGHT = 0.2

# App settings
APP_TITLE = "Automated AI Support Engine"
APP_ICON = "🎫"
MAX_RESPONSE_LENGTH = 512
