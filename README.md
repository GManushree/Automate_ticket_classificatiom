# 🎫 TechNova AI Support Intelligence

**Automated Ticket Classification, Sentiment Detection & Smart Response Generation**

A production level customer support intelligence system that automatically analyzes incoming tickets, classifies their priority, detects customer emotions, and generates contextually appropriate responses guided by company policies.

---

## 🏗️ Architecture

```
Customer Message
       │
       ▼
┌──────────────────┐
│ Sentiment Analysis│ ── RoBERTa (twitter-roberta-base-sentiment)
│  (Positive/Neg)  │
└───────┬──────────┘
        │
        ▼
┌──────────────────┐
│ Emotion Detection │ ── DistilRoBERTa (emotion-english-distilroberta)
│ (anger/joy/fear) │
└───────┬──────────┘
        │
        ▼
┌──────────────────┐
│ Category Classifier│ ── Keyword Matching + Rulebook
│(refund/shipping) │
└───────┬──────────┘
        │
        ▼
┌──────────────────┐
│ Priority Classifier│ ── Weighted Multi Signal Scoring
│ (P1/P2/P3/P4)   │
└───────┬──────────┘
        │
        ▼
┌──────────────────┐
│ Response Generator│ ── Flan-T5 + Rulebook Guided Prompting
│  (Smart Reply)   │
└──────────────────┘
```

## ✨ Key Features

**Sentiment Analysis** — Uses fine tuned RoBERTa to classify customer sentiment on a granular scale from Very Negative to Very Positive with confidence scores.

**Emotion Detection** — Uses DistilRoBERTa to identify 7 emotions (anger, disgust, fear, sadness, surprise, neutral, joy) with mixed emotion detection.

**Priority Classification** — Multi signal weighted scoring combining sentiment urgency (40%), emotion urgency (40%), and keyword matching (20%) to assign P1 through P4 priority levels.

**Category Detection** — Automatic ticket categorization into refund, shipping, technical support, billing, account, product inquiry, complaint, or feedback.

**Rulebook Guided Response Generation** — Flan-T5 generates responses grounded in a comprehensive policy rulebook covering refund windows, shipping timelines, warranty periods, escalation protocols, and compensation matrices.

**Escalation Detection** — Automatic detection of escalation triggers like requests for managers, legal threats, or repeated contact attempts.

---

## 🚀 Setup and Installation

### Prerequisites
- Python 3.9 or higher
- pip package manager
- 4GB+ RAM (for model loading)

### Step 1: Clone or Download
Place the entire `ticket_classifier` folder in your desired location.

### Step 2: Create Virtual Environment (recommended)
```bash
cd ticket_classifier
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Generate Dataset
```bash
python data/generate_dataset.py
```

### Step 5: Run the Application
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 📁 Project Structure

```
ticket_classifier/
├── app.py                          # Streamlit frontend (main entry)
├── config.py                       # Configuration and model paths
├── pipeline.py                     # Main orchestration pipeline
├── rulebook.json                   # Company policy rulebook
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── models/
│   ├── __init__.py
│   ├── sentiment_analyzer.py       # RoBERTa sentiment analysis
│   ├── emotion_detector.py         # DistilRoBERTa emotion detection
│   ├── priority_classifier.py      # Multi signal priority scoring
│   └── response_generator.py       # Flan-T5 guided response generation
├── data/
│   ├── generate_dataset.py         # Synthetic ticket generator
│   └── customer_tickets.json       # Generated dataset
└── utils/
    └── __init__.py
```

---

## 🧠 How Response Generation Works

The system avoids hallucination through a multi layered approach:

1. **Policy Grounding**: Every response is generated with explicit policy context injected into the prompt. The model does not make up refund timelines or shipping estimates; it uses values from `rulebook.json`.

2. **Template Augmentation**: The raw model output is augmented with structured response sections (greeting, empathy, action items, closing) that are policy compliant by construction.

3. **Category Aware Actions**: Different categories trigger different action generation paths. A refund request gets refund window checks and processing timelines. A shipping complaint gets tracking and reshipment information.

4. **Empathy Calibration**: The empathy level is automatically adjusted based on detected sentiment and emotion, ensuring angry customers receive high empathy acknowledgment while simple inquiries get friendly but efficient responses.

5. **Forbidden Phrase Filtering**: All responses are filtered against a list of phrases that should never appear in customer communications.

6. **Compensation Matrix**: Based on the severity assessment, the system recommends appropriate compensation options with auto approval or manager approval flags.

---

## 📊 Models Used

| Component | Model | Source |
|-----------|-------|--------|
| Sentiment | `cardiffnlp/twitter-roberta-base-sentiment-latest` | HuggingFace |
| Emotion | `j-hartmann/emotion-english-distilroberta-base` | HuggingFace |
| Response | `google/flan-t5-base` | HuggingFace |
| Priority | Custom weighted multi signal classifier | Built in |
| Category | Keyword matching with rulebook | Built in |

---

## ⚙️ Configuration

Edit `config.py` to adjust:
- Model names/paths
- Priority weights
- Max response length

Edit `rulebook.json` to adjust:
- Company policies (refund windows, shipping times, warranty)
- Priority rules and SLA targets
- Category keywords
- Escalation triggers
- Response templates
- Compensation matrix
- Forbidden phrases

---

## 📝 Notes

- First run will download models from HuggingFace (~2GB). Subsequent runs use cached models.
- The system works entirely offline after the initial model download.
- For production deployment, consider using a GPU for faster inference.
- The rulebook is fully customizable for any company's policies.
