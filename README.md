# AI Chatbot (Python + TF-IDF + Streamlit)

A modular, portfolio-ready conversational AI assistant built with **Python 3.12**, **scikit-learn** (TF-IDF + Logistic Regression intent classification), an **optional OpenAI-compatible LLM integration**, and a responsive **Streamlit** chat interface.

> **Note:** This repository is a rebuilt portfolio version of an earlier chatbot project, refactored for clean modular architecture, input validation, structured logging, and automated testing.

---

## Technology Stack

- **Language:** Python 3.12
- **NLP & Machine Learning:** scikit-learn (`TfidfVectorizer`, `LogisticRegression`), Joblib
- **Web Interface:** Streamlit
- **HTTP & Configuration:** HTTPX, python-dotenv
- **Testing & CI:** Pytest, GitHub Actions

---

## Features

- **Local NLP Intent Classification:** Normalizes user messages, extracts unigram/bigram TF-IDF features, and classifies intents with `LogisticRegression` paired with probability and cosine-similarity gating.
- **Optional LLM Fallback Routing:** Routes low-confidence or out-of-scope queries to any OpenAI-compatible Chat Completions endpoint (`OpenAI`, `Groq`, `OpenRouter`, local `Ollama`, etc.) via environment variables—no code changes required.
- **Intelligent Local Fallback:** Detects technical/coding queries, question forms, and borderline near-miss intents to return helpful, non-repetitive guidance even when offline or without an API key.
- **Responsive Streamlit Chat UI:**
  - Clean conversation layout with per-message timestamps
  - Source and confidence captions (`NLP Intent`, `LLM Fallback`, `Smart Fallback`)
  - Live confidence and cosine-similarity threshold sliders
  - Quick sample prompts, one-click model retraining, JSON chat export, and **Clear Chat** controls
- **Validation, Error Handling & Logging:** Strict JSON dataset schema validation, custom domain exceptions, and rotating file + console logging (`logs/chatbot.log`).
- **Automated Test Suite:** Unit, integration, and Streamlit `AppTest` UI smoke tests using `pytest` and `httpx.MockTransport`.

---

## Architecture

```
User Message (Streamlit UI)
        │
        ▼
  ChatbotEngine (src/engine.py)
        │
        ├──► 1. Text Normalization & TF-IDF Vectorization (src/nlp/preprocessor.py)
        │    └─► LogisticRegression + Cosine Similarity Gate (src/nlp/classifier.py)
        │          ├─[Matched]────────────────────────► Sample Intent Response
        │          └─[Unmatched]
        │                │
        ├──► 2. Optional LLM Client (src/llm_client.py, if LLM_ENABLED=true & API key set)
        │          ├─[Success]────────────────────────► LLM Response (with recent history)
        │          └─[Disabled / Error]
        │                │
        └──► 3. Intelligent Fallback Responder (src/fallback.py)
                   └─► Context & Near-Miss Aware Guidance
```

### Project Structure

```text
ai-chatbot-python/
├── app.py                     # Streamlit responsive chat interface
├── data/
│   └── intents.json           # Sample intent dataset (patterns & responses)
├── models/
│   └── .gitkeep               # Local trained model artifacts (*.joblib) stored here
├── src/
│   ├── __init__.py
│   ├── config.py              # Environment-driven AppConfig dataclass
│   ├── engine.py              # ChatbotEngine orchestration & ChatMessage models
│   ├── exceptions.py          # Custom application exceptions
│   ├── fallback.py            # Context-aware fallback responder
│   ├── llm_client.py          # Optional OpenAI-compatible httpx client
│   ├── logger.py              # Console + rotating file logging setup
│   ├── train.py               # CLI script to train & save the NLP model
│   └── nlp/
│       ├── __init__.py
│       ├── classifier.py      # TF-IDF + LogisticRegression classifier
│       ├── dataset.py         # JSON loader & schema validator
│       └── preprocessor.py    # Contraction expansion & text normalization
├── tests/
│   ├── test_app.py            # Streamlit AppTest UI smoke tests
│   ├── test_classifier.py     # Classifier fit, predict, and joblib roundtrip tests
│   ├── test_dataset.py        # Dataset schema validation tests
│   ├── test_engine.py         # Engine routing integration tests
│   ├── test_fallback.py       # Fallback responder tests
│   ├── test_llm_client.py     # Mocked HTTP tests for LLM client
│   └── test_preprocessor.py   # Text normalization & tokenization tests
├── .env.example               # Template for environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Installation

### Prerequisites

- **Python 3.12**

### Setup

1. **Clone the repository and enter the project folder:**

   ```bash
   git clone https://github.com/kaifk-dev/ai-chatbot-python.git
   cd ai-chatbot-python
   ```

2. **Create and activate a virtual environment:**

   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3.12 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **(Optional) Configure environment variables:**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` if you want to enable optional LLM routing:

   ```env
   LLM_ENABLED=true
   LLM_API_KEY=your_api_key_here
   LLM_BASE_URL=https://api.openai.com/v1
   LLM_MODEL=gpt-4o-mini
   ```

   > Never commit `.env` or real API keys. `.env` is excluded via `.gitignore`.

---

## Usage

### 1. Train the NLP Model

```bash
python -m src.train
```

This validates `data/intents.json`, fits the TF-IDF + Logistic Regression model, runs stratified cross-validation when class counts allow, and saves the serialized artifact to `models/intent_model.joblib`.

### 2. Launch the Streamlit App

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`).

### 3. Run the Automated Tests

```bash
pytest -v
```

---

## Customizing Intents

Edit `data/intents.json` to add new intent tags, training patterns, and responses. Each entry requires:

- `tag` (unique non-empty string)
- `patterns` (non-empty list of example phrases)
- `responses` (non-empty list of candidate replies)

After editing `data/intents.json`, retrain the model via `python -m src.train` or click **Retrain NLP** in the Streamlit sidebar.

---

## Model Evaluation & Dataset Limitations

Running `python -m src.train` on the bundled `data/intents.json` sample dataset produces the following measured results:

| Metric | Value | Notes |
| --- | --- | --- |
| Intent Classes | 14 | Defined in `data/intents.json` |
| Training Patterns | 113 | Short conversational utterances (~6–12 per class) |
| Training Accuracy | 1.0000 | In-sample fit on normalized word + char TF-IDF features |
| 5-Fold Stratified CV Accuracy | 0.5134 | Evaluated via `StratifiedKFold(n_splits=5)` |

**Why CV accuracy is modest (0.5134):** With only ~8 short patterns per class across 14 intents, held-out folds frequently contain phrasing or vocabulary unseen in the remaining 4 folds. That gap between training accuracy (1.0000) and 5-fold CV accuracy (0.5134) is expected for a compact starter dataset. To prevent forced wrong answers on unfamiliar phrasings, `IntentClassifier` pairs probability thresholding (`INTENT_CONFIDENCE_THRESHOLD=0.45`) with cosine-similarity gating (`INTENT_SIMILARITY_THRESHOLD=0.20`), routing low-confidence messages to the optional LLM client or the local fallback responder. Expanding `data/intents.json` with more diverse patterns per intent is the primary way to improve generalization.

---

## Automated Test & Verification Results

- **Pytest Suite (`pytest -v`):** **25 passed** across classifier training/persistence, JSON dataset validation, contraction/normalization preprocessing, fallback heuristics, mocked OpenAI-compatible HTTP client (`httpx.MockTransport`), engine routing, and Streamlit `AppTest` UI smoke flows.
- **GitHub Actions CI:** Automated workflow (`.github/workflows/ci.yml`) runs model training (`python -m src.train`) and `pytest -v` on Python 3.12.
- **Live External LLM Testing:** Pending — disabled by default unless `LLM_ENABLED=true` and `LLM_API_KEY` are configured in `.env`.

---

## Known Limitations

- **Closed-Set Local Classifier:** Without an external LLM configured, the TF-IDF classifier only answers intents represented in `data/intents.json`; out-of-scope queries trigger the local fallback responder.
- **Small Sample Dataset:** The bundled `data/intents.json` (113 patterns across 14 intents) is a compact starter set; unseen phrasings can fall below confidence thresholds unless additional domain examples are added.
- **Session-Scoped History:** Conversation history is stored in Streamlit's in-memory `st.session_state` (with optional JSON export) and is not persisted to a database.
- **English Text Normalization:** The contraction map and accent-stripping defaults in `src/nlp/preprocessor.py` target English text.
