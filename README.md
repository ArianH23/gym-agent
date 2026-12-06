# Fitness RAG Agent

A multi-tool agentic system built with LangGraph that answers natural language questions about a 20,000-row fitness dataset.

## Architecture

- **Router** — LLM-based intent classifier (Gemini) routing queries to the appropriate tool
- **query_dataset** — generates and executes pandas code against the dataset to answer statistical questions
- **predict_calories** — extracts user features from natural language and runs a trained GradientBoosting regression model
- **retrieve_context** — semantic search over a ChromaDB collection of exercise descriptions (name + muscles + instructions), sourced from [free-exercise-db](https://github.com/yuhonas/free-exercise-db) and matched against the project's exercise list via fuzzy matching (see `match_review.md`)
- **generate_answer** — synthesizes tool outputs into natural language responses via Gemini

## UI

`app.py` is a Streamlit chat interface for the agent: submit a question, see the conversation history, and (for transparency) which node handled each query plus the retrieved document names for `retrieve_context` answers. A sidebar offers example questions covering each tool. See [Setup](#setup) for how to run it.

## Stack

LangGraph, LangChain, Gemini, scikit-learn, pandas, ChromaDB, Streamlit, MLflow

## Evaluation & Tracking

- **Model training** (`models/train_model.py`) logs params, metrics (MAE, R²), and the trained model itself to MLflow under the `calorie_predictor` experiment.
- **Retrieval evaluation** (`scripts/eval_retrieve_context.py`) runs the 8 hand-picked `retrieve_context` eval queries (see Known Limitations below), and for each one logs an MLflow run: the query as a param, the top-3 retrieved documents' distances as metrics, and the synthesized final answer as a logged artifact. This also writes a human-readable `eval_results.md` summary (retrieved docs + scores + final answer per query) for quick review without opening the MLflow UI.

## Known Limitations

1. **Retrieval quality depends on document density per exercise.** Of the 47 confirmed exercises in the ChromaDB collection, 38 have only 1 matched document. Any top-3 retrieval for those exercises structurally has to pull in unrelated filler to fill the remaining slots, regardless of embedding model — there's simply nothing else on-topic to retrieve.
2. **Gemini embeddings were evaluated as an alternative to ChromaDB's default (MiniLM) and reverted.** Swapping to Gemini's `gemini-embedding-001` did not improve semantic discrimination in this narrow, vocabulary-overlapping domain. It also compressed similarity scores into a tight band (~0.84–0.90 regardless of relevance) versus MiniLM's wider spread (~0.42–0.70), making similarity scores a less useful confidence signal. The default MiniLM embedding function is what's currently in use.

   The underlying discrimination weakness is a recurring pattern in this domain, not a one-off — confirmed with three separate documented examples:
   - **"What muscles does a Pull-up work?"** — correct top-1 (Pullups, 0.568), but ranks 2–3 are unrelated (Face Pull 0.562, Incline Push-Up/Pushups ~0.55–0.56), with too small a score gap for any threshold to separate signal from noise.
   - **"What muscles does a Bulgarian Split Squat target?"** — correct top-1 (Split Squats, 0.564), but ranks 2–3 are other squat variants (Plyo Squats 0.531, Pistol Squats 0.522) that are topically related but not what was asked, the same discrimination weakness surfacing within a broader family of similar exercises.
   - **"What muscles do Lateral Raises target?"** — worse: the correct document ("Seated Side Lateral Raise") isn't even in the top 3. It ranks **14th of 48** at similarity 0.491, below three unrelated exercises (Cable Shoulder Press, Incline Push-Up, Rear Leg Raises, all 0.51–0.52). The right answer exists in the collection but the embedding model fails to surface it at all.

   Trying alternate candidate variants for Lateral Raises to work around this was considered and rejected — that would mask the underlying embedding weakness rather than fix it.
3. **The source data (free-exercise-db) has inconsistent muscle attribution across variants of the same base exercise.** For example, different Bench Press variants disagree on whether the primary muscle is chest or triceps depending on equipment. This is a source-data limitation, not a retrieval or synthesis bug — `generate_answer` reports what's in the retrieved documents faithfully.

Every exercise in the project's list has at least one matched document in the collection. Further embedding-function or similarity-threshold tuning is not planned.

## Setup

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Add your Google API key to `.env`:
```
GOOGLE_API_KEY=your_key_here
```

Run a single test query from the command line:
```bash
python run_test.py
```

Run the Streamlit chat UI:
```bash
streamlit run app.py
```

Model artifacts (`models/*.pkl`) are committed directly. To regenerate them from scratch, run:
```bash
python -m models.train_model
```

## Run the API

The calorie model is also served as a FastAPI app (`main.py`). Build and run it with Docker:

```bash
docker build -t calorie-api .
docker run --rm -p 8000:8000 calorie-api
```

Check that it is up, then ask for a prediction:

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Age": 30, "Gender": "Male", "Weight_kg": 75, "Height_m": 1.78, "Session_Duration_hours": 1.0, "Workout_Type": "Strength", "Experience_Level": 2, "Workout_Frequency_days_per_week": 4}'
```

The response looks like `{"predicted_calories": 1077.55}`. Interactive docs are at `http://127.0.0.1:8000/docs`. On Windows PowerShell, use `curl.exe` instead of `curl`, which is an alias for something else there.
