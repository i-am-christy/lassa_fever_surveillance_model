# Lassa Fever Tweet Surveillance

Detects tweets that report Lassa fever activity (cases, deaths, outbreaks, response) and extracts the Nigerian location they mention. A TF-IDF + Random Forest classifier is served through a FastAPI service.

## Project layout

```
data/
  raw/                  collected data (one file per source)
  labeled/              manually labeled tweets used for training
src/
  ingestion/            collection scripts, one per source
  preprocessing/        shared text cleaning
  labeling/             rule-based weak labeling
notebooks/
  preprocessing.ipynb   raw tweets -> English tweets ready for labeling
  training.ipynb        EDA, model comparison, exports the model to deploy/
deploy/                 FastAPI service, model artifacts, Dockerfile, render.yaml
```

## Data

| File | Contents |
|---|---|
| `data/raw/twitterapi_tweets.json` | 7,501 tweets (Apr–Aug 2025) from twitterapi.io; source of the labeled set |
| `data/raw/lassa_tweets_socialdata.csv` | 21,334 tweets (Jan 2018–Nov 2026) from SocialData, retweets excluded |
| `data/raw/lassa_tweets_socialdata_state.json` | Resume state for the SocialData collector |
| `data/raw/newsapi_articles.jsonl` | News articles from NewsAPI |
| `data/raw/other_platforms_lassa_data.csv` | Headlines from Google News RSS and NewsAPI |
| `data/labeled/tweets_labeled.csv` | 1,710 English tweets labeled relevant (642) / irrelevant (1,068) |

Tweet IDs are stored as strings. Don't let pandas or Excel parse them as numbers: 19-digit IDs lose their last digits.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

API keys go in a `.env` file at the project root (gitignored):

```
SOCIALDATA_API_KEY=...
NEWSAPI_KEY=...
TWITTERAPI_IO_KEY=...
```

## Collecting data

Run from any directory; every script writes to `data/raw/`.

```bash
python src/ingestion/social_data_scraping.py --budget 5.00              # tweets, hard USD cap, resumable
python src/ingestion/social_data_scraping.py --budget 5.00 --start 2018-01-01 --end 2023-01-01
python src/ingestion/newsapi.py                                         # last ~28 days of news
python src/ingestion/gdelt.py                                           # last ~90 days of news
python src/ingestion/other_platforms.py                                 # NCDC, WHO, Google News
python src/ingestion/twitterapi_tweets.py                               # twitterapi.io search
```

SocialData bills $0.0002 per returned tweet. The `--budget` cap counts all runs recorded in the state file.

## Labeling and training

```bash
python src/labeling/automatic_labelling.py      # rule-based labels; reports agreement with manual labels
```

Open `notebooks/training.ipynb` from the `notebooks/` folder and run all cells. It reads `data/labeled/tweets_labeled.csv` and writes `final_model.joblib` and `tfidf_vectorizer.joblib` to `deploy/`.

Current model, 30% held-out test set:

| Model | Accuracy | ROC AUC |
|---|---|---|
| Random Forest (deployed) | 0.934 | 0.966 |
| Logistic Regression | 0.936 | 0.963 |
| Multinomial Naive Bayes | 0.934 | 0.953 |

If you change the text cleaning in `training.ipynb`, change `preprocess_text` in `deploy/lassa_infer/model.py` to match. The saved vectorizer only works on text cleaned the same way.

## API

```bash
cd deploy
pip install -r requirements.txt
python -m nltk.downloader stopwords punkt punkt_tab
uvicorn app:app --port 8000
```

| Endpoint | Body | Response |
|---|---|---|
| `GET /health` | | `{"status": "ok"}` |
| `POST /predict` | `{"tweet": "NCDC confirms 12 Lassa fever deaths in Bauchi"}` | `{"is_relevant": true, "location": "Bauchi"}` |
| `POST /predict/batch` | `{"tweets": ["...", "..."]}` | `{"results": [{...}, {...}]}` |

`location` is set only for relevant tweets. It comes from spaCy NER (GPE/LOC), with a fallback list of Nigerian states.

### Deploying

- **Docker:** `docker build -t lassa-api deploy && docker run -p 8000:8000 lassa-api`
- **Render:** `deploy/render.yaml` defines the service (root directory `deploy`, health check `/health`).

`deploy/requirements.txt` is pinned: scikit-learn must stay at 1.7.1 to load the saved model, and numpy below 2 for spaCy 3.7.
