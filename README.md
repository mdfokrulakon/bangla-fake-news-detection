# সত্য যাচাই (Sotyo Jachai): Explainable Bangla Fake News Detection

Classifies Bangla news as authentic or fake, shows which words drove the decision,
and checks whether the model still works on publishers it has never seen.

**Dataset:** [BanFakeNews](https://www.kaggle.com/datasets/cryptexcode/banfakenews)
(Hossain et al., LREC 2020). Uses `Authentic-48K.csv` and `Fake-1K.csv`.

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh
python -m src.train
streamlit run app/streamlit_app.py
uvicorn api.main:app --reload      # docs at /docs
pytest -q
```

## Method
- Unicode NFC, URL/HTML removal, duplicate removal, Bangla-safe tokenizer
- Word (1-2) and character (2-4) TF-IDF
- Majority baseline, Complement NB, Logistic Regression, Linear SVM
- Threshold chosen on validation; test set used once
- PR-AUC and fake-class F1, since the classes are heavily imbalanced
- Publisher-held-out evaluation; `domain` is never a feature

## Results
Fill in from `reports/metrics.json` after training.

| Evaluation | PR-AUC | Fake F1 |
|---|---|---|
| Random split | | |
| Unseen publishers | | n/a |

## Limitations
- Judges writing style, not whether a claim is true.
- Few fake examples, many from particular sites, so bias is likely.
- News style changes over time; this is an older dataset.
