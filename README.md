# সত্য যাচাই (Sotyo Jachai): Explainable Bangla Fake News Detection

A machine learning project that classifies Bangla news as **authentic** or **fake**, shows which words influenced the decision, and tests how well the model works on publishers it has never seen.

> This model analyzes **writing style**. It is not a fact checker.

## Features
- Bangla-safe text cleaning and tokenization
- Comparison of four models, including a majority baseline
- Publisher-held-out evaluation
- Word-level explanation of each prediction
- Streamlit web app and FastAPI REST API
- Tests, Dockerfile and GitHub Actions CI

## Dataset
[BanFakeNews](https://www.kaggle.com/datasets/cryptexcode/banfakenews) (Hossain et al., LREC 2020), using `Authentic-48K.csv` and `Fake-1K.csv`.

After removing empty and duplicate texts: **49,865 articles, 2.60% fake**.

## Method
1. Unicode NFC normalization, URL and HTML removal, lowercasing
2. TF-IDF features: word (1-2 grams) and character (2-4 grams)
3. Stratified 70/15/15 train, validation and test split
4. Decision threshold chosen on validation data only
5. Separate 5-fold evaluation where test publishers are absent from training. The publisher name is never a feature.

## Results

### Model comparison (validation set)
| Model | PR-AUC | Fake precision | Fake recall | Fake F1 | Macro F1 |
|---|---|---|---|---|---|
| Majority baseline | 0.026 | 0.026 | 1.000 | 0.051 | 0.025 |
| Complement Naive Bayes | 0.484 | 0.478 | 0.508 | 0.493 | 0.739 |
| Logistic Regression | 0.918 | 0.953 | 0.841 | 0.894 | 0.946 |
| **Linear SVM** | **0.940** | **0.950** | **0.877** | **0.912** | **0.955** |

### Final model: Linear SVM
| Evaluation | PR-AUC | Fake precision | Fake recall | Fake F1 | Macro F1 |
|---|---|---|---|---|---|
| Random split (test) | 0.964 | 0.971 | 0.876 | 0.921 | 0.960 |
| Unseen publishers (5-fold mean) | 0.796 | n/a | n/a | n/a | n/a |

PR-AUC drops from 0.964 to 0.796 on unseen publishers. This suggests the model partly relies on publisher writing style, so the random-split score alone is too optimistic.

![Confusion matrix](reports/confusion_matrix.png)

## Installation

```bash
git clone https://github.com/mdfokrulakon/bangla-fake-news-detection.git
cd bangla-fake-news-detection
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## Usage

Download the data (needs a Kaggle API token):

```bash
kaggle datasets download -d cryptexcode/banfakenews -p data/raw --unzip
```

Train the model:

```bash
python -m src.train
```

Run the web app:

```bash
streamlit run app/streamlit_app.py
```

Run the API (interactive docs at `http://localhost:8000/docs`):

```bash
uvicorn api.main:app --reload
```

Run the tests:

```bash
pytest -q
```

Docker (train the model first):

```bash
docker build -t sotyo-jachai .
docker run -p 8000:8000 sotyo-jachai
```

## Project Structure
```
├── api/            FastAPI service
├── app/            Streamlit app
├── data/raw/       Dataset (not committed)
├── models/         Trained model (not committed)
├── reports/        Metrics and confusion matrix
├── scripts/        Data download script
├── src/            Preprocessing, training and prediction
└── tests/          Unit and API tests
```

## Limitations
- It cannot verify whether a claim is true. A false story written in formal news style may be labeled authentic.
- Fake examples are few, so the model is likely to carry source and topic bias.
- The dataset is from around 2020, and news style and topics change.

## Future Work
- Fine-tune BanglaBERT (`src/train_banglabert.py`, not yet tested)
- Evaluate on newer data such as BanFakeNews-2.0

## Author
**Md Fokrul Akon** ([@mdfokrulakon](https://github.com/mdfokrulakon))

## License
See [LICENSE](LICENSE).
