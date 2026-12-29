"""Optional BanglaBERT fine-tuning. Run on a GPU (for example a Kaggle notebook):
pip install -r requirements-bert.txt && python -m src.train_banglabert
"""
import numpy as np
import torch
from datasets import Dataset
from normalizer import normalize
from sklearn.metrics import average_precision_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

from .config import SEED
from .data import load_data, random_split

NAME = "csebuetnlp/banglabert"


def main():
    tok = AutoTokenizer.from_pretrained(NAME)

    def encode(df):
        ds = Dataset.from_dict({"text": [normalize(t) for t in df["text"]],
                                "labels": df["y"].tolist()})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=256),
                      batched=True, remove_columns=["text"])

    train, val, test = random_split(load_data())
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2)
    args = TrainingArguments("banglabert-out", num_train_epochs=2, learning_rate=2e-5,
                             per_device_train_batch_size=16, per_device_eval_batch_size=32,
                             weight_decay=0.01, fp16=torch.cuda.is_available(),
                             save_strategy="no", report_to="none", seed=SEED)
    trainer = Trainer(model=model, args=args, train_dataset=encode(train),
                      data_collator=DataCollatorWithPadding(tok))
    trainer.train()
    for name, split in (("val", val), ("test", test)):
        out = trainer.predict(encode(split))
        prob = torch.softmax(torch.tensor(out.predictions), dim=1)[:, 1].numpy()
        print(name, "PR-AUC:", average_precision_score(np.array(out.label_ids), prob))
    trainer.save_model("banglabert-out/final")
    tok.save_pretrained("banglabert-out/final")


if __name__ == "__main__":
    main()
