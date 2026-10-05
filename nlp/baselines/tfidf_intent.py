"""TF-IDF + logistic regression baseline for intent.

Lifecycle role: the classical-ML comparison point. Character n-grams are
included alongside word n-grams because 21% of the dataset carries typos, and
a word-only vectoriser treats "reminde" as an unseen token.

Trained on train, hyper-parameters chosen on val, reported on test. The test
split is never touched during fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nlp.schema import Example

MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "tfidf_intent.joblib"


@dataclass
class TfidfIntentModel:
    pipeline: Any

    def predict(self, texts: list[str]) -> list[str]:
        return list(self.pipeline.predict(texts))

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        classes = self.pipeline.classes_
        return [dict(zip(classes, row, strict=True)) for row in self.pipeline.predict_proba(texts)]


def build_pipeline(c: float = 4.0) -> Any:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline, make_union

    word = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1, lowercase=True
    )
    # Character n-grams survive the typos that the word vectoriser cannot.
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, lowercase=True
    )
    return Pipeline(
        [
            ("features", make_union(word, char)),
            ("clf", LogisticRegression(C=c, max_iter=2000, class_weight="balanced")),
        ]
    )


def train(
    train_set: list[Example], val_set: list[Example], seed: int = 20251005
) -> tuple[TfidfIntentModel, dict[str, Any]]:
    """Fit on train, pick C on val. The test split is not consulted."""
    import numpy as np

    np.random.seed(seed)
    texts = [e.text for e in train_set]
    labels = [e.intent for e in train_set]
    val_texts = [e.text for e in val_set]
    val_labels = [e.intent for e in val_set]

    best: tuple[float, float, Any] = (-1.0, 1.0, None)
    sweep: list[dict[str, float]] = []
    for c in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        pipeline = build_pipeline(c)
        pipeline.fit(texts, labels)
        predicted = list(pipeline.predict(val_texts))
        accuracy = sum(1 for g, p in zip(val_labels, predicted, strict=True) if g == p) / len(
            val_labels
        )
        sweep.append({"C": c, "val_accuracy": round(accuracy, 4)})
        if accuracy > best[0]:
            best = (accuracy, c, pipeline)

    return TfidfIntentModel(pipeline=best[2]), {
        "chosen_C": best[1],
        "val_accuracy": round(best[0], 4),
        "sweep": sweep,
        "train_size": len(train_set),
    }


def save(model: TfidfIntentModel, path: Path = MODEL_PATH) -> None:
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model.pipeline, path)


def load(path: Path = MODEL_PATH) -> TfidfIntentModel:
    import joblib

    return TfidfIntentModel(pipeline=joblib.load(path))
