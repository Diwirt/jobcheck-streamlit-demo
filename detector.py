"""CPU inference using the exported DistilBERT and LightGBM models."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.special import expit, logit
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_DIR = Path(__file__).resolve().parent / "models"


@dataclass(frozen=True)
class Scores:
    distilbert: float
    lightgbm: float
    ensemble: float
    threshold: float

    @property
    def flagged(self) -> bool:
        return self.ensemble >= self.threshold


@dataclass(frozen=True)
class Detector:
    tokenizer: Any
    bert: torch.nn.Module
    pipeline: dict
    lightgbm: Any
    weight: float
    threshold: float
    max_length: int

    def score(self, posting: dict) -> Scores:
        title = posting.get("title", "")
        description = posting.get("description", "")
        text = " ".join(f"{title} {description}".split()).lower()
        tokens = self.tokenizer(text, truncation=True, max_length=self.max_length, return_tensors="pt")
        with torch.inference_mode():
            bert_score = self.bert(**tokens).logits.sigmoid().item()

        features = self._extract_features(posting)
        lgbm_score = float(self.lightgbm.predict(features, num_threads=1)[0])
        bert_logit, lgbm_logit = logit(np.clip([bert_score, lgbm_score], 1e-6, 1 - 1e-6))
        ensemble = expit(self.weight * bert_logit + (1 - self.weight) * lgbm_logit)
        return Scores(bert_score, lgbm_score, float(ensemble), self.threshold)

    def _extract_features(self, posting: dict) -> sparse.csr_matrix:
        transformers = self.pipeline["transformers"]
        parts = []
        for group in self.pipeline["selected_groups"]:
            if group.startswith("text_"):
                field = group.removeprefix("text_")
                text = " ".join(str(posting.get(field, "")).split()).lower()
                parts.append(transformers[group].transform([text]))
            elif group.startswith("cat_"):
                field = group.removeprefix("cat_")
                value = str(posting.get(field, "")).strip().lower() or "missing"
                parts.append(transformers[group].transform(pd.DataFrame({field: [value]})))
            elif group == "binary_flags":
                flags = [float(posting.get(field, 0)) for field in self.pipeline["bin_cols"]]
                parts.append(sparse.csr_matrix(np.array([flags], dtype=np.float32)))
            else:
                raise ValueError(f"Unsupported feature group in model export: {group}")
        return sparse.hstack(parts, format="csr")


def load_detector() -> Detector:
    bert_dir = MODEL_DIR / "distilbert"
    lgbm_dir = MODEL_DIR / "lightgbm_ensemble"
    cfg = json.loads((lgbm_dir / "config.json").read_text(encoding="utf-8"))
    bert_cfg = json.loads((bert_dir / "project_config.json").read_text(encoding="utf-8"))
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    return Detector(
        tokenizer=AutoTokenizer.from_pretrained(bert_dir, local_files_only=True),
        bert=AutoModelForSequenceClassification.from_pretrained(
            bert_dir, local_files_only=True, use_safetensors=True
        ).eval(),
        pipeline=joblib.load(lgbm_dir / "feature_pipeline.joblib"),
        lightgbm=joblib.load(lgbm_dir / "lightgbm.joblib").booster_,
        weight=cfg["distilbert_weight"],
        threshold=cfg["ensemble_threshold"],
        max_length=bert_cfg["max_len"],
    )
