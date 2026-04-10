import ast
import logging
import re
from typing import Dict, List, Optional, Tuple

import nltk
import pandas as pd
import torch
from nltk.corpus import stopwords
from torch.utils.data import Dataset
from transformers import AutoTokenizer

try:
    import spacy
except ImportError:
    spacy = None

logger = logging.getLogger(__name__)

CATEGORY_TO_ID = {
    "Environmental": 0,
    "Social": 1,
    "Governance": 2,
}

class ESGDataProcessor:

    def __init__(self, tokenizer_name: str = "microsoft/DialoGPT-small"):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})

        try:
            self.nlp = spacy.load("en_core_web_sm") if spacy is not None else None
        except OSError:
            logger.warning("spaCy model 'en_core_web_sm' is not installed; entity extraction falls back to regex.")
            self.nlp = None

        try:
            nltk.download("stopwords", quiet=True)
            nltk.download("punkt", quiet=True)
            self.stop_words = set(stopwords.words("english"))
        except Exception:
            self.stop_words = set()

    def load_data(self, data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        esg_data = pd.read_csv(f"{data_dir}/esg_score_text.csv")
        exec_data = pd.read_csv(f"{data_dir}/firm_exec.csv")
        logger.info("Loaded ESG data with shape %s", esg_data.shape)
        logger.info("Loaded executive data with shape %s", exec_data.shape)
        return esg_data, exec_data

    def clean_text(self, text: str) -> str:
        if pd.isna(text) or text == "":
            return ""

        if isinstance(text, str):
            stripped = text.strip()
            if stripped in {"[]", "[ ]", "['']", '[""]'}:
                return ""

            if stripped.startswith("[") and stripped.endswith("]"):
                try:
                    parsed = ast.literal_eval(stripped)
                    if isinstance(parsed, list):
                        text = " ".join(str(item) for item in parsed if str(item).strip())
                except (SyntaxError, ValueError):
                    text = stripped

        text = str(text)
        for token in ("\u3000", "\ufeff", "•", "·"):
            text = text.replace(token, " ")
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s\.\,\!\?\;\:\-\(\)\/\$%]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def extract_entities_and_relations(self, text: str) -> Dict:
        if not text:
            return {"entities": [], "relations": []}

        if self.nlp is None:
            entities = []
            for match in re.finditer(r"\b[A-Z][A-Za-z&\-\.\s]{2,}\b", text):
                entities.append({
                    "text": match.group(0).strip(),
                    "label": "ORG",
                    "start": match.start(),
                    "end": match.end(),
                })
            return {"entities": entities[:50], "relations": []}

        doc = self.nlp(text)
        entities = [{
            "text": ent.text,
            "label": ent.label_,
            "start": ent.start_char,
            "end": ent.end_char,
        } for ent in doc.ents]

        relations = []
        for token in doc:
            if token.dep_ in {"nsubj", "dobj", "pobj"} and token.head.pos_ == "VERB":
                relations.append({
                    "subject": token.text,
                    "relation": token.head.lemma_,
                    "object": token.head.text,
                })

        return {"entities": entities, "relations": relations}

    def create_knowledge_enhanced_text(self, text: str, entities: List[Dict]) -> str:
        enhanced_text = text
        for entity in entities:
            if entity["label"] in {"ORG", "MONEY", "PERCENT", "DATE"}:
                enhanced_text = enhanced_text.replace(
                    entity["text"],
                    f"[{entity['label']}] {entity['text']} [/{entity['label']}]",
                    1,
                )
        return enhanced_text

class ESGDataset(Dataset):

    def __init__(
        self,
        texts: List[str],
        original_texts: List[str],
        scores: List[float],
        categories: List[str],
        tokenizer,
        max_length: int = 512,
        mode: str = "stage1",
    ):
        self.texts = texts
        self.original_texts = original_texts
        self.scores = scores
        self.categories = categories
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mode = mode

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        text = self.texts[idx]
        original_text = self.original_texts[idx]
        score = float(self.scores[idx])
        category = self.categories[idx]

        if self.mode == "stage1":
            return self._get_stage1_item(text, score, category)
        if self.mode == "stage2":
            return self._get_stage2_item(text, original_text, score, category, idx)
        if self.mode == "stage3":
            return self._get_stage3_item(original_text, score, category)
        raise ValueError(f"Unknown mode: {self.mode}")

    def _tokenize(self, text: str):
        return self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

    def _get_stage1_item(self, text: str, score: float, category: str):
        instruction = (
            "Analyze the following ESG text and identify its primary ESG dimension. "
            "Dimension candidates: Environmental, Social, Governance.\n"
            f"Text: {text}"
        )
        encoding = self._tokenize(instruction)
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(CATEGORY_TO_ID[category], dtype=torch.long),
            "score": torch.tensor(score, dtype=torch.float32),
            "category": category,
        }

    def _get_stage2_item(self, text: str, original_text: str, score: float, category: str, idx: int):
        original_encoding = self._tokenize(text)
        counterfactual_text = self._generate_counterfactual(original_text, category)
        counterfactual_encoding = self._tokenize(counterfactual_text)
        return {
            "original_input_ids": original_encoding["input_ids"].squeeze(0),
            "original_attention_mask": original_encoding["attention_mask"].squeeze(0),
            "counterfactual_input_ids": counterfactual_encoding["input_ids"].squeeze(0),
            "counterfactual_attention_mask": counterfactual_encoding["attention_mask"].squeeze(0),
            "score": torch.tensor(score, dtype=torch.float32),
            "category": category,
            "idx": idx,
        }

    def _get_stage3_item(self, text: str, score: float, category: str):
        prompt = f"Analyze this ESG disclosure and explain the assigned {category} score.\nText: {text}"
        chosen_response = (
            f"The disclosure primarily concerns {category.lower()} performance. "
            f"The evidence supports a score of {score:.3f} because the text contains specific indicators, "
            "operational context, and risk-relevant details rather than vague claims."
        )
        rejected_response = f"This is about {category.lower()} and the score is {score:.3f}."
        return {
            "prompt": prompt,
            "chosen": chosen_response,
            "rejected": rejected_response,
            "score": torch.tensor(score, dtype=torch.float32),
            "category": category,
        }

    def _generate_counterfactual(self, text: str, category: str) -> str:
        counterfactual_mappings = {
            "Environmental": {
                "reduce": "increase",
                "improve": "worsen",
                "sustainable": "unsustainable",
                "clean": "polluting",
                "efficient": "inefficient",
            },
            "Social": {
                "diverse": "homogeneous",
                "inclusive": "exclusive",
                "safe": "unsafe",
                "fair": "unfair",
                "equal": "unequal",
            },
            "Governance": {
                "transparent": "opaque",
                "accountable": "unaccountable",
                "independent": "dependent",
                "ethical": "unethical",
                "compliant": "non-compliant",
            },
        }

        counterfactual_text = text
        replacements = counterfactual_mappings.get(category, {})
        for source, target in replacements.items():
            counterfactual_text = re.sub(source, target, counterfactual_text, flags=re.IGNORECASE)

        if counterfactual_text == text:
            counterfactual_text = (
                f"In contrast, the disclosure reveals weak {category.lower()} controls "
                f"and limited evidence of improvement. {text}"
            )
        return counterfactual_text

class ESGDataManager:

    def __init__(self, data_processor: ESGDataProcessor):
        self.processor = data_processor
        self.esg_data: Optional[pd.DataFrame] = None
        self.exec_data: Optional[pd.DataFrame] = None
        self.processed_data: Optional[pd.DataFrame] = None

    def load_and_process(
        self,
        data_dir: str,
        quick_test: bool = False,
        sample_size: Optional[int] = None,
        random_seed: int = 42,
    ) -> pd.DataFrame:
        self.esg_data, self.exec_data = self.processor.load_data(data_dir)
        self.processed_data = self._process_esg_data()

        if self.processed_data.empty:
            raise ValueError("No valid training samples were produced after preprocessing.")

        if quick_test and sample_size is None:
            sample_size = min(100, len(self.processed_data))

        if sample_size is not None:
            sample_size = min(sample_size, len(self.processed_data))
            self.processed_data = self.processed_data.sample(
                n=sample_size,
                random_state=random_seed,
            ).reset_index(drop=True)

        logger.info("Data processing completed with %d samples", len(self.processed_data))
        return self.processed_data

    def _process_esg_data(self) -> pd.DataFrame:
        processed = self.esg_data.copy()

        for col in ["E_Text", "S_Text", "G_Text"]:
            processed[col] = processed[col].apply(self.processor.clean_text)

        for col in ["E_Text", "S_Text", "G_Text"]:
            processed[f"{col}_entities"] = processed[col].apply(self.processor.extract_entities_and_relations)
            processed[f"{col}_enhanced"] = processed.apply(
                lambda row: self.processor.create_knowledge_enhanced_text(
                    row[col],
                    row[f"{col}_entities"]["entities"],
                ),
                axis=1,
            )

        processed_samples: List[Dict] = []
        for _, row in processed.iterrows():
            for prefix, category, score_col in [
                ("E", "Environmental", "e_score"),
                ("S", "Social", "s_score"),
                ("G", "Governance", "g_score"),
            ]:
                original_text = row[f"{prefix}_Text"]
                enhanced_text = row[f"{prefix}_Text_enhanced"]
                if not original_text:
                    continue
                processed_samples.append({
                    "text": enhanced_text,
                    "original_text": original_text,
                    "score": float(row[score_col]),
                    "category": category,
                    "company": row["conm"],
                    "year": row["Year"],
                    "cik": row["CIK"],
                })

        return pd.DataFrame(processed_samples)

    def create_datasets(self, tokenizer, stage: str = "stage1", random_seed: int = 42) -> Tuple[ESGDataset, ESGDataset]:
        if self.processed_data is None:
            raise ValueError("Data not processed yet. Call load_and_process first.")

        shuffled = self.processed_data.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
        train_size = int(0.8 * len(shuffled))
        train_data = shuffled.iloc[:train_size]
        val_data = shuffled.iloc[train_size:]

        train_dataset = ESGDataset(
            texts=train_data["text"].tolist(),
            original_texts=train_data["original_text"].tolist(),
            scores=train_data["score"].tolist(),
            categories=train_data["category"].tolist(),
            tokenizer=tokenizer,
            mode=stage,
        )
        val_dataset = ESGDataset(
            texts=val_data["text"].tolist(),
            original_texts=val_data["original_text"].tolist(),
            scores=val_data["score"].tolist(),
            categories=val_data["category"].tolist(),
            tokenizer=tokenizer,
            mode=stage,
        )
        return train_dataset, val_dataset

    def get_statistics(self) -> Dict:
        if self.processed_data is None or self.processed_data.empty:
            return {}

        return {
            "total_samples": len(self.processed_data),
            "categories": self.processed_data["category"].value_counts().to_dict(),
            "score_distribution": self.processed_data.groupby("category")["score"].describe().to_dict(),
            "companies": int(self.processed_data["company"].nunique()),
            "years": sorted(self.processed_data["year"].dropna().unique().tolist()),
        }
