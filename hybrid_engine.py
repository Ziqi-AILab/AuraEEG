import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

from base_model import AuraESGBaseModel
from config import ESGConfig, SystemConfig
from knowledge_graph import ESGKnowledgeGraph

logger = logging.getLogger(__name__)

@dataclass
class AnalysisResult:

    primary_classification: str
    confidence_score: float
    reasoning_analysis: str
    key_evidence: List[str]
    causal_chains: List[Dict]
    risk_assessment: Dict[str, float]
    score_prediction: float
    attention_weights: Optional[torch.Tensor] = None
    processing_time: float = 0.0
    verification_status: str = "verified"

class FastClassifier(nn.Module):

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 256,
        num_classes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )
        self.confidence_estimator = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.classifier(embeddings)
        confidence = self.confidence_estimator(embeddings)
        return logits, confidence

class ReasoningEngine:

    def __init__(
        self,
        model: AuraESGBaseModel,
        tokenizer: AutoTokenizer,
        knowledge_graph: ESGKnowledgeGraph,
        device: torch.device,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.knowledge_graph = knowledge_graph
        self.device = device
        self.esg_categories = ESGConfig().esg_categories

    def analyze_with_reasoning(
        self,
        text: str,
        initial_prediction: str,
        confidence: float,
    ) -> AnalysisResult:
        start_time = time.time()
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
            padding=True,
        ).to(self.device)

        knowledge_context = self._get_knowledge_context(text)
        causal_analysis = self._perform_causal_reasoning(inputs, text)
        reasoning_analysis = self._generate_explanation(inputs, initial_prediction, knowledge_context)
        risk_assessment = self._assess_risks(text, causal_analysis)
        score_prediction = self._predict_score(inputs, initial_prediction)
        key_evidence = self._extract_key_evidence(text, knowledge_context)
        attention_weights = self._get_attention_weights(inputs)
        verification_status = self._verify_analysis(confidence, causal_analysis, risk_assessment)

        return AnalysisResult(
            primary_classification=initial_prediction,
            confidence_score=confidence,
            reasoning_analysis=reasoning_analysis,
            key_evidence=key_evidence,
            causal_chains=causal_analysis.get("causal_chains", []),
            risk_assessment=risk_assessment,
            score_prediction=score_prediction,
            attention_weights=attention_weights,
            processing_time=time.time() - start_time,
            verification_status=verification_status,
        )

    def _get_knowledge_context(self, text: str) -> Dict:
        try:
            query_results = self.knowledge_graph.query_knowledge(text, top_k=5)
        except Exception as exc:
            logger.warning("Knowledge context extraction failed: %s", exc)
            query_results = []

        entities = [result["entity"] for result in query_results]
        relations: List[Dict] = []
        for result in query_results:
            relations.extend(result.get("relations", []))

        return {
            "entities": entities,
            "relations": relations,
            "context_embeddings": [result.get("similarity", 0.0) for result in query_results],
        }

    def _perform_causal_reasoning(self, inputs: Dict, text: str) -> Dict:
        self.model.eval()
        counterfactual_text = self._generate_counterfactual(text)
        if not counterfactual_text:
            return {
                "causal_strength": 0.0,
                "counterfactual_text": "",
                "causal_chains": [],
                "causal_confidence": 0.0,
            }

        cf_inputs = self.tokenizer(
            counterfactual_text,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                counterfactual_input_ids=cf_inputs["input_ids"],
                counterfactual_attention_mask=cf_inputs["attention_mask"],
                task="causal_reasoning",
            )

        causal_logits = outputs.get("causal_logits")
        if causal_logits is None:
            return {
                "causal_strength": 0.0,
                "counterfactual_text": counterfactual_text,
                "causal_chains": [],
                "causal_confidence": 0.0,
            }

        causal_probs = torch.sigmoid(causal_logits).cpu().numpy()
        return {
            "causal_strength": float(causal_probs[0, 0] - causal_probs[0, 1]),
            "counterfactual_text": counterfactual_text,
            "causal_chains": self._extract_causal_chains(text, counterfactual_text),
            "causal_confidence": float(np.max(causal_probs)),
        }

    def _generate_counterfactual(self, text: str) -> str:
        positive_words = ["excellent", "outstanding", "significant", "substantial", "effective"]
        negative_words = ["poor", "inadequate", "minimal", "concerning", "ineffective"]

        counterfactual = text
        for source, target in zip(positive_words, negative_words):
            counterfactual = re.sub(source, target, counterfactual, flags=re.IGNORECASE)
        for source, target in zip(negative_words, positive_words):
            counterfactual = re.sub(source, target, counterfactual, flags=re.IGNORECASE)

        if counterfactual == text:
            return f"In contrast, the disclosure presents weaker ESG evidence and limited operational follow-through. {text}"
        return counterfactual

    def _extract_causal_chains(self, original: str, counterfactual: str) -> List[Dict]:
        causal_indicators = [
            "because",
            "due to",
            "as a result",
            "leads to",
            "causes",
            "results in",
            "therefore",
            "consequently",
            "thus",
            "hence",
        ]
        chains = []
        for indicator in causal_indicators:
            if indicator in original.lower():
                index = original.lower().find(indicator)
                chains.append({
                    "indicator": indicator,
                    "context": original[max(0, index - 50):index + 100],
                    "strength": 0.7,
                    "type": "explicit",
                })
        if not chains and counterfactual:
            chains.append({
                "indicator": "counterfactual_shift",
                "context": counterfactual[:150],
                "strength": 0.5,
                "type": "implicit",
            })
        return chains

    def _generate_explanation(self, inputs: Dict, prediction: str, knowledge_context: Dict) -> str:
        try:
            self.model.eval()
            with torch.no_grad():
                generated = self.model.generate_explanation(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_length=256,
                    temperature=0.3,
                )
            if generated.size(1) > 0:
                decoded = self.tokenizer.decode(generated[0], skip_special_tokens=True).strip()
                if decoded:
                    return decoded
        except Exception as exc:
            logger.warning("Explanation generation failed: %s", exc)
        return self._create_template_explanation(prediction, knowledge_context)

    def _create_template_explanation(self, prediction: str, knowledge_context: Dict) -> str:
        entities = knowledge_context.get("entities", [])
        bullet_text = self._format_entities(entities)
        return (
            f"Primary classification: {prediction}\n"
            f"Key graph evidence:\n{bullet_text}\n"
            "The reasoning path combines frozen graph retrieval, counterfactual comparison, "
            "and task-specific scoring heads to verify whether the disclosure contains actionable ESG evidence."
        )

    def _format_entities(self, entities: List[str]) -> str:
        if not entities:
            return "- Standard ESG considerations"
        return "\n".join(f"- {entity.replace('_', ' ').title()}" for entity in entities[:5])

    def _assess_risks(self, text: str, causal_analysis: Dict) -> Dict[str, float]:
        risks = {
            "regulatory_risk": 0.0,
            "reputational_risk": 0.0,
            "operational_risk": 0.0,
            "financial_risk": 0.0,
            "strategic_risk": 0.0,
        }
        risk_keywords = {
            "regulatory_risk": ["compliance", "regulation", "legal", "penalty", "violation"],
            "reputational_risk": ["scandal", "controversy", "negative", "criticism", "boycott"],
            "operational_risk": ["disruption", "failure", "accident", "incident", "breakdown"],
            "financial_risk": ["cost", "loss", "expensive", "budget", "financial impact"],
            "strategic_risk": ["competition", "market", "strategic", "long-term", "positioning"],
        }

        text_lower = text.lower()
        for risk_type, keywords in risk_keywords.items():
            score = 0.2 * sum(keyword in text_lower for keyword in keywords)
            if causal_analysis.get("causal_strength", 0.0) < 0:
                score += abs(causal_analysis["causal_strength"]) * 0.3
            risks[risk_type] = min(1.0, score)
        return risks

    def _predict_score(self, inputs: Dict, prediction: str) -> float:
        try:
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    task="regression",
                )
            scores = outputs.get("scores")
            if scores is not None:
                return float(scores[0].detach().cpu().item())
        except Exception as exc:
            logger.warning("Score prediction failed: %s", exc)

        category_scores = {
            "Environmental": 0.1,
            "Social": 0.05,
            "Governance": 0.15,
        }
        return category_scores.get(prediction, 0.0)

    def _extract_key_evidence(self, text: str, knowledge_context: Dict) -> List[str]:
        evidence: List[str] = []
        entities = knowledge_context.get("entities", [])
        sentences = [sentence.strip() for sentence in text.split(".") if len(sentence.strip()) > 20]

        for sentence in sentences:
            if any(entity.lower() in sentence.lower() for entity in entities):
                evidence.append(sentence)

        esg_keywords = [
            "sustainability",
            "carbon",
            "emission",
            "energy",
            "water",
            "diversity",
            "employee",
            "safety",
            "community",
            "human rights",
            "governance",
            "board",
            "compliance",
            "ethics",
            "transparency",
        ]
        for sentence in sentences:
            if sum(keyword in sentence.lower() for keyword in esg_keywords) >= 2:
                evidence.append(sentence)

        return list(dict.fromkeys(evidence))[:5]

    def _get_attention_weights(self, inputs: Dict) -> Optional[torch.Tensor]:
        try:
            self.model.eval()
            with torch.no_grad():
                attention_data = self.model.get_attention_weights(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )
            if attention_data and "attentions" in attention_data and attention_data["attentions"] is not None:
                last_layer_attention = attention_data["attentions"][-1]
                return last_layer_attention.mean(dim=1)
        except Exception as exc:
            logger.warning("Attention extraction failed: %s", exc)
        return None

    def _verify_analysis(
        self,
        confidence: float,
        causal_analysis: Dict,
        risk_assessment: Dict[str, float],
    ) -> str:
        issues = []
        if confidence < 0.5:
            issues.append("low_confidence")
        if abs(causal_analysis.get("causal_strength", 0.0)) < 0.1:
            issues.append("weak_causal_signal")
        if sum(score > 0.7 for score in risk_assessment.values()) > 3:
            issues.append("multiple_high_risks")

        if not issues:
            return "verified"
        if len(issues) == 1:
            return "caution"
        return "requires_review"

class HybridDecisionEngine:

    def __init__(
        self,
        reasoning_model: AuraESGBaseModel,
        tokenizer: AutoTokenizer,
        knowledge_graph: ESGKnowledgeGraph,
        system_config: SystemConfig,
        device: torch.device,
    ):
        self.reasoning_model = reasoning_model
        self.tokenizer = tokenizer
        self.knowledge_graph = knowledge_graph
        self.config = system_config
        self.device = device

        self.esg_categories = ESGConfig().esg_categories
        self.category_map = {i: cat for i, cat in enumerate(self.esg_categories)}
        self.reverse_category_map = {cat: i for i, cat in enumerate(self.esg_categories)}

        self.fast_classifier = FastClassifier(
            input_dim=reasoning_model.hidden_size,
            num_classes=len(self.esg_categories),
        ).to(device)
        self.reasoning_engine = ReasoningEngine(reasoning_model, tokenizer, knowledge_graph, device)
        self.embedding_model = reasoning_model.base_model

        logger.info("Hybrid Decision Engine initialized")

    def analyze(self, text: str) -> AnalysisResult:
        logger.info("Starting hybrid analysis for text of length %d", len(text))
        initial_result = self._fast_classification(text)
        prediction = initial_result["prediction"]
        confidence = initial_result["confidence"]

        if confidence >= self.config.fast_classifier_threshold:
            result = self._create_basic_result(text, prediction, confidence)
        else:
            result = self.reasoning_engine.analyze_with_reasoning(text, prediction, confidence)

        logger.info("Analysis completed in %.2fs", result.processing_time)
        return result

    def _fast_classification(self, text: str) -> Dict:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.embedding_model(**inputs)
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            embeddings = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
            logits, confidence = self.fast_classifier(embeddings)
            probs = F.softmax(logits, dim=-1)
            pred_idx = torch.argmax(probs, dim=-1).item()

        return {
            "prediction": self.category_map[pred_idx],
            "confidence": float(confidence.item()),
            "probabilities": probs.detach().cpu().numpy(),
            "embeddings": embeddings.detach().cpu().numpy(),
        }

    def _create_basic_result(self, text: str, prediction: str, confidence: float) -> AnalysisResult:
        start_time = time.time()
        basic_risks = {
            "regulatory_risk": 0.3,
            "reputational_risk": 0.2,
            "operational_risk": 0.25,
            "financial_risk": 0.2,
            "strategic_risk": 0.15,
        }

        esg_keywords = [
            "sustainability",
            "carbon",
            "emission",
            "energy",
            "diversity",
            "employee",
            "safety",
            "governance",
        ]
        key_evidence = [
            sentence.strip()
            for sentence in text.split(".")
            if any(keyword in sentence.lower() for keyword in esg_keywords) and len(sentence.strip()) > 20
        ][:3]

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(self.device)
        score_prediction = self.reasoning_engine._predict_score(inputs, prediction)

        reasoning_analysis = (
            f"Fast-path classification: {prediction}\n"
            f"Confidence: {confidence:.3f}\n"
            "The disclosure contains clear ESG cues, so the system returns the calibrated fast-path result "
            "without invoking the slower reasoning module."
        )

        return AnalysisResult(
            primary_classification=prediction,
            confidence_score=confidence,
            reasoning_analysis=reasoning_analysis,
            key_evidence=key_evidence,
            causal_chains=[],
            risk_assessment=basic_risks,
            score_prediction=score_prediction,
            processing_time=time.time() - start_time,
            verification_status="fast_mode",
        )

    def train_fast_classifier(self, train_dataloader, val_dataloader, epochs: int = 5):
        logger.info("Training fast classifier")
        optimizer = torch.optim.AdamW(self.fast_classifier.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()
        best_val_acc = 0.0

        for epoch in range(epochs):
            self.fast_classifier.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch in tqdm(train_dataloader, desc=f"Training Epoch {epoch + 1}"):
                inputs = self.tokenizer(
                    batch["text"],
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                    padding=True,
                ).to(self.device)

                with torch.no_grad():
                    outputs = self.embedding_model(**inputs)
                    mask = inputs["attention_mask"].unsqueeze(-1).float()
                    embeddings = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)

                labels = torch.tensor(
                    [self.reverse_category_map.get(cat, 0) for cat in batch["category"]],
                    dtype=torch.long,
                    device=self.device,
                )

                logits, _ = self.fast_classifier(embeddings)
                loss = criterion(logits, labels)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                train_total += labels.size(0)
                train_correct += (torch.argmax(logits, dim=1) == labels).sum().item()

            train_acc = train_correct / max(1, train_total)
            val_acc = self._validate_fast_classifier(val_dataloader)
            logger.info(
                "Fast classifier epoch %d - train loss %.4f, train acc %.4f, val acc %.4f",
                epoch + 1,
                train_loss / max(1, len(train_dataloader)),
                train_acc,
                val_acc,
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                Path(self.config.model_dir).mkdir(parents=True, exist_ok=True)
                torch.save(self.fast_classifier.state_dict(), f"{self.config.model_dir}/fast_classifier_best.pt")

    def _validate_fast_classifier(self, val_dataloader) -> float:
        self.fast_classifier.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in val_dataloader:
                inputs = self.tokenizer(
                    batch["text"],
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                    padding=True,
                ).to(self.device)
                outputs = self.embedding_model(**inputs)
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                embeddings = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
                labels = torch.tensor(
                    [self.reverse_category_map.get(cat, 0) for cat in batch["category"]],
                    dtype=torch.long,
                    device=self.device,
                )
                logits, _ = self.fast_classifier(embeddings)
                correct += (torch.argmax(logits, dim=1) == labels).sum().item()
                total += labels.size(0)

        return correct / max(1, total)

    def save_engine(self, save_dir: str):
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        torch.save(self.fast_classifier.state_dict(), save_path / "fast_classifier.pt")
        self.reasoning_model.save_pretrained(str(save_path / "reasoning_model"))
        self.knowledge_graph.save_graph(str(save_path / "knowledge_graph.json"))
        logger.info("Hybrid engine saved to %s", save_dir)

    def load_engine(self, load_dir: str):
        load_path = Path(load_dir)
        fast_classifier_path = load_path / "fast_classifier.pt"
        try:
            self.fast_classifier.load_state_dict(torch.load(fast_classifier_path, map_location=self.device))
            logger.info("Fast classifier loaded")
        except FileNotFoundError:
            logger.warning("Fast classifier not found, using randomly initialized weights")

        try:
            self.reasoning_model.load_pretrained(str(load_path / "reasoning_model"))
            logger.info("Reasoning model loaded")
        except Exception as exc:
            logger.warning("Failed to load reasoning model: %s", exc)

        try:
            self.knowledge_graph.load_graph(str(load_path / "knowledge_graph.json"))
            logger.info("Knowledge graph loaded")
        except FileNotFoundError:
            logger.warning("Knowledge graph not found")

    def get_analysis_statistics(self) -> Dict:
        return {
            "fast_classifications": 0,
            "deep_reasoning_analyses": 0,
            "average_processing_time": 0.0,
            "confidence_distribution": {},
            "verification_status_distribution": {},
        }
