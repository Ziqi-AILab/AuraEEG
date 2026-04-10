import json
import logging
import math
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from config import DoRAConfig, ModelConfig

logger = logging.getLogger(__name__)

class DoRALinear(nn.Module):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        bias: bool = True,
    ):
        super().__init__()
        self.r = max(r, 1)
        self.scaling = lora_alpha / self.r
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.lora_A = nn.Parameter(torch.randn(self.r, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, self.r))
        self.magnitude = nn.Parameter(torch.ones(out_features))
        self.dropout = nn.Dropout(lora_dropout)
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        with torch.no_grad():
            base_norm = torch.norm(self.linear.weight, dim=1, keepdim=True).clamp_min(1e-6)
            self.magnitude.copy_(base_norm.squeeze(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta_weight = (self.lora_B @ self.lora_A) * self.scaling
        combined_weight = self.linear.weight + delta_weight
        weight_norm = torch.norm(combined_weight, dim=1, keepdim=True).clamp_min(1e-6)
        normalized_weight = combined_weight / weight_norm
        final_weight = self.magnitude.unsqueeze(1) * normalized_weight
        return F.linear(self.dropout(x), final_weight, self.linear.bias)

class ESGAttentionHead(nn.Module):

    def __init__(self, hidden_size: int):
        super().__init__()
        self.cross_category_attention = nn.MultiheadAttention(
            hidden_size,
            num_heads=max(1, hidden_size // 64),
            batch_first=True,
        )
        self.causal_attention = nn.Linear(hidden_size, hidden_size)
        self.causal_gate = nn.Linear(hidden_size, 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0

        attended_output, _ = self.cross_category_attention(
            hidden_states,
            hidden_states,
            hidden_states,
            key_padding_mask=key_padding_mask,
        )
        causal_weights = torch.sigmoid(self.causal_gate(attended_output))
        causal_features = self.causal_attention(attended_output)
        return causal_weights * causal_features + (1 - causal_weights) * attended_output

class ESGKnowledgeEncoder(nn.Module):

    def __init__(self, hidden_size: int, knowledge_dim: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.knowledge_projection = nn.Linear(knowledge_dim, hidden_size)
        self.text_projection = nn.Linear(hidden_size, hidden_size)
        self.knowledge_attention = nn.MultiheadAttention(
            hidden_size,
            num_heads=max(1, hidden_size // 64),
            batch_first=True,
        )
        self.knowledge_gate = nn.Linear(hidden_size * 2, hidden_size)
        self.register_buffer("entity_embeddings", torch.empty(0, knowledge_dim), persistent=False)
        self.register_buffer("relation_embeddings", torch.empty(0, knowledge_dim), persistent=False)

    def set_knowledge_embeddings(
        self,
        entity_embeddings: torch.Tensor,
        relation_embeddings: torch.Tensor,
    ):
        self.entity_embeddings = entity_embeddings.detach()
        self.relation_embeddings = relation_embeddings.detach()

    def forward(
        self,
        hidden_states: torch.Tensor,
        entity_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        text_repr = self.text_projection(hidden_states)

        if entity_indices is None or self.entity_embeddings.numel() == 0:
            return text_repr

        entity_indices = entity_indices.clamp(min=0, max=self.entity_embeddings.size(0) - 1)
        relevant_entities = self.entity_embeddings[entity_indices]
        if relevant_entities.dim() == 2:
            relevant_entities = relevant_entities.unsqueeze(1).expand(-1, hidden_states.size(1), -1)

        knowledge_repr = self.knowledge_projection(relevant_entities)
        attended_knowledge, _ = self.knowledge_attention(text_repr, knowledge_repr, knowledge_repr)
        gate = torch.sigmoid(self.knowledge_gate(torch.cat([text_repr, attended_knowledge], dim=-1)))
        return gate * attended_knowledge + (1 - gate) * text_repr

class AuraESGBaseModel(nn.Module):

    def __init__(
        self,
        model_config: ModelConfig,
        dora_config: DoRAConfig,
        num_esg_classes: int = 3,
    ):
        super().__init__()
        self.model_config = model_config
        self.dora_config = dora_config
        self.num_esg_classes = num_esg_classes

        self.config = AutoConfig.from_pretrained(model_config.base_model_name)
        self.base_model = self._load_backbone(model_config.base_model_name, self.config)
        self.hidden_size = getattr(self.config, "hidden_size", model_config.hidden_size)
        self.knowledge_dim = min(self.hidden_size, 384)

        self.esg_attention = ESGAttentionHead(self.hidden_size)
        self.knowledge_encoder = ESGKnowledgeEncoder(self.hidden_size, knowledge_dim=self.knowledge_dim)

        self.classification_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.LayerNorm(self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(model_config.dropout),
            nn.Linear(self.hidden_size // 2, num_esg_classes),
        )
        self.regression_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.LayerNorm(self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(model_config.dropout),
            nn.Linear(self.hidden_size // 2, 1),
        )
        self.causal_reasoning_head = nn.Sequential(
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(),
            nn.Dropout(model_config.dropout),
            nn.Linear(self.hidden_size, 2),
        )
        self.explanation_head = nn.Linear(self.hidden_size, self.config.vocab_size)

        self._apply_dora()
        self._init_task_specific_weights()

    def _load_backbone(self, model_name: str, config: AutoConfig) -> nn.Module:
        load_kwargs = {"config": config}
        if torch.cuda.is_available():
            load_kwargs["torch_dtype"] = torch.float16
            load_kwargs["attn_implementation"] = "sdpa"
        try:
            model = AutoModel.from_pretrained(model_name, **load_kwargs)
        except TypeError:
            load_kwargs.pop("attn_implementation", None)
            model = AutoModel.from_pretrained(model_name, **load_kwargs)
        return model

    def _apply_dora(self):
        replaced = 0
        target_modules = tuple(self.dora_config.target_modules)

        def replace_with_dora(module: nn.Module, prefix: str = ""):
            nonlocal replaced
            for child_name, child_module in list(module.named_children()):
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                if isinstance(child_module, nn.Linear) and any(target in full_name for target in target_modules):
                    dora_layer = DoRALinear(
                        child_module.in_features,
                        child_module.out_features,
                        r=self.dora_config.r,
                        lora_alpha=self.dora_config.lora_alpha,
                        lora_dropout=self.dora_config.lora_dropout,
                        bias=child_module.bias is not None,
                    )
                    with torch.no_grad():
                        dora_layer.linear.weight.copy_(child_module.weight)
                        if child_module.bias is not None:
                            dora_layer.linear.bias.copy_(child_module.bias)
                    setattr(module, child_name, dora_layer)
                    replaced += 1
                else:
                    replace_with_dora(child_module, full_name)

        replace_with_dora(self.base_model)
        logger.info("Injected DoRA into %d linear layers", replaced)

    def _init_task_specific_weights(self):
        for module in [
            self.classification_head,
            self.regression_head,
            self.causal_reasoning_head,
            self.explanation_head,
            self.knowledge_encoder,
        ]:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        entity_indices: Optional[torch.Tensor] = None,
        counterfactual_input_ids: Optional[torch.Tensor] = None,
        counterfactual_attention_mask: Optional[torch.Tensor] = None,
        task: str = "classification",
    ) -> Dict[str, torch.Tensor]:
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden_states = outputs.last_hidden_state
        esg_hidden = self.esg_attention(hidden_states, attention_mask)
        knowledge_enhanced = self.knowledge_encoder(esg_hidden, entity_indices)
        pooled_output = self._pool_hidden_states(knowledge_enhanced, attention_mask)

        result: Dict[str, torch.Tensor] = {
            "sequence_hidden_states": knowledge_enhanced,
            "hidden_states": pooled_output,
        }

        if task == "classification":
            logits = self.classification_head(pooled_output)
            result["logits"] = logits
            if labels is not None:
                result["loss"] = nn.CrossEntropyLoss()(logits, labels.long())

        elif task == "regression":
            scores = self.regression_head(pooled_output).squeeze(-1)
            result["scores"] = scores
            if labels is not None:
                result["loss"] = nn.MSELoss()(scores, labels.float())

        elif task == "causal_reasoning":
            if counterfactual_input_ids is None or counterfactual_attention_mask is None:
                raise ValueError("Counterfactual inputs are required for causal reasoning.")

            cf_outputs = self.base_model(
                input_ids=counterfactual_input_ids,
                attention_mask=counterfactual_attention_mask,
                return_dict=True,
            )
            cf_hidden = self.esg_attention(cf_outputs.last_hidden_state, counterfactual_attention_mask)
            cf_knowledge = self.knowledge_encoder(cf_hidden, entity_indices)
            cf_pooled = self._pool_hidden_states(cf_knowledge, counterfactual_attention_mask)
            causal_logits = self.causal_reasoning_head(torch.cat([pooled_output, cf_pooled], dim=-1))
            result["causal_logits"] = causal_logits

        elif task == "explanation":
            explanation_logits = self.explanation_head(knowledge_enhanced)
            result["explanation_logits"] = explanation_logits
            if labels is not None:
                shift_logits = explanation_logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                result["loss"] = nn.CrossEntropyLoss(ignore_index=-100)(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )

        else:
            raise ValueError(f"Unsupported task: {task}")

        return result

    def _pool_hidden_states(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        weights = attention_mask.unsqueeze(-1).float()
        denom = weights.sum(dim=1).clamp_min(1e-6)
        return (hidden_states * weights).sum(dim=1) / denom

    def generate_explanation(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_length: int = 128,
        temperature: float = 0.7,
    ) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                task="explanation",
            )
            logits = outputs["explanation_logits"][:, :max_length, :]
            probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)
            return torch.argmax(probs, dim=-1)

    def get_attention_weights(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        self.eval()
        with torch.no_grad():
            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
                output_attentions=True,
            )
        return {
            "attentions": outputs.attentions,
            "hidden_states": outputs.last_hidden_state,
        }

    def save_pretrained(self, save_directory: str):
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        self.base_model.save_pretrained(str(save_path / "backbone"))
        torch.save(
            {
                "classification_head": self.classification_head.state_dict(),
                "regression_head": self.regression_head.state_dict(),
                "causal_reasoning_head": self.causal_reasoning_head.state_dict(),
                "explanation_head": self.explanation_head.state_dict(),
                "esg_attention": self.esg_attention.state_dict(),
                "knowledge_encoder": self.knowledge_encoder.state_dict(),
            },
            save_path / "task_specific_layers.pt",
        )
        with open(save_path / "aura_config.json", "w", encoding="utf-8") as handle:
            json.dump(self.model_config.__dict__, handle, indent=2)

    def load_pretrained(self, load_directory: str):
        load_path = Path(load_directory)
        self.base_model = AutoModel.from_pretrained(str(load_path / "backbone"))
        task_specific_state = torch.load(load_path / "task_specific_layers.pt", map_location="cpu")
        self.classification_head.load_state_dict(task_specific_state["classification_head"])
        self.regression_head.load_state_dict(task_specific_state["regression_head"])
        self.causal_reasoning_head.load_state_dict(task_specific_state["causal_reasoning_head"])
        self.explanation_head.load_state_dict(task_specific_state["explanation_head"])
        self.esg_attention.load_state_dict(task_specific_state["esg_attention"])
        self.knowledge_encoder.load_state_dict(task_specific_state["knowledge_encoder"])
