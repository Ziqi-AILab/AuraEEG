import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

PROJECT_ROOT = Path(__file__).resolve().parent

@dataclass
class ModelConfig:

    base_model_name: str = "microsoft/DialoGPT-small"
    max_length: int = 1024
    hidden_size: int = 768
    num_attention_heads: int = 12
    num_hidden_layers: int = 12
    vocab_size: int = 50257
    dropout: float = 0.1

@dataclass
class DoRAConfig:

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "c_attn", "c_proj", "c_fc",
    ])

@dataclass
class TrainingConfig:

    stage1_epochs: int = 3
    stage1_batch_size: int = 8
    stage1_learning_rate: float = 5e-5
    stage1_warmup_steps: int = 100

    stage2_epochs: int = 5
    stage2_batch_size: int = 4
    stage2_learning_rate: float = 3e-5
    stage2_warmup_steps: int = 100
    contrastive_temperature: float = 0.07

    stage3_epochs: int = 3
    stage3_batch_size: int = 2
    stage3_learning_rate: float = 1e-5
    dpo_beta: float = 0.1

    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    save_steps: int = 500
    eval_steps: int = 100
    logging_steps: int = 10
    max_generation_length: int = 256
    num_workers: int = 0
    random_seed: int = 42

@dataclass
class ESGConfig:

    esg_categories: List[str] = field(default_factory=lambda: [
        "Environmental",
        "Social",
        "Governance",
    ])
    knowledge_entities: List[str] = field(default_factory=lambda: [
        "company", "regulation", "policy", "technology", "emission",
        "energy", "water", "waste", "employee", "community",
        "shareholder", "board", "executive", "audit", "compliance",
    ])
    causal_relations: List[str] = field(default_factory=lambda: [
        "CAUSES", "LEADS_TO", "RESULTS_IN", "IMPROVES", "REDUCES",
        "INCREASES", "AFFECTS", "INFLUENCES", "CORRELATES_WITH",
        "IMPLEMENTS", "MANAGES", "REPORTS", "MEASURES", "TARGETS",
        "MITIGATES", "ADDRESSES", "COMPLIES_WITH", "VIOLATES",
        "RELATES_TO",
    ])

@dataclass
class SystemConfig:

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    mixed_precision: bool = False
    compile_model: bool = False
    use_gradient_checkpointing: bool = False

    data_dir: str = str(PROJECT_ROOT / "data")
    model_dir: str = str(PROJECT_ROOT / "models")
    output_dir: str = str(PROJECT_ROOT / "outputs")
    cache_dir: str = str(PROJECT_ROOT / "cache")

    use_wandb: bool = False
    project_name: str = "AuraESG"

    fast_classifier_threshold: float = 0.9
    reasoning_engine_temperature: float = 0.3
    max_generation_length: int = 256

model_config = ModelConfig()
dora_config = DoRAConfig()
training_config = TrainingConfig()
esg_config = ESGConfig()
system_config = SystemConfig()
