import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import psutil
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

try:
    import wandb
except ImportError:
    wandb = None

from base_model import AuraESGBaseModel
from causal_contrastive_trainer import CausalContrastiveTrainer
from config import DoRAConfig, ESGConfig, ModelConfig, SystemConfig, TrainingConfig
from data_processor import ESGDataManager, ESGDataProcessor
from dpo_trainer import DPOTrainer
from hybrid_engine import HybridDecisionEngine
from knowledge_graph import ESGKnowledgeGraph

logger = logging.getLogger(__name__)

def setup_logging(log_level: str = "INFO", output_dir: str = "outputs"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    root_logger.setLevel(getattr(logging, log_level))

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    file_handler = logging.FileHandler(Path(output_dir) / "aura_esg.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    return root_logger

class AuraESGPipeline:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_config = ModelConfig()
        self.dora_config = DoRAConfig()
        self.training_config = TrainingConfig()
        self.esg_config = ESGConfig()
        self.system_config = SystemConfig(output_dir=os.path.abspath(args.output_dir))

        self.tokenizer: Optional[AutoTokenizer] = None
        self.data_manager: Optional[ESGDataManager] = None
        self.knowledge_graph: Optional[ESGKnowledgeGraph] = None
        self.model: Optional[AuraESGBaseModel] = None
        self.hybrid_engine: Optional[HybridDecisionEngine] = None

        self.process = psutil.Process()
        self.start_time = time.time()

        self._create_directories()
        self._log_system_info()

    def _create_directories(self):
        directories = [
            self.system_config.model_dir,
            self.system_config.output_dir,
            self.system_config.cache_dir,
            Path(self.system_config.output_dir) / "results",
            Path(self.system_config.output_dir) / "checkpoints",
        ]
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)

    def _log_system_info(self):
        logger.info("AuraESG initialized on device: %s", self.device)
        logger.info("Base model: %s", self.model_config.base_model_name)
        logger.info("CPU cores: %s", psutil.cpu_count())
        memory = psutil.virtual_memory()
        logger.info("Available memory: %.1f GB", memory.available / (1024 ** 3))
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                logger.info("GPU %d: %s (%.1f GB)", index, props.name, props.total_memory / (1024 ** 3))

    def _log_memory_usage(self, stage: str):
        ram_mb = self.process.memory_info().rss / 1024 / 1024
        if torch.cuda.is_available():
            gpu_mb = torch.cuda.memory_allocated() / 1024 / 1024
            logger.info("%s memory - RAM %.1f MB, GPU %.1f MB", stage, ram_mb, gpu_mb)
        else:
            logger.info("%s memory - RAM %.1f MB", stage, ram_mb)

    def initialize_components(self):
        logger.info("Initializing tokenizer, data manager, knowledge graph, and model")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_config.base_model_name,
            cache_dir=self.system_config.cache_dir,
        )
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})

        self.data_manager = ESGDataManager(ESGDataProcessor(self.model_config.base_model_name))
        self.knowledge_graph = ESGKnowledgeGraph()
        self.model = AuraESGBaseModel(
            self.model_config,
            self.dora_config,
            num_esg_classes=len(self.esg_config.esg_categories),
        ).to(self.device)
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info("Model parameters - total: %s, trainable: %s", f"{total_params:,}", f"{trainable_params:,}")
        self._log_memory_usage("after initialization")

    def run_full_pipeline(self):
        logger.info("Starting AuraESG full pipeline")
        if self.system_config.use_wandb and wandb is not None:
            wandb.init(
                project=self.system_config.project_name,
                name=f"aura_esg_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                config={
                    "model_config": self.model_config.__dict__,
                    "training_config": self.training_config.__dict__,
                    "dora_config": self.dora_config.__dict__,
                },
            )

        try:
            self._stage0_data_preparation()
            self._stage1_knowledge_injection()
            self._stage2_causal_contrastive_learning()
            self._stage3_dpo_alignment()
            self._stage4_hybrid_engine_deployment()
        finally:
            if wandb is not None and wandb.run is not None:
                wandb.finish()

    def _stage0_data_preparation(self):
        logger.info("Stage 0: data preparation and knowledge graph construction")
        processed_data = self.data_manager.load_and_process(
            self.system_config.data_dir,
            quick_test=self.args.quick_test,
            sample_size=self.args.sample_size,
            random_seed=self.training_config.random_seed,
        )
        stats = self.data_manager.get_statistics()
        logger.info("Processed dataset stats: %s", json.dumps(stats, indent=2, default=str))

        self.knowledge_graph.build_graph_from_data(processed_data)
        graph_path = Path(self.system_config.output_dir) / "knowledge_graph_stage0.json"
        self.knowledge_graph.save_graph(str(graph_path))
        logger.info("Knowledge graph saved to %s", graph_path)
        self._log_memory_usage("stage 0")

    def _stage1_knowledge_injection(self):
        logger.info("Stage 1: supervised ESG dimension training")
        if self.knowledge_graph.entity_embeddings:
            entity_embeddings = torch.tensor(
                list(self.knowledge_graph.entity_embeddings.values()),
                dtype=torch.float32,
                device=self.device,
            )
            relation_embeddings = torch.tensor(
                list(self.knowledge_graph.relation_embeddings.values()),
                dtype=torch.float32,
                device=self.device,
            )
            self.model.knowledge_encoder.set_knowledge_embeddings(entity_embeddings, relation_embeddings)

        train_dataset, val_dataset = self.data_manager.create_datasets(
            self.tokenizer,
            stage="stage1",
            random_seed=self.training_config.random_seed,
        )

        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.training_config.stage1_batch_size,
            shuffle=True,
            num_workers=self.training_config.num_workers,
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=self.training_config.stage1_batch_size,
            shuffle=False,
            num_workers=self.training_config.num_workers,
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.training_config.stage1_learning_rate,
            weight_decay=self.training_config.weight_decay,
        )

        best_val_loss = float("inf")
        best_state = None
        for epoch in range(self.training_config.stage1_epochs):
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Stage1 Epoch {epoch + 1}")):
                batch = self._move_batch_to_device(batch)
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    task="classification",
                )
                loss = outputs["loss"]
                loss.backward()

                if (batch_idx + 1) % self.training_config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.training_config.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                total_loss += loss.item()

            if len(train_loader) > 0 and len(train_loader) % self.training_config.gradient_accumulation_steps != 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.training_config.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            train_loss = total_loss / max(1, len(train_loader))
            val_loss = self._validate_stage1(val_loader)
            logger.info("Stage 1 epoch %d - train loss %.4f, val loss %.4f", epoch + 1, train_loss, val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {key: value.cpu() for key, value in self.model.state_dict().items()}

        if best_state is not None:
            self.model.load_state_dict(best_state)

        save_dir = Path(self.system_config.model_dir) / "stage1_model"
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), save_dir / "model_state.pt")
        logger.info("Stage 1 model saved to %s", save_dir)

    def _validate_stage1(self, dataloader) -> float:
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch in dataloader:
                batch = self._move_batch_to_device(batch)
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    task="classification",
                )
                total_loss += outputs["loss"].item()
        return total_loss / max(1, len(dataloader))

    def _stage2_causal_contrastive_learning(self):
        logger.info("Stage 2: causal contrastive learning")
        train_dataset, val_dataset = self.data_manager.create_datasets(
            self.tokenizer,
            stage="stage2",
            random_seed=self.training_config.random_seed,
        )

        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.training_config.stage2_batch_size,
            shuffle=True,
            num_workers=self.training_config.num_workers,
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=self.training_config.stage2_batch_size,
            shuffle=False,
            num_workers=self.training_config.num_workers,
        )

        trainer = CausalContrastiveTrainer(self.model, self.training_config, self.device)
        checkpoint_dir = Path(self.system_config.model_dir) / "stage2_checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        train_losses, val_losses = trainer.train(train_loader, val_loader, str(checkpoint_dir))

        with open(Path(self.system_config.output_dir) / "results" / "stage2_stats.json", "w", encoding="utf-8") as handle:
            json.dump({
                "train_losses": train_losses,
                "val_losses": val_losses,
                "final_train_loss": train_losses[-1] if train_losses else None,
                "final_val_loss": val_losses[-1] if val_losses else None,
            }, handle, indent=2)

        best_path = checkpoint_dir / "stage2_best_model.pt"
        if best_path.exists():
            trainer.load_checkpoint(str(best_path))

    def _stage3_dpo_alignment(self):
        logger.info("Stage 3: DPO preference alignment")
        reference_model = AuraESGBaseModel(
            self.model_config,
            self.dora_config,
            num_esg_classes=len(self.esg_config.esg_categories),
        ).to(self.device)
        reference_model.load_state_dict(self.model.state_dict())

        processed_data = self.data_manager.processed_data.sample(
            frac=1.0,
            random_state=self.training_config.random_seed,
        ).reset_index(drop=True)
        train_size = int(0.8 * len(processed_data))
        train_data = processed_data.iloc[:train_size].to_dict("records")
        val_data = processed_data.iloc[train_size:].to_dict("records")

        trainer = DPOTrainer(
            model=self.model,
            reference_model=reference_model,
            tokenizer=self.tokenizer,
            training_config=self.training_config,
            device=self.device,
        )
        checkpoint_dir = Path(self.system_config.model_dir) / "stage3_checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        train_losses, val_losses, preference_accuracies = trainer.train(train_data, val_data, str(checkpoint_dir))

        with open(Path(self.system_config.output_dir) / "results" / "stage3_stats.json", "w", encoding="utf-8") as handle:
            json.dump({
                "train_losses": train_losses,
                "val_losses": val_losses,
                "preference_accuracies": preference_accuracies,
                "final_preference_accuracy": preference_accuracies[-1] if preference_accuracies else None,
            }, handle, indent=2)

        best_path = checkpoint_dir / "stage3_dpo_best_model.pt"
        if best_path.exists():
            trainer.load_checkpoint(str(best_path))

    def _stage4_hybrid_engine_deployment(self):
        logger.info("Stage 4: hybrid engine deployment")
        self.hybrid_engine = HybridDecisionEngine(
            reasoning_model=self.model,
            tokenizer=self.tokenizer,
            knowledge_graph=self.knowledge_graph,
            system_config=self.system_config,
            device=self.device,
        )

        if not self.args.skip_fast_classifier_training:
            data = self.data_manager.processed_data.sample(
                frac=1.0,
                random_state=self.training_config.random_seed,
            ).reset_index(drop=True)
            train_size = int(0.8 * len(data))
            train_data = data.iloc[:train_size]
            val_data = data.iloc[train_size:]

            class SimpleDataset(torch.utils.data.Dataset):
                def __init__(self, frame: pd.DataFrame):
                    self.frame = frame.reset_index(drop=True)

                def __len__(self):
                    return len(self.frame)

                def __getitem__(self, idx):
                    row = self.frame.iloc[idx]
                    return {"text": row["text"], "category": row["category"]}

            train_loader = torch.utils.data.DataLoader(
                SimpleDataset(train_data),
                batch_size=16,
                shuffle=True,
                num_workers=self.training_config.num_workers,
            )
            val_loader = torch.utils.data.DataLoader(
                SimpleDataset(val_data),
                batch_size=16,
                shuffle=False,
                num_workers=self.training_config.num_workers,
            )
            self.hybrid_engine.train_fast_classifier(train_loader, val_loader, epochs=3)

        save_dir = Path(self.system_config.model_dir) / "hybrid_engine"
        save_dir.mkdir(parents=True, exist_ok=True)
        self.hybrid_engine.save_engine(str(save_dir))
        self._run_evaluation_tests()

    def _run_evaluation_tests(self):
        logger.info("Running evaluation samples")
        samples = [
            "The company reduced greenhouse gas emissions by 25% through renewable energy procurement and process upgrades.",
            "The firm expanded employee safety training and improved representation in leadership roles.",
            "The board increased independent oversight and strengthened compliance reporting.",
        ]

        results = []
        for sample_id, text in enumerate(samples, start=1):
            try:
                start = time.time()
                result = self.hybrid_engine.analyze(text)
                results.append({
                    "sample_id": sample_id,
                    "classification": result.primary_classification,
                    "confidence": result.confidence_score,
                    "processing_time": time.time() - start,
                    "verification_status": result.verification_status,
                })
            except Exception as exc:
                logger.error("Evaluation sample %d failed: %s", sample_id, exc)
                results.append({
                    "sample_id": sample_id,
                    "classification": "Error",
                    "confidence": 0.0,
                    "processing_time": 0.0,
                    "verification_status": "failed",
                })

        pd.DataFrame(results).to_csv(Path(self.system_config.output_dir) / "evaluation_results.csv", index=False)

    def run_inference_only(self, text: str) -> Dict:
        if self.hybrid_engine is None:
            if self.model is None:
                self.initialize_components()
            self.hybrid_engine = HybridDecisionEngine(
                reasoning_model=self.model,
                tokenizer=self.tokenizer,
                knowledge_graph=self.knowledge_graph or ESGKnowledgeGraph(),
                system_config=self.system_config,
                device=self.device,
            )
            load_dir = Path(self.system_config.model_dir) / "hybrid_engine"
            if load_dir.exists():
                self.hybrid_engine.load_engine(str(load_dir))

        result = self.hybrid_engine.analyze(text)
        return {
            "classification": result.primary_classification,
            "confidence": result.confidence_score,
            "reasoning": result.reasoning_analysis,
            "key_evidence": result.key_evidence,
            "risk_assessment": result.risk_assessment,
            "score_prediction": result.score_prediction,
            "processing_time": result.processing_time,
            "verification_status": result.verification_status,
        }

    def _move_batch_to_device(self, batch: Dict) -> Dict:
        output = {}
        for key, value in batch.items():
            output[key] = value.to(self.device) if isinstance(value, torch.Tensor) else value
        return output

def main():
    parser = argparse.ArgumentParser(description="AuraESG - Cognitive ESG Analysis System")
    parser.add_argument("--mode", choices=["train", "inference"], default="train")
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--skip-fast-classifier-training", action="store_true")
    parser.add_argument("--output-file", type=str, default=None)
    parser.add_argument("--quick-test", action="store_true")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    parser.add_argument("--output-dir", type=str, default=str(Path(__file__).resolve().parent / "outputs"))
    args = parser.parse_args()

    setup_logging(args.log_level, args.output_dir)
    logger.info("AuraESG start - mode: %s", args.mode)

    try:
        pipeline = AuraESGPipeline(args)
        pipeline.initialize_components()

        if args.mode == "train":
            pipeline.run_full_pipeline()
        else:
            text = args.text or (
                "The company committed $2 billion to renewable energy, adopted science-based emissions targets, "
                "and expanded sustainable supply-chain controls."
            )
            result = pipeline.run_inference_only(text)
            if args.output_file:
                with open(args.output_file, "w", encoding="utf-8") as handle:
                    json.dump(result, handle, indent=2, ensure_ascii=False)
            else:
                print(json.dumps(result, indent=2, ensure_ascii=False))

    except KeyboardInterrupt:
        logger.warning("Interrupted by user")
        sys.exit(1)
    except Exception as exc:
        logger.error("Program failed: %s", exc, exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
