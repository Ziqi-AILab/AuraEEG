import logging
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

from base_model import AuraESGBaseModel
from config import TrainingConfig

logger = logging.getLogger(__name__)

class DPOLoss(nn.Module):

    def __init__(self, beta: float = 0.1, label_smoothing: float = 0.0):
        super().__init__()
        self.beta = beta
        self.label_smoothing = label_smoothing

    def forward(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        reference_chosen_logps: torch.Tensor,
        reference_rejected_logps: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        policy_logratios = policy_chosen_logps - policy_rejected_logps
        reference_logratios = reference_chosen_logps - reference_rejected_logps
        logits = self.beta * (policy_logratios - reference_logratios)

        if self.label_smoothing > 0:
            loss = (
                -F.logsigmoid(logits) * (1 - self.label_smoothing)
                - F.logsigmoid(-logits) * self.label_smoothing
            )
        else:
            loss = -F.logsigmoid(logits)

        return {
            "loss": loss.mean(),
            "accuracy": (logits > 0).float().mean(),
            "margins": policy_logratios.detach().mean(),
            "logits": logits.mean(),
            "policy_chosen_logps": policy_chosen_logps.mean(),
            "policy_rejected_logps": policy_rejected_logps.mean(),
        }

class ESGPreferenceDataProcessor:

    def __init__(self, tokenizer, max_length: int = 256):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def process_preference_data(self, data_samples: List[Dict]) -> List[Dict]:
        processed = []
        for sample in data_samples:
            prompt = self._create_analysis_prompt(sample)
            processed.append({
                "prompt": prompt,
                "chosen": self._create_chosen_response(sample),
                "rejected": self._create_rejected_response(sample),
                "metadata": {
                    "category": sample["category"],
                    "score": sample["score"],
                    "company": sample.get("company", ""),
                    "year": sample.get("year", ""),
                },
            })
        return processed

    def _create_analysis_prompt(self, sample: Dict) -> str:
        return (
            f"Please analyze the following ESG disclosure.\n"
            f"Category: {sample['category']}\n"
            f"Text: {sample['original_text']}\n"
            f"Provide key factors, risks, and score justification."
        )

    def _create_chosen_response(self, sample: Dict) -> str:
        score = float(sample["score"])
        category = sample["category"]
        disposition = "positive" if score > 0.1 else "negative" if score < -0.1 else "mixed"
        return (
            f"The disclosure shows {disposition} {category.lower()} evidence. "
            f"A score of {score:.3f} is justified by the specificity of the claims, "
            f"the operational actions described, and the risk implications visible in the text."
        )

    def _create_rejected_response(self, sample: Dict) -> str:
        return f"This is {sample['category']} and the score is {float(sample['score']):.3f}."

class _PreferenceDataset(Dataset):
    def __init__(self, preferences: List[Dict]):
        self.preferences = preferences

    def __len__(self) -> int:
        return len(self.preferences)

    def __getitem__(self, idx: int) -> Dict:
        return self.preferences[idx]

class DPOTrainer:

    def __init__(
        self,
        model: AuraESGBaseModel,
        reference_model: AuraESGBaseModel,
        tokenizer,
        training_config: TrainingConfig,
        device: torch.device,
    ):
        self.model = model
        self.reference_model = reference_model
        self.tokenizer = tokenizer
        self.config = training_config
        self.device = device

        for param in self.reference_model.parameters():
            param.requires_grad = False
        self.reference_model.eval()

        self.dpo_loss = DPOLoss(beta=training_config.dpo_beta)
        self.preference_processor = ESGPreferenceDataProcessor(
            tokenizer,
            max_length=training_config.max_generation_length,
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.stage3_learning_rate,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.95),
        )
        self.scheduler = None
        self.global_step = 0
        self.epoch = 0
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.preference_accuracies: List[float] = []

    def train(
        self,
        train_data: List[Dict],
        val_data: List[Dict],
        save_dir: str,
    ):
        logger.info("Starting Stage 3: DPO training")
        train_preferences = self.preference_processor.process_preference_data(train_data)
        val_preferences = self.preference_processor.process_preference_data(val_data)

        train_dataloader = self._create_preference_dataloader(train_preferences, shuffle=True)
        val_dataloader = self._create_preference_dataloader(val_preferences, shuffle=False)

        total_steps = len(train_dataloader) * self.config.stage3_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=min(100, max(1, total_steps // 10)),
            num_training_steps=max(1, total_steps),
        )

        best_val_accuracy = 0.0
        for epoch in range(self.config.stage3_epochs):
            self.epoch = epoch
            train_loss, train_accuracy = self._train_epoch(train_dataloader)
            val_loss, val_accuracy = self._validate_epoch(val_dataloader)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.preference_accuracies.append(val_accuracy)

            logger.info(
                "Epoch %d/%d - train loss %.4f, train acc %.4f, val loss %.4f, val acc %.4f",
                epoch + 1,
                self.config.stage3_epochs,
                train_loss,
                train_accuracy,
                val_loss,
                val_accuracy,
            )

            if wandb is not None and wandb.run is not None:
                wandb.log({
                    "stage3/epoch": epoch,
                    "stage3/train_loss": train_loss,
                    "stage3/train_accuracy": train_accuracy,
                    "stage3/val_loss": val_loss,
                    "stage3/val_accuracy": val_accuracy,
                    "stage3/learning_rate": self.scheduler.get_last_lr()[0],
                })

            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                self._save_checkpoint(save_dir, epoch, is_best=True)

            self._save_checkpoint(save_dir, epoch, is_best=False)

        return self.train_losses, self.val_losses, self.preference_accuracies

    def _create_preference_dataloader(self, preferences: List[Dict], shuffle: bool) -> DataLoader:
        dataset = _PreferenceDataset(preferences)

        def collate_fn(batch: List[Dict]) -> Dict:
            max_length = self.config.max_generation_length
            prompts = [item["prompt"] for item in batch]
            chosen = [item["chosen"] for item in batch]
            rejected = [item["rejected"] for item in batch]

            prompt_encodings = self.tokenizer(
                prompts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            chosen_encodings = self.tokenizer(
                chosen,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            rejected_encodings = self.tokenizer(
                rejected,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )

            return {
                "prompt_input_ids": prompt_encodings["input_ids"],
                "prompt_attention_mask": prompt_encodings["attention_mask"],
                "chosen_input_ids": chosen_encodings["input_ids"],
                "chosen_attention_mask": chosen_encodings["attention_mask"],
                "rejected_input_ids": rejected_encodings["input_ids"],
                "rejected_attention_mask": rejected_encodings["attention_mask"],
                "metadata": [item["metadata"] for item in batch],
            }

        return DataLoader(
            dataset,
            batch_size=self.config.stage3_batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn,
            num_workers=self.config.num_workers,
        )

    def _train_epoch(self, dataloader: DataLoader) -> Tuple[float, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        total_accuracy = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"DPO Training Epoch {self.epoch + 1}")):
            batch = self._move_to_device(batch)
            loss_dict = self._compute_dpo_loss(batch)
            loss = loss_dict["loss"]
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

            total_loss += loss.item()
            total_accuracy += loss_dict["accuracy"].item()
            num_batches += 1

            if wandb is not None and wandb.run is not None and self.global_step % self.config.logging_steps == 0:
                self._log_detailed_metrics(loss_dict)

        if num_batches > 0 and num_batches % self.config.gradient_accumulation_steps != 0:
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.global_step += 1

        return total_loss / max(1, num_batches), total_accuracy / max(1, num_batches)

    def _validate_epoch(self, dataloader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        total_accuracy = 0.0

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="DPO Validation"):
                batch = self._move_to_device(batch)
                loss_dict = self._compute_dpo_loss(batch)
                total_loss += loss_dict["loss"].item()
                total_accuracy += loss_dict["accuracy"].item()

        return total_loss / max(1, len(dataloader)), total_accuracy / max(1, len(dataloader))

    def _compute_dpo_loss(self, batch: Dict) -> Dict[str, torch.Tensor]:
        policy_chosen = self._get_sequence_logprobs(batch["chosen_input_ids"], batch["chosen_attention_mask"], self.model)
        policy_rejected = self._get_sequence_logprobs(batch["rejected_input_ids"], batch["rejected_attention_mask"], self.model)
        reference_chosen = self._get_sequence_logprobs(batch["chosen_input_ids"], batch["chosen_attention_mask"], self.reference_model)
        reference_rejected = self._get_sequence_logprobs(batch["rejected_input_ids"], batch["rejected_attention_mask"], self.reference_model)
        return self.dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected)

    def _get_sequence_logprobs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        model: nn.Module,
    ) -> torch.Tensor:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            task="explanation",
        )
        logits = outputs["explanation_logits"]
        log_probs = F.log_softmax(logits, dim=-1)
        gathered = torch.gather(log_probs[:, :-1], dim=-1, index=input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        mask = attention_mask[:, 1:].float()
        return (gathered * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)

    def _move_to_device(self, batch: Dict) -> Dict:
        device_batch = {}
        for key, value in batch.items():
            device_batch[key] = value.to(self.device) if isinstance(value, torch.Tensor) else value
        return device_batch

    def _log_detailed_metrics(self, loss_dict: Dict[str, torch.Tensor]):
        if wandb is not None and wandb.run is not None:
            wandb.log({
                f"stage3/detailed_{key}": value.item()
                for key, value in loss_dict.items()
                if isinstance(value, torch.Tensor)
            } | {"stage3/global_step": self.global_step})

    def _save_checkpoint(self, save_dir: str, epoch: int, is_best: bool = False):
        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "preference_accuracies": self.preference_accuracies,
            "config": self.config,
        }
        checkpoint_path = f"{save_dir}/stage3_dpo_checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        if is_best:
            torch.save(checkpoint, f"{save_dir}/stage3_dpo_best_model.pt")

    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint["scheduler_state_dict"] and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.train_losses = checkpoint.get("train_losses", [])
        self.val_losses = checkpoint.get("val_losses", [])
        self.preference_accuracies = checkpoint.get("preference_accuracies", [])
