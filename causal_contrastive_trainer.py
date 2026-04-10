import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from typing import Dict, List, Optional, Tuple
import numpy as np
from tqdm import tqdm
import logging
try:
    import wandb
except ImportError:
    wandb = None
from base_model import AuraESGBaseModel
from config import TrainingConfig
import math

logger = logging.getLogger(__name__)

class ContrastiveLoss(nn.Module):

    def __init__(self, temperature: float = 0.07, margin: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.margin = margin

    def forward(self,
                embeddings: torch.Tensor,
                labels: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size = embeddings.size(0)

        embeddings = F.normalize(embeddings, p=2, dim=1)

        similarity_matrix = torch.matmul(embeddings, embeddings.T) / self.temperature

        labels = labels.unsqueeze(0)
        pos_mask = torch.eq(labels, labels.T).float()
        neg_mask = 1 - pos_mask

        eye_mask = torch.eye(batch_size, device=embeddings.device)
        pos_mask = pos_mask * (1 - eye_mask)

        if mask is not None:
            pos_mask = pos_mask * mask
            neg_mask = neg_mask * mask

        pos_similarity = similarity_matrix * pos_mask
        neg_similarity = similarity_matrix * neg_mask

        pos_loss = -torch.log(torch.exp(pos_similarity).sum(dim=1) + 1e-8)

        neg_exp = torch.exp(neg_similarity) * neg_mask
        neg_loss = torch.log(neg_exp.sum(dim=1) + 1e-8)

        loss = (pos_loss + neg_loss).mean()

        return loss

class CausalReasoningLoss(nn.Module):

    def __init__(self, alpha: float = 0.5, beta: float = 0.3):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.mse_loss = nn.MSELoss()

    def forward(self,
                original_logits: torch.Tensor,
                counterfactual_logits: torch.Tensor,
                causal_logits: torch.Tensor,
                original_labels: torch.Tensor,
                counterfactual_labels: torch.Tensor) -> Dict[str, torch.Tensor]:

        original_loss = self.bce_loss(original_logits, original_labels.float())

        cf_loss = self.bce_loss(counterfactual_logits, counterfactual_labels.float())

        causal_labels = torch.stack([
            torch.ones_like(original_labels),
            torch.zeros_like(original_labels)
        ], dim=-1).float()

        causal_discrimination_loss = self.bce_loss(causal_logits, causal_labels)

        consistency_loss = torch.max(
            torch.zeros_like(original_loss),
            0.5 - torch.abs(original_logits - counterfactual_logits).mean()
        )

        total_loss = (original_loss + cf_loss +
                      self.alpha * consistency_loss +
                      self.beta * causal_discrimination_loss)

        return {
            'total_loss': total_loss,
            'original_loss': original_loss,
            'counterfactual_loss': cf_loss,
            'consistency_loss': consistency_loss,
            'causal_discrimination_loss': causal_discrimination_loss
        }

class CausalContrastiveTrainer:

    def __init__(self,
                 model: AuraESGBaseModel,
                 training_config: TrainingConfig,
                 device: torch.device):

        self.model = model
        self.config = training_config
        self.device = device

        self.contrastive_loss = ContrastiveLoss(
            temperature=training_config.contrastive_temperature
        )
        self.causal_loss = CausalReasoningLoss()

        self.optimizer = self._setup_optimizer()
        self.scheduler = None

        self.global_step = 0
        self.epoch = 0

        self.train_losses = []
        self.val_losses = []
        self.causal_accuracy = []

    def _setup_optimizer(self):

        dora_params = []
        other_params = []

        for name, param in self.model.named_parameters():
            if 'lora_' in name or 'magnitude' in name:
                dora_params.append(param)
            else:
                other_params.append(param)

        param_groups = []
        if dora_params:
            param_groups.append({'params': dora_params, 'lr': self.config.stage2_learning_rate})
        if other_params:
            param_groups.append({'params': other_params, 'lr': self.config.stage2_learning_rate * 0.1})

        optimizer = torch.optim.AdamW(param_groups, weight_decay=self.config.weight_decay)

        return optimizer

    def train(self,
              train_dataloader: DataLoader,
              val_dataloader: DataLoader,
              save_dir: str):

        logger.info("Starting Stage 2: Causal Contrastive Learning Training")

        total_steps = len(train_dataloader) * self.config.stage2_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config.stage2_warmup_steps,
            num_training_steps=total_steps
        )

        best_val_loss = float('inf')

        for epoch in range(self.config.stage2_epochs):
            self.epoch = epoch

            train_loss = self._train_epoch(train_dataloader)

            val_loss, val_metrics = self._validate_epoch(val_dataloader)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            logger.info(f"Epoch {epoch + 1}/{self.config.stage2_epochs}")
            logger.info(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            logger.info(f"Causal Accuracy: {val_metrics['causal_accuracy']:.4f}")

            if wandb is not None and wandb.run is not None:
                wandb.log({
                    'stage2/epoch': epoch,
                    'stage2/train_loss': train_loss,
                    'stage2/val_loss': val_loss,
                    'stage2/causal_accuracy': val_metrics['causal_accuracy'],
                    'stage2/learning_rate': self.scheduler.get_last_lr()[0]
                })

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self._save_checkpoint(save_dir, epoch, is_best=True)

            if (epoch + 1) % 2 == 0:
                self._save_checkpoint(save_dir, epoch)

        logger.info("Stage 2 training completed")
        return self.train_losses, self.val_losses

    def _train_epoch(self, dataloader: DataLoader) -> float:
        self.model.train()
        total_loss = 0
        num_batches = 0

        self.optimizer.zero_grad(set_to_none=True)
        progress_bar = tqdm(dataloader, desc=f"Training Epoch {self.epoch + 1}")

        for batch_idx, batch in enumerate(progress_bar):

            batch = self._move_to_device(batch)

            loss_dict = self._forward_pass(batch)
            loss = loss_dict['total_loss']

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.max_grad_norm
            )

            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

            total_loss += loss.item()
            num_batches += 1

            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'avg_loss': f"{total_loss / num_batches:.4f}"
            })

            if self.global_step % self.config.logging_steps == 0:
                self._log_detailed_losses(loss_dict)

        if num_batches > 0 and num_batches % self.config.gradient_accumulation_steps != 0:
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.global_step += 1

        return total_loss / num_batches

    def _validate_epoch(self, dataloader: DataLoader) -> Tuple[float, Dict]:
        self.model.eval()
        total_loss = 0
        causal_correct = 0
        total_samples = 0

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation"):
                batch = self._move_to_device(batch)

                loss_dict = self._forward_pass(batch)
                total_loss += loss_dict['total_loss'].item()

                if 'causal_logits' in loss_dict:
                    causal_preds = torch.sigmoid(loss_dict['causal_logits']) > 0.5
                    causal_targets = torch.stack([
                        torch.ones_like(batch['score']),
                        torch.zeros_like(batch['score'])
                    ], dim=-1).bool()

                    causal_correct += (causal_preds == causal_targets).all(dim=-1).sum().item()

                total_samples += batch['original_input_ids'].size(0)

        avg_loss = total_loss / len(dataloader)
        causal_accuracy = causal_correct / total_samples if total_samples > 0 else 0

        metrics = {
            'causal_accuracy': causal_accuracy
        }

        return avg_loss, metrics

    def _forward_pass(self, batch: Dict) -> Dict[str, torch.Tensor]:

        original_outputs = self.model(
            input_ids=batch['original_input_ids'],
            attention_mask=batch['original_attention_mask'],
            task='causal_reasoning',
            counterfactual_input_ids=batch['counterfactual_input_ids'],
            counterfactual_attention_mask=batch['counterfactual_attention_mask']
        )

        original_embeddings = original_outputs['hidden_states']

        categories = self._encode_categories(batch['category'])
        contrastive_loss = self.contrastive_loss(original_embeddings, categories)

        causal_logits = original_outputs.get('causal_logits')
        if causal_logits is not None:

            original_labels = torch.ones_like(batch['score']).float().unsqueeze(-1)
            counterfactual_labels = torch.zeros_like(batch['score']).float().unsqueeze(-1)

            original_logits = causal_logits[:, 0:1]
            counterfactual_logits = causal_logits[:, 1:2]

            causal_loss_dict = self.causal_loss(
                original_logits,
                counterfactual_logits,
                causal_logits,
                original_labels,
                counterfactual_labels
            )
        else:
            causal_loss_dict = {'total_loss': torch.tensor(0.0, device=self.device)}

        total_loss = contrastive_loss + causal_loss_dict['total_loss']

        result = {
            'total_loss': total_loss,
            'contrastive_loss': contrastive_loss,
            'causal_logits': causal_logits
        }
        for key, value in causal_loss_dict.items():
            if key == 'total_loss':
                result['causal_total_loss'] = value
            else:
                result[key] = value

        return result

    def _encode_categories(self, categories: List[str]) -> torch.Tensor:
        category_map = {'Environmental': 0, 'Social': 1, 'Governance': 2}
        encoded = torch.tensor([category_map.get(cat, 0) for cat in categories],
                               device=self.device)
        return encoded

    def _move_to_device(self, batch: Dict) -> Dict:
        device_batch = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                device_batch[key] = value.to(self.device)
            else:
                device_batch[key] = value
        return device_batch

    def _log_detailed_losses(self, loss_dict: Dict[str, torch.Tensor]):
        if wandb is not None and wandb.run is not None:
            log_dict = {}
            for key, value in loss_dict.items():
                if isinstance(value, torch.Tensor):
                    log_dict[f'stage2/{key}'] = value.item()

            log_dict['stage2/global_step'] = self.global_step
            wandb.log(log_dict)

    def _save_checkpoint(self, save_dir: str, epoch: int, is_best: bool = False):
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'config': self.config
        }

        checkpoint_path = f"{save_dir}/stage2_checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)

        if is_best:
            best_path = f"{save_dir}/stage2_best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Best model saved at epoch {epoch}")

    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if checkpoint['scheduler_state_dict'] and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])

        logger.info(f"Checkpoint loaded from {checkpoint_path}")

class MetricCalculator:

    @staticmethod
    def calculate_causal_metrics(predictions: torch.Tensor,
                                 targets: torch.Tensor) -> Dict[str, float]:

        pred_binary = (torch.sigmoid(predictions) > 0.5).float()

        accuracy = (pred_binary == targets).float().mean().item()

        tp = (pred_binary * targets).sum().item()
        fp = (pred_binary * (1 - targets)).sum().item()
        fn = ((1 - pred_binary) * targets).sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    @staticmethod
    def calculate_contrastive_metrics(embeddings: torch.Tensor,
                                      labels: torch.Tensor) -> Dict[str, float]:

        embeddings = F.normalize(embeddings, p=2, dim=1)

        unique_labels = labels.unique()
        intra_class_distances = []
        inter_class_distances = []

        for label in unique_labels:
            mask = labels == label
            class_embeddings = embeddings[mask]

            if class_embeddings.size(0) > 1:

                distances = torch.pdist(class_embeddings)
                intra_class_distances.extend(distances.tolist())

            other_mask = labels != label
            if other_mask.any():
                other_embeddings = embeddings[other_mask]
                inter_distances = torch.cdist(class_embeddings, other_embeddings)
                inter_class_distances.extend(inter_distances.flatten().tolist())

        avg_intra_distance = np.mean(intra_class_distances) if intra_class_distances else 0
        avg_inter_distance = np.mean(inter_class_distances) if inter_class_distances else 0

        separation = avg_inter_distance - avg_intra_distance

        return {
            'avg_intra_class_distance': avg_intra_distance,
            'avg_inter_class_distance': avg_inter_distance,
            'separation': separation
        }
