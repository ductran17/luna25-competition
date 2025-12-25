"""
Training script for ensemble model combining 2D and 3D CNNs for pulmonary nodule classification.
"""
import logging
import numpy as np
import torch
import torch.nn as nn
import sklearn.metrics as metrics
from tqdm import tqdm
import warnings
import random
import pandas as pd
from datetime import datetime
import argparse
import os
from pathlib import Path

# Import ensemble components
from models.model_ensemble import EnsembleModel, MultiSliceEnsemble, create_ensemble_model
from dataloader_ensemble import get_ensemble_data_loader
from experiment_config import config

torch.backends.cudnn.benchmark = True

logging.basicConfig(
    level=logging.DEBUG,
    format="[%(levelname)s][%(asctime)s] %(message)s",
    datefmt="%I:%M:%S",
)

warnings.filterwarnings("ignore")


def make_weights_for_balanced_classes(labels):
    """
    Making sampling weights for the data samples.

    Args:
        labels (np.array): Array of class labels

    Returns:
        list: Sampling weights for dealing with class imbalance problem
    """
    n_samples = len(labels)
    unique, cnts = np.unique(labels, return_counts=True)
    cnt_dict = dict(zip(unique, cnts))

    weights = []
    for label in labels:
        weights.append(n_samples / float(cnt_dict[label]))
    return weights


class EnsembleTrainer:
    """
    Trainer class for ensemble models with support for different training strategies.
    """

    def __init__(self, model, config, device=None):
        """
        Initialize the ensemble trainer.

        Args:
            model: The ensemble model to train
            config: Configuration object with training parameters
            device: Device to use for training
        """
        self.model = model
        self.config = config
        self.device = device if device else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # Move model to device
        self.model.to(self.device)

        # Setup loss function and optimizer
        self.setup_loss_and_optimizer()

        # Training state
        self.best_metric = -1
        self.best_metric_epoch = -1
        self.train_losses = []
        self.val_losses = []
        self.val_metrics = []
        self.attention_weights_history = []

    def setup_loss_and_optimizer(self):
        """Setup loss function and optimizer based on configuration."""
        # Loss function
        if hasattr(self.config, 'LOSS_FUNCTION') and self.config.LOSS_FUNCTION == 'focal':
            self.criterion = FocalLoss(gamma=2.0, alpha=0.25)
        else:
            self.criterion = nn.BCEWithLogitsLoss()

        # Optimizer
        if hasattr(self.config, 'OPTIMIZER') and self.config.OPTIMIZER == 'adamw':
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.LEARNING_RATE,
                weight_decay=self.config.WEIGHT_DECAY,
            )
        else:
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.config.LEARNING_RATE,
                weight_decay=self.config.WEIGHT_DECAY,
            )

        # Learning rate scheduler
        if hasattr(self.config, 'USE_SCHEDULER') and self.config.USE_SCHEDULER:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.EPOCHS,
                eta_min=1e-6
            )
        else:
            self.scheduler = None

    def train_epoch(self, train_loader):
        """
        Train the model for one epoch.

        Args:
            train_loader: DataLoader for training data

        Returns:
            float: Average training loss for the epoch
        """
        self.model.train()
        epoch_loss = 0
        step = 0

        for batch_data in tqdm(train_loader, desc="Training"):
            step += 1

            # Get both 2D and 3D inputs
            inputs_2d = batch_data["image_2d"].to(self.device)
            inputs_3d = batch_data["image_3d"].to(self.device)
            labels = batch_data["label"].float().to(self.device)

            self.optimizer.zero_grad()

            # Forward pass - ensemble model takes both inputs
            outputs = self.model(inputs_2d, inputs_3d)
            loss = self.criterion(outputs.squeeze(), labels.squeeze())

            # Backward pass
            loss.backward()

            # Gradient clipping to prevent exploding gradients
            if hasattr(self.config, 'GRADIENT_CLIP') and self.config.GRADIENT_CLIP:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            epoch_loss += loss.item()

            if step % 50 == 0:
                logging.info(
                    "Step {}/{}, train_loss: {:.4f}".format(
                        step, len(train_loader), loss.item()
                    )
                )

        avg_loss = epoch_loss / step
        return avg_loss

    def validate_epoch(self, valid_loader):
        """
        Validate the model for one epoch.

        Args:
            valid_loader: DataLoader for validation data

        Returns:
            tuple: (average_loss, auc_metric, predictions, targets)
        """
        self.model.eval()
        epoch_loss = 0
        step = 0

        y_pred = []
        y_true = []

        with torch.no_grad():
            for batch_data in tqdm(valid_loader, desc="Validation"):
                step += 1

                inputs_2d = batch_data["image_2d"].to(self.device)
                inputs_3d = batch_data["image_3d"].to(self.device)
                labels = batch_data["label"].float().to(self.device)

                outputs = self.model(inputs_2d, inputs_3d)
                loss = self.criterion(outputs.squeeze(), labels.squeeze())
                epoch_loss += loss.item()

                # Collect predictions and labels for metrics
                y_pred.extend(torch.sigmoid(outputs.squeeze()).cpu().numpy())
                y_true.extend(labels.squeeze().cpu().numpy())

        avg_loss = epoch_loss / step

        # Calculate AUC
        y_pred = np.array(y_pred)
        y_true = np.array(y_true)

        if len(np.unique(y_true)) > 1:  # Only calculate AUC if both classes are present
            fpr, tpr, _ = metrics.roc_curve(y_true, y_pred)
            auc_metric = metrics.auc(fpr, tpr)
        else:
            auc_metric = 0.0  # Can't calculate AUC with only one class
            logging.warning("Validation set contains only one class, AUC set to 0.0")

        return avg_loss, auc_metric, y_pred, y_true

    def train(self, train_loader, valid_loader, save_root, epochs=None, patience=None):
        """
        Main training loop.

        Args:
            train_loader: DataLoader for training data
            valid_loader: DataLoader for validation data
            save_root: Directory to save model checkpoints
            epochs: Number of training epochs (overrides config if provided)
            patience: Early stopping patience (overrides config if provided)
        """
        epochs = epochs if epochs else self.config.EPOCHS
        patience = patience if patience else self.config.PATIENCE

        counter = 0
        logging.info(f"Starting training for {epochs} epochs with patience={patience}")

        for epoch in range(epochs):
            if counter > patience:
                logging.info(f"Model not improving for {patience} epochs, stopping early")
                break

            logging.info("-" * 10)
            logging.info("Epoch {}/{}".format(epoch + 1, epochs))

            # Training phase
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            logging.info(f"Epoch {epoch + 1} average train loss: {train_loss:.4f}")

            # Validation phase
            val_loss, auc_metric, _, _ = self.validate_epoch(valid_loader)
            self.val_losses.append(val_loss)
            self.val_metrics.append(auc_metric)
            logging.info(f"Epoch {epoch + 1} average valid loss: {val_loss:.4f}")
            logging.info(f"Epoch {epoch + 1} validation AUC: {auc_metric:.4f}")

            # Log attention weights if available
            if hasattr(self.model, 'get_attention_weights'):
                attention_weights = self.model.get_attention_weights()
                if attention_weights is not None:
                    self.attention_weights_history.append(attention_weights)
                    logging.info(f"Attention weights: 2D={attention_weights[0]:.3f}, 3D={attention_weights[1]:.3f}")

            # Learning rate scheduling
            if self.scheduler:
                self.scheduler.step()
                current_lr = self.optimizer.param_groups[0]['lr']
                logging.info(f"Current learning rate: {current_lr:.2e}")

            # Check for improvement
            if auc_metric > self.best_metric:
                counter = 0
                self.best_metric = auc_metric
                self.best_metric_epoch = epoch + 1

                # Save best model
                self.save_checkpoint(save_root, epoch + 1, is_best=True)
                logging.info("New best model saved!")

                # Additional: unfreeze backbones after a few epochs if they were frozen
                if (hasattr(self.config, 'FREEZE_BACKBONES') and self.config.FREEZE_BACKBONES and
                    epoch + 1 >= getattr(self.config, 'UNFREEZE_EPOCH', 5) and
                    hasattr(self.model, 'unfreeze_backbones')):
                    self.model.unfreeze_backbones()
                    logging.info("Backbone weights unfrozen for fine-tuning")

            else:
                counter += 1

            logging.info(
                "Current epoch: {} | AUC: {:.4f} | Best AUC: {:.4f} (epoch {})".format(
                    epoch + 1, auc_metric, self.best_metric, self.best_metric_epoch
                )
            )

        logging.info(
            "Training completed! Best AUC: {:.4f} at epoch: {}".format(
                self.best_metric, self.best_metric_epoch
            )
        )

        # Save training history
        self.save_training_history(save_root)

    def save_checkpoint(self, save_root, epoch, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metric': self.best_metric,
            'best_metric_epoch': self.best_metric_epoch,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': self.val_metrics,
            'attention_weights_history': self.attention_weights_history,
        }

        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        if is_best:
            torch.save(checkpoint, save_root / "best_metric_model.pth")
        else:
            torch.save(checkpoint, save_root / f"checkpoint_epoch_{epoch}.pth")

    def save_training_history(self, save_root):
        """Save training history for analysis."""
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': self.val_metrics,
            'attention_weights_history': self.attention_weights_history,
            'best_metric': self.best_metric,
            'best_metric_epoch': self.best_metric_epoch,
        }

        np.save(save_root / "training_history.npy", history)

        # Save as CSV for easy plotting
        history_df = pd.DataFrame({
            'epoch': range(1, len(self.train_losses) + 1),
            'train_loss': self.train_losses,
            'val_loss': self.val_losses,
            'val_auc': self.val_metrics,
        })
        history_df.to_csv(save_root / "training_history.csv", index=False)


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance."""

    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def create_weighted_sampler(train_df):
    """Create a weighted sampler for handling class imbalance."""
    weights = make_weights_for_balanced_classes(train_df.label.values)
    weights = torch.DoubleTensor(weights)
    sampler = torch.utils.data.sampler.WeightedRandomSampler(weights, len(train_df))
    return sampler


def setup_logging(save_root):
    """Setup logging to both console and file."""
    log_file = save_root / "training.log"

    # Create file handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("[%(levelname)s][%(asctime)s] %(message)s"))

    # Add file handler to root logger
    logging.getLogger().addHandler(file_handler)


def main():
    """Main training function."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Train ensemble model for nodule classification")
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, help='Batch size')
    parser.add_argument('--lr', type=float, help='Learning rate')
    parser.add_argument('--ensemble_type', type=str, choices=['basic', 'multi_slice'],
                       help='Type of ensemble model')
    parser.add_argument('--fusion_strategy', type=str, choices=['late', 'early', 'hybrid'],
                       help='Fusion strategy for ensemble')
    args = parser.parse_args()

    # Update config with command line arguments
    if args.epochs:
        config.EPOCHS = args.epochs
    if args.batch_size:
        config.BATCH_SIZE = args.batch_size
    if args.lr:
        config.LEARNING_RATE = args.lr
    if args.ensemble_type:
        config.ENSEMBLE_TYPE = args.ensemble_type
    if args.fusion_strategy:
        config.FUSION_STRATEGY = args.fusion_strategy

    # Set random seeds for reproducibility
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    random.seed(config.SEED)

    # Create experiment save directory
    ensemble_type = getattr(config, 'ENSEMBLE_TYPE', 'basic')
    fusion_strategy = getattr(config, 'FUSION_STRATEGY', 'late')
    experiment_name = f"ensemble-{ensemble_type}-{fusion_strategy}--e{config.EPOCHS}-bs{config.BATCH_SIZE}-lr{config.LEARNING_RATE}-{datetime.today().strftime('%Y%m%d')}"

    exp_save_root = config.EXPERIMENT_DIR / experiment_name
    exp_save_root.mkdir(parents=True, exist_ok=True)

    # Setup logging
    setup_logging(exp_save_root)

    logging.info(f"Starting ensemble training with config:")
    logging.info(f"  Ensemble type: {ensemble_type}")
    logging.info(f"  Fusion strategy: {fusion_strategy}")
    logging.info(f"  Batch size: {config.BATCH_SIZE}")
    logging.info(f"  Learning rate: {config.LEARNING_RATE}")
    logging.info(f"  Epochs: {config.EPOCHS}")
    logging.info(f"  Save directory: {exp_save_root}")

    # Load training and validation data
    try:
        train_df = pd.read_csv(config.CSV_DIR_TRAIN)
        valid_df = pd.read_csv(config.CSV_DIR_VALID)
        logging.info(f"Loaded {len(train_df)} training samples and {len(valid_df)} validation samples")
    except FileNotFoundError as e:
        logging.error(f"Could not load CSV files: {e}")
        return

    # Log dataset statistics
    logging.info(f"Training set - Malignant: {train_df.label.sum()}, Benign: {len(train_df) - train_df.label.sum()}")
    logging.info(f"Validation set - Malignant: {valid_df.label.sum()}, Benign: {len(valid_df) - valid_df.label.sum()}")

    # Create data loaders
    sampler = create_weighted_sampler(train_df)

    train_loader = get_ensemble_data_loader(
        config.DATADIR,
        train_df,
        sampler=sampler,
        workers=config.NUM_WORKERS,
        batch_size=config.BATCH_SIZE,
        rotations=config.ROTATION,
        translations=config.TRANSLATION,
        size_mm=config.SIZE_MM,
        size_px=config.SIZE_PX,
        apply_same_transform=getattr(config, 'APPLY_SAME_TRANSFORM', True),
    )

    valid_loader = get_ensemble_data_loader(
        config.DATADIR,
        valid_df,
        workers=config.NUM_WORKERS,
        batch_size=config.BATCH_SIZE,
        size_mm=config.SIZE_MM,
        size_px=config.SIZE_PX,
        rotations=None,  # No augmentation for validation
        translations=None,
        apply_same_transform=False,
    )

    # Create model
    model = create_ensemble_model(config)
    logging.info(f"Created ensemble model: {type(model).__name__}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Total parameters: {total_params:,}")
    logging.info(f"Trainable parameters: {trainable_params:,}")

    # Create trainer
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    trainer = EnsembleTrainer(model, config, device)

    # Save configuration and model metadata
    metadata = {
        "model_type": ensemble_type,
        "fusion_strategy": fusion_strategy,
        "train_csv": str(config.CSV_DIR_TRAIN),
        "valid_csv": str(config.CSV_DIR_VALID),
        "config": {k: str(v) for k, v in vars(config).items() if not k.startswith('_')},
        "experiment_name": experiment_name,
    }

    np.save(exp_save_root / "config.npy", metadata)

    with open(exp_save_root / "model_architecture.txt", "w") as f:
        f.write(str(model))

    # Start training
    try:
        trainer.train(train_loader, valid_loader, exp_save_root)
        logging.info("Training completed successfully!")
    except KeyboardInterrupt:
        logging.info("Training interrupted by user")
    except Exception as e:
        logging.error(f"Training failed with error: {e}")
        raise

    # Final save
    logging.info(f"Best validation AUC: {trainer.best_metric:.4f} at epoch {trainer.best_metric_epoch}")
    logging.info(f"Model saved to: {exp_save_root}")


if __name__ == "__main__":
    main()