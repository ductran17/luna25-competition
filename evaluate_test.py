"""
Evaluate trained ensemble model on test set.
This script loads the best model and evaluates on the held-out test set.
"""
import logging
import numpy as np
import torch
import torch.nn as nn
import sklearn.metrics as metrics
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

# Import ensemble components
from models.model_ensemble import create_ensemble_model
from dataloader_ensemble import get_ensemble_data_loader
from experiment_config import config

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s][%(asctime)s] %(message)s",
    datefmt="%I:%M:%S",
)


def evaluate_model(model, test_loader, device):
    """
    Evaluate model on test set.

    Args:
        model: Trained model
        test_loader: DataLoader for test data
        device: Device to use

    Returns:
        dict: Dictionary containing evaluation metrics
        all_predictions: Predicted probabilities
        all_labels: True labels
        fpr: False positive rates (for ROC)
        tpr: True positive rates (for ROC)
    """
    model.eval()

    all_predictions = []
    all_labels = []
    all_logits = []

    with torch.no_grad():
        for batch_data in tqdm(test_loader, desc="Testing"):
            inputs_2d = batch_data["image_2d"].to(device)
            inputs_3d = batch_data["image_3d"].to(device)
            labels = batch_data["label"].float().to(device)

            # Forward pass
            outputs = model(inputs_2d, inputs_3d)

            # Collect predictions and labels
            all_logits.extend(outputs.squeeze().cpu().numpy())
            all_labels.extend(labels.squeeze().cpu().numpy())

    # Convert to numpy arrays
    all_logits = np.array(all_logits)
    all_labels = np.array(all_labels)

    # Apply sigmoid to get probabilities
    all_predictions = torch.sigmoid(torch.from_numpy(all_logits)).numpy()

    # Calculate metrics
    results = {}

    # AUC & ROC curve
    if len(np.unique(all_labels)) > 1:
        fpr, tpr, thresholds = metrics.roc_curve(all_labels, all_predictions)
        results['auc'] = metrics.auc(fpr, tpr)
    else:
        results['auc'] = 0.0
        fpr, tpr = None, None
        logging.warning("Test set contains only one class, cannot calculate AUC or ROC")

    # Accuracy (threshold = 0.5)
    predicted_classes = (all_predictions >= 0.5).astype(int)
    results['accuracy'] = metrics.accuracy_score(all_labels, predicted_classes)

    # Precision, Recall, F1
    results['precision'] = metrics.precision_score(all_labels, predicted_classes, zero_division=0)
    results['recall'] = metrics.recall_score(all_labels, predicted_classes, zero_division=0)
    results['f1'] = metrics.f1_score(all_labels, predicted_classes, zero_division=0)

    # Confusion Matrix
    cm = metrics.confusion_matrix(all_labels, predicted_classes)
    results['confusion_matrix'] = cm

    # Sensitivity (Recall for positive class), Specificity
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        results['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        results['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    else:
        results['sensitivity'] = 0.0
        results['specificity'] = 0.0

    return results, all_predictions, all_labels, fpr, tpr


def plot_roc_curve(fpr, tpr, auc_score, save_path):
    """
    Plot and save ROC curve.

    Args:
        fpr: False positive rates
        tpr: True positive rates
        auc_score: AUC score
        save_path: Path to save the plot
    """
    if fpr is None or tpr is None:
        logging.warning("Cannot plot ROC curve - only one class in test set")
        return

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Save plot
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    logging.info(f"ROC curve saved to: {save_path}")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate ensemble model on test set")
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model directory')
    parser.add_argument('--test_csv', type=str, default=None,
                        help='Path to test CSV (default: use config.CSV_DIR_TEST)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size (default: use config.BATCH_SIZE)')
    args = parser.parse_args()

    # Use test CSV from args or config
    test_csv_path = args.test_csv if args.test_csv else config.CSV_DIR_TEST

    # Load test data
    try:
        test_df = pd.read_csv(test_csv_path)
        logging.info(f"Loaded {len(test_df)} test samples from {test_csv_path}")
    except FileNotFoundError as e:
        logging.error(f"Could not load test CSV: {e}")
        logging.error("Please run split_train_test_data.py first to create test.csv")
        return

    # Log test set statistics
    logging.info(f"Test set - Malignant: {test_df.label.sum()}, Benign: {len(test_df) - test_df.label.sum()}")

    # Create test data loader (NO augmentation)
    batch_size = args.batch_size if args.batch_size else config.BATCH_SIZE
    test_loader = get_ensemble_data_loader(
        config.DATADIR,
        test_df,
        workers=config.NUM_WORKERS,
        batch_size=batch_size,
        size_mm=config.SIZE_MM,
        size_px=config.SIZE_PX,
        rotations=None,  # No augmentation for testing
        translations=None,
        apply_same_transform=False,
    )

    # Load model configuration
    model_path = Path(args.model_path)
    config_path = model_path / "config.npy"

    if config_path.exists():
        try:
            config_data = np.load(config_path, allow_pickle=True).item()
            if 'config' in config_data:
                # Update config with saved model config
                # But DON'T override paths that might be hardcoded
                saved_config = config_data['config']
                paths_to_skip = ['DATADIR', 'MODEL_RGB_I3D', 'CSV_DIR', 'CSV_DIR_TRAIN',
                                 'CSV_DIR_VALID', 'CSV_DIR_TEST', 'EXPERIMENT_DIR', 'RESOURCES']

                for key, value in saved_config.items():
                    if hasattr(config, key) and key not in paths_to_skip:
                        setattr(config, key, value)

                # IMPORTANT: Set ensemble type and fusion strategy from saved metadata
                ensemble_type = config_data.get('model_type', 'basic')
                fusion_strategy = config_data.get('fusion_strategy', 'late')
                setattr(config, 'ENSEMBLE_TYPE', ensemble_type)
                setattr(config, 'FUSION_STRATEGY', fusion_strategy)

                logging.info(f"Loaded model config: {ensemble_type} ensemble with {fusion_strategy} fusion")
        except Exception as e:
            logging.warning(f"Could not load config file: {e}")

    # Create model
    model = create_ensemble_model(config)
    logging.info(f"Created ensemble model: {type(model).__name__}")

    # Load model weights
    model_file = model_path / "best_metric_model.pth"
    if not model_file.exists():
        logging.error(f"Model file not found: {model_file}")
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    model.to(device)

    try:
        # Load checkpoint with weights_only=False to handle numpy arrays in the checkpoint
        # This is safe for your own trained models
        checkpoint = torch.load(model_file, map_location=device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        logging.info("Model weights loaded successfully")
    except Exception as e:
        logging.error(f"Failed to load model weights: {e}")
        return

    # Evaluate on test set
    logging.info("Evaluating on test set...")
    results, predictions, labels, fpr, tpr = evaluate_model(model, test_loader, device)

    # Print results
    logging.info("\n" + "="*50)
    logging.info("TEST SET EVALUATION RESULTS")
    logging.info("="*50)
    logging.info(f"AUC: {results['auc']:.4f}")
    logging.info(f"Accuracy: {results['accuracy']:.4f}")
    logging.info(f"Precision: {results['precision']:.4f}")
    logging.info(f"Recall (Sensitivity): {results['recall']:.4f}")
    logging.info(f"Specificity: {results['specificity']:.4f}")
    logging.info(f"F1 Score: {results['f1']:.4f}")
    logging.info(f"\nConfusion Matrix:")
    logging.info(f"  TN={results['confusion_matrix'][0,0]}, FP={results['confusion_matrix'][0,1]}")
    logging.info(f"  FN={results['confusion_matrix'][1,0]}, TP={results['confusion_matrix'][1,1]}")
    logging.info("="*50)

    # Save results
    results_path = model_path / "test_results.txt"
    with open(results_path, "w") as f:
        f.write("TEST SET EVALUATION RESULTS\n")
        f.write("="*50 + "\n")
        f.write(f"Model path: {model_path}\n")
        f.write(f"Test samples: {len(test_df)}\n")
        f.write(f"Malignant: {test_df.label.sum()}, Benign: {len(test_df) - test_df.label.sum()}\n\n")
        f.write(f"AUC: {results['auc']:.4f}\n")
        f.write(f"Accuracy: {results['accuracy']:.4f}\n")
        f.write(f"Precision: {results['precision']:.4f}\n")
        f.write(f"Recall (Sensitivity): {results['recall']:.4f}\n")
        f.write(f"Specificity: {results['specificity']:.4f}\n")
        f.write(f"F1 Score: {results['f1']:.4f}\n")
        f.write(f"\nConfusion Matrix:\n")
        f.write(f"  TN={results['confusion_matrix'][0,0]}, FP={results['confusion_matrix'][0,1]}\n")
        f.write(f"  FN={results['confusion_matrix'][1,0]}, TP={results['confusion_matrix'][1,1]}\n")

    logging.info(f"\nResults saved to: {results_path}")

    # Plot and save ROC curve
    roc_path = model_path / "roc_curve.png"
    plot_roc_curve(fpr, tpr, results['auc'], roc_path)

    # Save predictions to CSV (automatic)
    preds_df = pd.DataFrame({
        'true_label': labels,
        'predicted_probability': predictions,
        'predicted_class': (predictions >= 0.5).astype(int)
    })
    preds_path = model_path / "test_predictions.csv"
    preds_df.to_csv(preds_path, index=False)
    logging.info(f"Predictions saved to: {preds_path}")


if __name__ == "__main__":
    main()
