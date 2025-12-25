"""
Ensemble model combining 2D ResNet18 and 3D I3D for pulmonary nodule classification.
Implements both early and late fusion strategies.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models.model_2d import ResNet18
from models.model_3d import I3D


class EnsembleModel(nn.Module):
    """
    Ensemble model that combines 2D and 3D CNNs for nodule classification.

    This model processes both 2D slices and 3D volumes, then combines their
    predictions using learnable fusion weights.
    """

    def __init__(
        self,
        num_classes=1,
        fusion_strategy='late',  # 'late', 'early', or 'hybrid'
        use_attention=True,
        dropout_rate=0.3,
        freeze_backbones=False
    ):
        """
        Args:
            num_classes (int): Number of output classes
            fusion_strategy (str): How to combine 2D and 3D features
            use_attention (bool): Whether to use attention mechanism
            dropout_rate (float): Dropout rate for fusion layers
            freeze_backbones (bool): Whether to freeze backbone weights initially
        """
        super(EnsembleModel, self).__init__()

        self.fusion_strategy = fusion_strategy
        self.use_attention = use_attention
        self.num_classes = num_classes

        # Initialize 2D and 3D backbones
        self.model_2d = ResNet18(num_classes=512)  # ResNet18 outputs 512 features by default
        self.model_3d = I3D(
            num_classes=256,  # I3D outputs 256 features
            input_channels=3,  # Use 3 channels for RGB modality, single channel will be expanded in forward pass
            modality="rgb",
            pre_trained=True,
            freeze_bn=True
        )

        # Modify final layers to extract features instead of classification
        self._modify_backbones()

        # Freeze backbone weights if specified
        if freeze_backbones:
            self._freeze_backbones()

        # Fusion layers
        if fusion_strategy == 'late':
            # Late fusion: combine final predictions
            self.fusion_layer = self._build_late_fusion(dropout_rate)
        elif fusion_strategy == 'early':
            # Early fusion: combine intermediate features
            self.fusion_layer = self._build_early_fusion(dropout_rate)
        elif fusion_strategy == 'hybrid':
            # Hybrid fusion: combine both features and predictions
            self.fusion_layer = self._build_hybrid_fusion(dropout_rate)
        else:
            raise ValueError(f"Unknown fusion strategy: {fusion_strategy}")

        # Attention mechanism for model weighting
        if use_attention:
            self.attention_weights = nn.Parameter(torch.ones(2) / 2)  # Equal initial weights
            self.attention_activation = nn.Softmax(dim=0)

        # Final classification layer
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self._get_fusion_input_size(), 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, num_classes)
        )

        self._initialize_weights()

    def _modify_backbones(self):
        """Modify backbones to output features instead of final classification."""
        # Modify 2D model
        # Get the number of features from the first Linear layer in the Sequential
        if isinstance(self.model_2d.resnet18.fc, nn.Sequential):
            num_features_2d = self.model_2d.resnet18.fc[0].in_features
        else:
            num_features_2d = self.model_2d.resnet18.fc.in_features
        self.model_2d.resnet18.fc = nn.Identity()  # Remove final classification layer

        # Modify 3D model - keep the feature extraction part, replace final layer
        # The I3D model's final conv3d_0c_1x1 will give us features

    def _freeze_backbones(self):
        """Freeze backbone weights for transfer learning."""
        for param in self.model_2d.parameters():
            param.requires_grad = False
        for param in self.model_3d.parameters():
            param.requires_grad = False

    def _build_late_fusion(self, dropout_rate):
        """Build late fusion layers (combine predictions)."""
        return nn.Sequential(
            nn.Linear(512, 128),  # Process 512 features from 2D and 256 from 3D separately
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
        )

    def _build_early_fusion(self, dropout_rate):
        """Build early fusion layers (combine features)."""
        return nn.Sequential(
            nn.Linear(768, 256),  # 512 (2D) + 256 (3D) features
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
        )

    def _build_hybrid_fusion(self, dropout_rate):
        """Build hybrid fusion layers (combine both features and predictions)."""
        return nn.Sequential(
            nn.Linear(1024, 384),  # 512 (2D) + 256 (3D) + 256 (predictions)
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
        )

    def _get_fusion_input_size(self):
        """Get input size for the final classifier based on fusion strategy."""
        if self.fusion_strategy == 'late':
            return 128  # After fusion layer
        elif self.fusion_strategy == 'early':
            return 256  # After fusion layer
        elif self.fusion_strategy == 'hybrid':
            return 384  # After fusion layer

    def _initialize_weights(self):
        """Initialize weights for new layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _extract_2d_features(self, x):
        """Extract features from 2D model."""
        # Input: (batch_size, 3, 1, 64, 64)
        batch_size = x.shape[0]

        # Reshape for 2D processing: (batch_size, 3, 64, 64)
        x_2d = x.squeeze(2)

        # Extract features
        features_2d = self.model_2d(x_2d)

        return features_2d

    def _extract_3d_features(self, x):
        """Extract features from 3D model."""
        # Input: (batch_size, 1, 64, 64, 64)

        # Extract features through the 3D network
        features_3d = self.model_3d(x)

        return features_3d

    def _apply_attention(self, features_2d, features_3d, pred_2d=None, pred_3d=None):
        """Apply attention weights to combine features/predictions."""
        weights = self.attention_activation(self.attention_weights)

        if self.fusion_strategy == 'early':
            # Apply attention to features
            weighted_2d = features_2d * weights[0]
            weighted_3d = features_3d * weights[1]
            return torch.cat([weighted_2d, weighted_3d], dim=1)

        elif self.fusion_strategy == 'late':
            # Apply attention to processed features
            weighted_2d = features_2d * weights[0]
            weighted_3d = features_3d * weights[1]
            return weighted_2d + weighted_3d

        elif self.fusion_strategy == 'hybrid':
            # Apply attention to both features and predictions
            weighted_features_2d = features_2d * weights[0]
            weighted_features_3d = features_3d * weights[1]
            weighted_pred_2d = pred_2d * weights[0]
            weighted_pred_3d = pred_3d * weights[1]

            return torch.cat([
                weighted_features_2d,
                weighted_features_3d,
                weighted_pred_2d + weighted_pred_3d
            ], dim=1)

    def forward(self, x_2d, x_3d):
        """
        Forward pass of the ensemble model.

        Args:
            x_2d (torch.Tensor): 2D input tensor (batch_size, 3, 1, 64, 64)
            x_3d (torch.Tensor): 3D input tensor (batch_size, 1, 64, 64, 64)

        Returns:
            torch.Tensor: Classification logits (batch_size, num_classes)
        """
        # Extract features from both models
        features_2d = self._extract_2d_features(x_2d)
        features_3d = self._extract_3d_features(x_3d)

        if self.fusion_strategy == 'early':
            # Early fusion: combine features directly
            if self.use_attention:
                fused_features = self._apply_attention(features_2d, features_3d)
            else:
                fused_features = torch.cat([features_2d, features_3d], dim=1)

            # Process through fusion layer
            fused_features = self.fusion_layer(fused_features)

        elif self.fusion_strategy == 'late':
            # Late fusion: process features separately then combine
            # For late fusion, we need separate projection layers since features have different dimensions
            if not hasattr(self, 'fusion_2d'):
                self.fusion_2d = nn.Sequential(
                    nn.Linear(512, 128),
                    nn.ReLU(inplace=True),
                    nn.Dropout(self.fusion_layer[2].p if hasattr(self.fusion_layer[2], 'p') else 0.3),
                ).to(features_2d.device)
                self.fusion_3d = nn.Sequential(
                    nn.Linear(256, 128),
                    nn.ReLU(inplace=True),
                    nn.Dropout(self.fusion_layer[2].p if hasattr(self.fusion_layer[2], 'p') else 0.3),
                ).to(features_3d.device)

            processed_2d = self.fusion_2d(features_2d)
            processed_3d = self.fusion_3d(features_3d)

            if self.use_attention:
                fused_features = self._apply_attention(processed_2d, processed_3d)
            else:
                fused_features = (processed_2d + processed_3d) / 2

        elif self.fusion_strategy == 'hybrid':
            # Hybrid fusion: combine both features and intermediate predictions
            # For hybrid fusion, we need separate projection layers for features and predictions
            if not hasattr(self, 'fusion_2d_hybrid'):
                self.fusion_2d_hybrid = nn.Sequential(
                    nn.Linear(512, 128),
                    nn.ReLU(inplace=True),
                    nn.Dropout(self.fusion_layer[2].p if hasattr(self.fusion_layer[2], 'p') else 0.3),
                ).to(features_2d.device)
                self.fusion_3d_hybrid = nn.Sequential(
                    nn.Linear(256, 128),
                    nn.ReLU(inplace=True),
                    nn.Dropout(self.fusion_layer[2].p if hasattr(self.fusion_layer[2], 'p') else 0.3),
                ).to(features_3d.device)

            intermediate_pred_2d = self.fusion_2d_hybrid(features_2d)
            intermediate_pred_3d = self.fusion_3d_hybrid(features_3d)

            if self.use_attention:
                fused_features = self._apply_attention(
                    features_2d, features_3d,
                    intermediate_pred_2d, intermediate_pred_3d
                )
            else:
                fused_features = torch.cat([
                    features_2d, features_3d,
                    (intermediate_pred_2d + intermediate_pred_3d) / 2
                ], dim=1)

            fused_features = self.fusion_layer(fused_features)

        # Final classification
        output = self.classifier(fused_features)

        return output

    def get_attention_weights(self):
        """Get current attention weights for interpretability."""
        if self.use_attention:
            return self.attention_activation(self.attention_weights).detach().cpu().numpy()
        else:
            return None

    def unfreeze_backbones(self):
        """Unfreeze backbone weights for fine-tuning."""
        for param in self.model_2d.parameters():
            param.requires_grad = True
        for param in self.model_3d.parameters():
            param.requires_grad = True


class MultiSliceEnsemble(nn.Module):
    """
    Advanced ensemble that processes multiple slices from the 3D volume
    and combines them with the 3D volume features.
    """

    def __init__(
        self,
        num_classes=1,
        num_slices=3,  # Number of central slices to extract
        slice_spacing=16,  # Spacing between slices
        use_attention=True,
        dropout_rate=0.3
    ):
        super(MultiSliceEnsemble, self).__init__()

        self.num_slices = num_slices
        self.slice_spacing = slice_spacing
        self.use_attention = use_attention

        # Single 2D model for processing all slices
        self.model_2d = ResNet18(num_classes=512)  # ResNet18 outputs 512 features by default
        self.model_3d = I3D(num_classes=256, input_channels=3, modality="rgb", pre_trained=True, freeze_bn=True)

        # Modify backbones
        # Get the number of features from the first Linear layer in the Sequential
        if isinstance(self.model_2d.resnet18.fc, nn.Sequential):
            num_features_2d = self.model_2d.resnet18.fc[0].in_features
        else:
            num_features_2d = self.model_2d.resnet18.fc.in_features
        self.model_2d.resnet18.fc = nn.Identity()

        # Slice fusion layer
        self.slice_fusion = nn.Sequential(
            nn.Linear(512 * num_slices, 256),  # ResNet18 outputs 512 features, not 256
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate)
        )

        # Cross-modal attention
        if use_attention:
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=256,
                num_heads=8,
                dropout=dropout_rate
            )

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512 if use_attention else 512, 128),  # slice_fused + 3d_features
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, num_classes)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights for new layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _extract_slices(self, x_3d):
        """Extract multiple central slices from 3D volume."""
        batch_size, channels, depth, height, width = x_3d.shape
        center_slice = depth // 2

        slices = []
        half_num_slices = self.num_slices // 2

        for i in range(-half_num_slices, half_num_slices + 1):
            slice_idx = center_slice + i * self.slice_spacing
            slice_idx = max(0, min(depth - 1, slice_idx))

            # Extract slice and expand to 3 channels
            slice_tensor = x_3d[:, :, slice_idx, :, :].expand(-1, 3, -1, -1)
            slices.append(slice_tensor)

        return torch.stack(slices, dim=1)  # (batch_size, num_slices, 3, height, width)

    def forward(self, x_2d, x_3d):
        """
        Forward pass processing multiple slices + 3D volume.

        Args:
            x_2d (torch.Tensor): Original 2D single slice (batch_size, 3, 1, 64, 64)
            x_3d (torch.Tensor): 3D volume (batch_size, 1, 64, 64, 64)

        Returns:
            torch.Tensor: Classification logits (batch_size, num_classes)
        """
        batch_size = x_3d.shape[0]

        # Extract multiple slices from 3D volume
        multi_slices = self._extract_slices(x_3d)  # (batch_size, num_slices, 3, H, W)

        # Process each slice through 2D model
        slice_features = []
        for i in range(self.num_slices):
            slice_input = multi_slices[:, i, :, :, :]  # (batch_size, 3, H, W)
            slice_feat = self.model_2d(slice_input)  # (batch_size, 512)
            slice_features.append(slice_feat)

        # Fuse slice features
        concat_slice_features = torch.cat(slice_features, dim=1)  # (batch_size, 512 * num_slices)
        fused_slice_features = self.slice_fusion(concat_slice_features)  # (batch_size, 256)

        # Extract 3D features
        features_3d = self.model_3d(x_3d)  # (batch_size, 256)

        # Apply cross-modal attention if enabled
        if self.use_attention:
            # Reshape for attention: (seq_len, batch_size, embed_dim)
            slice_query = fused_slice_features.unsqueeze(0)  # (1, batch_size, 256)
            features_3d_key = features_3d.unsqueeze(0)      # (1, batch_size, 256)
            features_3d_value = features_3d.unsqueeze(0)    # (1, batch_size, 256)

            attended_features, _ = self.cross_attention(
                slice_query, features_3d_key, features_3d_value
            )
            attended_features = attended_features.squeeze(0)  # (batch_size, 256)

            # Combine original slice features with attended features
            combined_features = torch.cat([fused_slice_features, attended_features], dim=1)
        else:
            combined_features = torch.cat([fused_slice_features, features_3d], dim=1)

        # Final classification
        output = self.classifier(combined_features)

        return output


def create_ensemble_model(config):
    """
    Factory function to create ensemble models based on configuration.

    Args:
        config: Configuration object with model parameters

    Returns:
        nn.Module: Configured ensemble model
    """
    model_type = getattr(config, 'ENSEMBLE_TYPE', 'basic')

    if model_type == 'basic':
        return EnsembleModel(
            num_classes=getattr(config, 'NUM_CLASSES', 1),
            fusion_strategy=getattr(config, 'FUSION_STRATEGY', 'late'),
            use_attention=getattr(config, 'USE_ATTENTION', True),
            dropout_rate=getattr(config, 'DROPOUT_RATE', 0.3),
            freeze_backbones=getattr(config, 'FREEZE_BACKBONES', True)
        )
    elif model_type == 'multi_slice':
        return MultiSliceEnsemble(
            num_classes=getattr(config, 'NUM_CLASSES', 1),
            num_slices=getattr(config, 'NUM_SLICES', 3),
            slice_spacing=getattr(config, 'SLICE_SPACING', 16),
            use_attention=getattr(config, 'USE_ATTENTION', True),
            dropout_rate=getattr(config, 'DROPOUT_RATE', 0.3)
        )
    else:
        raise ValueError(f"Unknown ensemble type: {model_type}")


def test_ensemble_model():
    """Test the ensemble model with dummy data."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Test basic ensemble
    print("Testing basic ensemble model...")
    model = EnsembleModel(
        num_classes=1,
        fusion_strategy='late',
        use_attention=True,
        dropout_rate=0.3
    ).to(device)

    # Create dummy data
    batch_size = 4
    x_2d = torch.randn(batch_size, 3, 1, 64, 64).to(device)
    x_3d = torch.randn(batch_size, 1, 64, 64, 64).to(device)

    # Forward pass
    with torch.no_grad():
        output = model(x_2d, x_3d)
        print(f"Basic ensemble output shape: {output.shape}")
        print(f"Attention weights: {model.get_attention_weights()}")

    # Test multi-slice ensemble
    print("\nTesting multi-slice ensemble model...")
    multi_model = MultiSliceEnsemble(
        num_classes=1,
        num_slices=3,
        slice_spacing=16
    ).to(device)

    with torch.no_grad():
        multi_output = multi_model(x_2d, x_3d)
        print(f"Multi-slice ensemble output shape: {multi_output.shape}")

    print("\nEnsemble model tests completed successfully!")


if __name__ == "__main__":
    test_ensemble_model()