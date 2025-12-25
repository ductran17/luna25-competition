"""
Data loader for ensemble model training.
Provides both 2D and 3D inputs for the ensemble model.
"""
import torch
import torch.utils.data as data
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from pathlib import Path
from dataloader import (
    CTCaseDataset,
    extract_patch,
    clip_and_scale,
    worker_init_fn,
    sample_random_coordinate_on_sphere,
    volumeTransform,
    rotateMatrixX,
    rotateMatrixY,
    rotateMatrixZ
)
from experiment_config import config


class EnsembleDataset(data.Dataset):
    """
    Dataset class for ensemble model that provides both 2D and 3D inputs.

    This dataset extracts both single 2D slices and 3D volumes from the same
    nodule block, ensuring consistent data for the ensemble model.
    """

    def __init__(
        self,
        data_dir: str,
        dataset: pd.DataFrame,
        translations: bool = None,
        rotations: tuple = None,
        size_px: int = 64,
        size_mm: int = 50,
        apply_same_transform: bool = True,  # Apply same transform to both 2D and 3D
        center_slice_only: bool = False,  # For 2D, use only center slice
    ):
        """
        Initialize ensemble dataset.

        Args:
            data_dir (str): Path to the nodule_blocks data directory
            dataset (pd.DataFrame): DataFrame with dataset information
            translations (bool): Whether to apply random translations
            rotations (tuple): Rotation ranges for augmentation
            size_px (int): Size of the patch in pixels
            size_mm (int): Size of the patch in mm
            apply_same_transform (bool): Apply same transform to 2D and 3D inputs
            center_slice_only (bool): For 2D mode, extract only center slice
        """
        self.data_dir = Path(data_dir)
        self.dataset = dataset
        self.patch_size = config.PATCH_SIZE
        self.rotations = rotations
        self.translations = translations
        self.size_px = size_px
        self.size_mm = size_mm
        self.apply_same_transform = apply_same_transform
        self.center_slice_only = center_slice_only

    def __getitem__(self, idx):
        """
        Get both 2D and 3D inputs for a single nodule.

        Returns:
            dict: Dictionary containing:
                - 'image_2d': 2D tensor (3, 1, H, W)
                - 'image_3d': 3D tensor (1, D, H, W)
                - 'label': Binary label
                - 'ID': Annotation ID
        """
        pd_data = self.dataset.iloc[idx]
        label = pd_data.label
        annotation_id = pd_data.AnnotationID

        # Load data
        image_path = self.data_dir / "image" / f"{annotation_id}.npy"
        metadata_path = self.data_dir / "metadata" / f"{annotation_id}.npy"

        img = np.load(image_path, mmap_mode="r")
        metadata = np.load(metadata_path, allow_pickle=True).item()

        origin = metadata["origin"]
        spacing = metadata["spacing"]
        transform = metadata["transform"]

        # Generate random transformations if needed
        if self.apply_same_transform and (self.rotations is not None or self.translations is not None):
            transform_params = self._generate_transform_params()
        else:
            transform_params = None

        # Extract 2D patch
        patch_2d = self._extract_2d_patch(
            img, origin, spacing, transform, transform_params
        )

        # Extract 3D patch
        patch_3d = self._extract_3d_patch(
            img, origin, spacing, transform, transform_params
        )

        # Clip and scale both patches
        patch_2d = clip_and_scale(patch_2d)
        patch_3d = clip_and_scale(patch_3d)

        # Ensure float32 dtype
        patch_2d = patch_2d.astype(np.float32)
        patch_3d = patch_3d.astype(np.float32)

        target = torch.ones((1,)) * label

        sample = {
            "image_2d": torch.from_numpy(patch_2d),
            "image_3d": torch.from_numpy(patch_3d),
            "label": target.long(),
            "ID": annotation_id,
        }

        return sample

    def _generate_transform_params(self):
        """Generate random transformation parameters for consistent augmentation."""
        params = {}

        if self.rotations is not None:
            # Pass the rotation ranges directly, extract_patch will generate random values
            params['rotations'] = self.rotations

        if self.translations is not None:
            radius = np.random.random_sample() * 2.5  # Same as in original dataloader
            params['translation'] = sample_random_coordinate_on_sphere(radius=radius)

        return params

    def _extract_2d_patch(self, img, origin, spacing, transform, transform_params):
        """Extract 2D patch from the volume."""
        coord = tuple(np.array(self.patch_size) // 2)

        # Apply translations if specified
        translations = None
        if self.translations and transform_params and 'translation' in transform_params:
            translations = transform_params['translation']

        # Apply rotations if specified
        rotations = None
        if self.rotations and transform_params and 'rotations' in transform_params:
            rotations = transform_params['rotations']

        output_shape = (1, self.size_px, self.size_px)  # Single slice

        patch = extract_patch(
            CTData=img,
            coord=coord,
            srcVoxelOrigin=origin,
            srcWorldMatrix=transform,
            srcVoxelSpacing=spacing,
            output_shape=output_shape,
            voxel_spacing=(
                self.size_mm / self.size_px,
                self.size_mm / self.size_px,
                self.size_mm / self.size_px,
            ),
            rotations=rotations,
            translations=translations,
            coord_space_world=False,
            mode="2D",
        )

        return patch  # Shape: (3, 1, H, W) - already expanded in extract_patch

    def _extract_3d_patch(self, img, origin, spacing, transform, transform_params):
        """Extract 3D patch from the volume."""
        coord = tuple(np.array(self.patch_size) // 2)

        # Apply translations if specified
        translations = None
        if self.translations and transform_params and 'translation' in transform_params:
            translations = transform_params['translation']

        # Apply rotations if specified
        rotations = None
        if self.rotations and transform_params and 'rotations' in transform_params:
            rotations = transform_params['rotations']

        output_shape = (self.size_px, self.size_px, self.size_px)

        patch = extract_patch(
            CTData=img,
            coord=coord,
            srcVoxelOrigin=origin,
            srcWorldMatrix=transform,
            srcVoxelSpacing=spacing,
            output_shape=output_shape,
            voxel_spacing=(
                self.size_mm / self.size_px,
                self.size_mm / self.size_px,
                self.size_mm / self.size_px,
            ),
            rotations=rotations,
            translations=translations,
            coord_space_world=False,
            mode="3D",
        )

        return patch  # Shape: (1, D, H, W) - already expanded in extract_patch

    def __len__(self):
        return len(self.dataset)

    def __repr__(self):
        fmt_str = "Ensemble Dataset " + self.__class__.__name__ + "\n"
        fmt_str += f"    Number of datapoints: {self.__len__()}\n"
        fmt_str += f"    Apply same transform: {self.apply_same_transform}\n"
        fmt_str += f"    Center slice only: {self.center_slice_only}\n"
        return fmt_str


def get_ensemble_data_loader(
    data_dir,
    dataset,
    sampler=None,
    workers=0,
    batch_size=32,
    size_px=64,
    size_mm=50,
    rotations=None,
    translations=None,
    apply_same_transform=True,
):
    """
    Create data loader for ensemble model training.

    Args:
        data_dir (str): Path to the nodule_blocks data directory
        dataset (pd.DataFrame): DataFrame with dataset information
        sampler (torch.utils.data.Sampler): Optional sampler for the dataset
        workers (int): Number of worker processes for data loading
        batch_size (int): Batch size
        size_px (int): Size of the patch in pixels
        size_mm (int): Size of the patch in mm
        rotations (tuple): Rotation ranges for augmentation
        translations (bool): Whether to apply random translations
        apply_same_transform (bool): Apply same transform to 2D and 3D inputs

    Returns:
        DataLoader: Configured data loader for ensemble training
    """
    data_set = EnsembleDataset(
        data_dir=data_dir,
        dataset=dataset,
        translations=translations,
        rotations=rotations,
        size_mm=size_mm,
        size_px=size_px,
        apply_same_transform=apply_same_transform,
    )

    shuffle = False
    if sampler is None:
        shuffle = True

    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        sampler=sampler,
        worker_init_fn=worker_init_fn,
    )

    return data_loader


def test_ensemble_dataloader():
    """Test the ensemble data loader."""
    import matplotlib.pyplot as plt

    print("Testing ensemble data loader...")

    # Load sample dataset (use validation set for testing)
    try:
        dataset = pd.read_csv(config.CSV_DIR_VALID)
    except FileNotFoundError:
        print("Validation CSV not found. Creating dummy dataset for testing...")
        dataset = pd.DataFrame({
            'AnnotationID': ['test_001', 'test_002', 'test_003'],
            'label': [0, 1, 0]
        })

    # Create ensemble data loader
    ensemble_loader = get_ensemble_data_loader(
        data_dir=config.DATADIR,
        dataset=dataset[:5],  # Use only first 5 samples for testing
        workers=0,
        batch_size=2,
        size_px=config.SIZE_PX,
        size_mm=config.SIZE_MM,
        rotations=config.ROTATION,
        translations=config.TRANSLATION,
        apply_same_transform=True,
    )

    print(f"Dataset size: {len(ensemble_loader.dataset)}")

    # Test data loading
    for i, batch in enumerate(ensemble_loader):
        print(f"\nBatch {i}:")
        print(f"  2D image shape: {batch['image_2d'].shape}")
        print(f"  3D image shape: {batch['image_3d'].shape}")
        print(f"  Labels shape: {batch['label'].shape}")
        print(f"  Labels: {batch['label'].tolist()}")
        print(f"  IDs: {batch['ID']}")

        # Check data ranges
        print(f"  2D image range: [{batch['image_2d'].min():.3f}, {batch['image_2d'].max():.3f}]")
        print(f"  3D image range: [{batch['image_3d'].min():.3f}, {batch['image_3d'].max():.3f}]")

        if i >= 2:  # Only test first few batches
            break

    print("\nEnsemble data loader test completed successfully!")


def compare_data_loaders():
    """
    Compare outputs of original and ensemble data loaders to ensure consistency.
    """
    print("Comparing original and ensemble data loaders...")

    # Load sample dataset
    try:
        dataset = pd.read_csv(config.CSV_DIR_VALID)
        sample_dataset = dataset[:5]  # Use first 5 samples
    except FileNotFoundError:
        print("Validation CSV not found. Skipping comparison test.")
        return

    # Create original data loaders
    from dataloader import get_data_loader

    loader_2d = get_data_loader(
        data_dir=config.DATADIR,
        dataset=sample_dataset,
        mode="2D",
        workers=0,
        batch_size=1,
        size_px=config.SIZE_PX,
        size_mm=config.SIZE_MM,
        rotations=config.ROTATION,
        translations=config.TRANSLATION,
    )

    loader_3d = get_data_loader(
        data_dir=config.DATADIR,
        dataset=sample_dataset,
        mode="3D",
        workers=0,
        batch_size=1,
        size_px=config.SIZE_PX,
        size_mm=config.SIZE_MM,
        rotations=config.ROTATION,
        translations=config.TRANSLATION,
    )

    # Create ensemble data loader with same transforms disabled
    ensemble_loader = get_ensemble_data_loader(
        data_dir=config.DATADIR,
        dataset=sample_dataset,
        workers=0,
        batch_size=1,
        size_px=config.SIZE_PX,
        size_mm=config.SIZE_MM,
        rotations=None,  # Disable transforms for comparison
        translations=None,
        apply_same_transform=False,
    )

    print("Comparing first samples...")

    # Get samples from each loader
    batch_2d = next(iter(loader_2d))
    batch_3d = next(iter(loader_3d))
    batch_ensemble = next(iter(ensemble_loader))

    print(f"Original 2D shape: {batch_2d['image'].shape}")
    print(f"Original 3D shape: {batch_3d['image'].shape}")
    print(f"Ensemble 2D shape: {batch_ensemble['image_2d'].shape}")
    print(f"Ensemble 3D shape: {batch_ensemble['image_3d'].shape}")

    # Check if data is consistent (should be similar with same seed)
    print("\nData comparison (should be similar with no augmentation):")
    print(f"Original 2D mean: {batch_2d['image'].mean():.4f}")
    print(f"Ensemble 2D mean: {batch_ensemble['image_2d'].mean():.4f}")
    print(f"Original 3D mean: {batch_3d['image'].mean():.4f}")
    print(f"Ensemble 3D mean: {batch_ensemble['image_3d'].mean():.4f}")


if __name__ == "__main__":
    # Set random seed for reproducible results
    torch.manual_seed(42)
    np.random.seed(42)

    test_ensemble_dataloader()
    print("\n" + "="*50 + "\n")
    compare_data_loaders()