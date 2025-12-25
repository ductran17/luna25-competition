#!/usr/bin/env python3
"""
Optimized preprocessing script for LUNA25 nodule blocks extraction.

This script extracts 3D nodule blocks from CT scans with optimal parameters
for training deep learning models. It includes data augmentation, quality checks,
and efficient memory management.

Usage:
    python preprocess_nodule_blocks_optimized.py \
        --annotations_path data/annotations.csv \
        --ct_scans_dir /path/to/ct_scans \
        --output_dir /path/to/output \
        --patch_size 96 \
        --spacing_mm 0.7 \
        --hu_range [-1000, 400] \
        --data_augmentation \
        --quality_check
"""

import os
import sys
import argparse
import logging
import numpy as np
import pandas as pd
from pathlib import Path
import SimpleITK as sitk
from tqdm import tqdm
import multiprocessing as mp
from functools import partial
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(asctime)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

class NoduleBlockExtractor:
    """
    Optimized nodule block extractor with quality checks and data augmentation.
    """

    def __init__(self, config):
        """
        Initialize the extractor with configuration parameters.

        Args:
            config (dict): Configuration dictionary with extraction parameters
        """
        self.config = config
        self.patch_size = config['patch_size']
        self.spacing_mm = config['spacing_mm']
        self.hu_range = config['hu_range']
        self.augmentation_enabled = config.get('data_augmentation', False)
        self.quality_check_enabled = config.get('quality_check', True)

        # Statistics tracking
        self.stats = {
            'total_processed': 0,
            'successful': 0,
            'failed': 0,
            'quality_rejected': 0,
            'augmented_samples': 0
        }

    def load_ct_scan(self, ct_path):
        """
        Load CT scan with memory optimization.

        Args:
            ct_path (str): Path to CT scan file

        Returns:
            tuple: (image_array, spacing, origin, direction)
        """
        try:
            # Use SimpleITK for efficient loading
            sitk_image = sitk.ReadImage(ct_path)

            # Convert to numpy array
            image_array = sitk.GetArrayFromImage(sitk_image)  # Shape: (Z, Y, X)

            # Get metadata
            spacing = sitk_image.GetSpacing()  # (z, y, x)
            origin = sitk_image.GetOrigin()    # (x, y, z)
            direction = sitk_image.GetDirection()

            return image_array, spacing, origin, direction

        except Exception as e:
            logger.error(f"Failed to load CT scan {ct_path}: {e}")
            return None, None, None, None

    def world_to_voxel_coords(self, world_coords, origin, spacing, direction):
        """
        Convert world coordinates to voxel coordinates.

        Args:
            world_coords (tuple): World coordinates (x, y, z)
            origin (tuple): Image origin
            spacing (tuple): Voxel spacing
            direction (tuple): Image direction matrix

        Returns:
            tuple: Voxel coordinates (z, y, x)
        """
        # Convert to numpy arrays
        world_coords = np.array(world_coords)
        origin = np.array(origin)
        spacing = np.array(spacing)

        # Reshape direction matrix
        direction = np.array(direction).reshape(3, 3)

        # Transform to voxel coordinates
        voxel_coords = np.linalg.inv(direction).dot(world_coords - origin) / spacing

        return tuple(voxel_coords.astype(int)[::-1])  # Return (z, y, x)

    def extract_nodule_block(self, image, center_coords, patch_size, spacing):
        """
        Extract a 3D nodule block centered at the given coordinates.

        Args:
            image (np.ndarray): 3D CT image
            center_coords (tuple): Center coordinates (z, y, x)
            patch_size (int): Size of the cubic patch
            spacing (tuple): Voxel spacing

        Returns:
            np.ndarray: Extracted nodule block
        """
        z, y, x = center_coords
        half_size = patch_size // 2

        # Calculate patch boundaries
        z_start, z_end = z - half_size, z + half_size
        y_start, y_end = y - half_size, y + half_size
        x_start, x_end = x - half_size, x + half_size

        # Extract patch with padding if necessary
        patch = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)

        # Calculate actual extraction boundaries with padding
        z_start_actual = max(0, z_start)
        z_end_actual = min(image.shape[0], z_end)
        y_start_actual = max(0, y_start)
        y_end_actual = min(image.shape[1], y_end)
        x_start_actual = max(0, x_start)
        x_end_actual = min(image.shape[2], x_end)

        # Calculate patch insertion coordinates
        z_patch_start = z_start_actual - z_start
        y_patch_start = y_start_actual - y_start
        x_patch_start = x_start_actual - x_start

        # Extract valid region
        valid_shape = (z_end_actual - z_start_actual,
                      y_end_actual - y_start_actual,
                      x_end_actual - x_start_actual)

        if valid_shape[0] > 0 and valid_shape[1] > 0 and valid_shape[2] > 0:
            patch[z_patch_start:z_patch_start + valid_shape[0],
                  y_patch_start:y_patch_start + valid_shape[1],
                  x_patch_start:x_patch_start + valid_shape[2]] = \
                image[z_start_actual:z_end_actual,
                      y_start_actual:y_end_actual,
                      x_start_actual:x_end_actual]

        return patch

    def normalize_hu_values(self, image):
        """
        Normalize Hounsfield Unit values to specified range.

        Args:
            image (np.ndarray): Input image

        Returns:
            np.ndarray: Normalized image
        """
        hu_min, hu_max = self.hu_range

        # Clip values to range
        image = np.clip(image, hu_min, hu_max)

        # Normalize to [0, 1]
        image = (image - hu_min) / (hu_max - hu_min)

        return image.astype(np.float32)

    def resample_patch(self, patch, original_spacing, target_spacing):
        """
        Resample patch to target spacing.

        Args:
            patch (np.ndarray): Input patch
            original_spacing (tuple): Original voxel spacing
            target_spacing (float): Target voxel spacing

        Returns:
            np.ndarray: Resampled patch
        """
        # Convert to SimpleITK image
        sitk_patch = sitk.GetImageFromArray(patch)
        sitk_patch.SetSpacing(original_spacing)

        # Calculate new size
        original_size = np.array(patch.shape)
        target_spacing_3d = (target_spacing, target_spacing, target_spacing)
        new_size = (original_size * np.array(original_spacing) / target_spacing_3d).astype(int)

        # Resample
        resampler = sitk.ResampleImageFilter()
        resampler.SetOutputSpacing(target_spacing_3d)
        resampler.SetSize(new_size.tolist())
        resampler.SetOutputOrigin(sitk_patch.GetOrigin())
        resampler.SetOutputDirection(sitk_patch.GetDirection())
        resampler.SetInterpolator(sitk.sitkLinear)

        resampled_patch = sitk.GetArrayFromImage(resampler.Execute(sitk_patch))

        return resampled_patch

    def quality_check(self, patch, annotation_info):
        """
        Perform quality checks on the extracted patch.

        Args:
            patch (np.ndarray): Extracted patch
            annotation_info (dict): Annotation information

        Returns:
            bool: True if patch passes quality check
        """
        if not self.quality_check_enabled:
            return True

        # Check 1: Minimum valid voxel ratio
        valid_voxels = np.sum(patch > -1024)  # Non-air voxels
        total_voxels = patch.size
        valid_ratio = valid_voxels / total_voxels

        if valid_ratio < 0.1:  # Less than 10% valid voxels
            logger.warning(f"Low valid voxel ratio: {valid_ratio:.3f}")
            return False

        # Check 2: Reasonable HU value distribution
        mean_hu = np.mean(patch[patch > -1024])
        if mean_hu < -800 or mean_hu > 200:  # Unreasonable mean HU
            logger.warning(f"Unreasonable mean HU: {mean_hu:.1f}")
            return False

        # Check 3: Patch contains sufficient context around nodule
        center_mean = np.mean(patch[patch.shape[0]//4:3*patch.shape[0]//4,
                                      patch.shape[1]//4:3*patch.shape[1]//4,
                                      patch.shape[2]//4:3*patch.shape[2]//4])
        edge_mean = np.mean(patch)

        # Should have some contrast between center and edges
        if abs(center_mean - edge_mean) < 10:
            logger.warning(f"Low contrast patch: center={center_mean:.1f}, edge={edge_mean:.1f}")
            return False

        return True

    def apply_data_augmentation(self, patch):
        """
        Apply data augmentation to the patch.

        Args:
            patch (np.ndarray): Input patch

        Returns:
            list: List of augmented patches
        """
        augmented_patches = [patch]  # Include original

        if not self.augmentation_enabled:
            return augmented_patches

        # Augmentation 1: Small rotations (±5 degrees)
        for angle_x in [-5, 5]:
            rotated = self.rotate_patch(patch, angle_x, 0, 0)
            augmented_patches.append(rotated)

        # Augmentation 2: Small translations (±2 voxels)
        for offset_z in [-2, 2]:
            translated = self.translate_patch(patch, offset_z, 0, 0)
            augmented_patches.append(translated)

        # Augmentation 3: Intensity scaling (±10%)
        for scale_factor in [0.9, 1.1]:
            scaled = np.clip(patch * scale_factor, 0, 1)
            augmented_patches.append(scaled)

        self.stats['augmented_samples'] += len(augmented_patches) - 1

        return augmented_patches

    def rotate_patch(self, patch, angle_x, angle_y, angle_z):
        """
        Apply 3D rotation to patch.

        Args:
            patch (np.ndarray): Input patch
            angle_x, angle_y, angle_z (float): Rotation angles in degrees

        Returns:
            np.ndarray: Rotated patch
        """
        # Convert to SimpleITK image
        sitk_patch = sitk.GetImageFromArray(patch)

        # Create rotation transform
        center = [s/2 for s in patch.shape]
        transform = sitk.Euler3DTransform()
        transform.SetCenter(center)
        transform.SetRotation(angle_x, angle_y, angle_z)

        # Apply transform
        resampler = sitk.ResampleImageFilter()
        resampler.SetTransform(transform)
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetOutputPixelType(sitk.sitkFloat32)
        resampler.SetSize(patch.shape)
        resampler.SetOutputOrigin(sitk_patch.GetOrigin())
        resampler.SetOutputSpacing(sitk_patch.GetSpacing())
        resampler.SetOutputDirection(sitk_patch.GetDirection())

        rotated_patch = sitk.GetArrayFromImage(resampler.Execute(sitk_patch))

        return np.clip(rotated_patch, 0, 1)

    def translate_patch(self, patch, offset_z, offset_y, offset_x):
        """
        Apply 3D translation to patch.

        Args:
            patch (np.ndarray): Input patch
            offset_z, offset_y, offset_x (float): Translation offsets

        Returns:
            np.ndarray: Translated patch
        """
        # Pad the patch
        padded = np.pad(patch,
                       [(abs(offset_z), abs(offset_z)),
                        (abs(offset_y), abs(offset_y)),
                        (abs(offset_x), abs(offset_x))],
                       mode='constant', constant_values=0)

        # Extract translated patch
        z_start = abs(offset_z) + offset_z
        y_start = abs(offset_y) + offset_y
        x_start = abs(offset_x) + offset_x

        z_end = z_start + patch.shape[0]
        y_end = y_start + patch.shape[1]
        x_end = x_start + patch.shape[2]

        translated_patch = padded[z_start:z_end, y_start:y_end, x_start:x_end]

        return translated_patch

    def process_single_annotation(self, annotation_row, ct_scans_dir, output_dir):
        """
        Process a single annotation and extract nodule block.

        Args:
            annotation_row (pd.Series): Annotation information
            ct_scans_dir (str): Directory containing CT scans
            output_dir (str): Output directory for nodule blocks

        Returns:
            bool: True if processing was successful
        """
        try:
            self.stats['total_processed'] += 1

            # Get annotation information
            annotation_id = annotation_row['AnnotationID']
            patient_id = annotation_row['patient_id']
            coord_x = annotation_row['coordX']
            coord_y = annotation_row['coordY']
            coord_z = annotation_row['coordZ']
            label = annotation_row.get('label', 0)  # Default to 0 if not provided

            # Construct CT scan path
            ct_path = os.path.join(ct_scans_dir, f"{patient_id}.mhd")
            if not os.path.exists(ct_path):
                ct_path = os.path.join(ct_scans_dir, f"{patient_id}.nii.gz")
                if not os.path.exists(ct_path):
                    logger.warning(f"CT scan not found for patient {patient_id}")
                    return False

            # Load CT scan
            image_array, spacing, origin, direction = self.load_ct_scan(ct_path)
            if image_array is None:
                return False

            # Convert world coordinates to voxel coordinates
            center_coords = self.world_to_voxel_coords(
                (coord_x, coord_y, coord_z), origin, spacing, direction
            )

            # Extract nodule block
            patch = self.extract_nodule_block(image_array, center_coords, self.patch_size, spacing)

            # Quality check
            annotation_info = {
                'annotation_id': annotation_id,
                'center_coords': center_coords,
                'label': label
            }

            if not self.quality_check(patch, annotation_info):
                self.stats['quality_rejected'] += 1
                logger.warning(f"Quality check failed for {annotation_id}")
                return False

            # Normalize HU values
            normalized_patch = self.normalize_hu_values(patch)

            # Resample to target spacing
            if self.spacing_mm != spacing[0]:
                resampled_patch = self.resample_patch(normalized_patch, spacing, self.spacing_mm)
            else:
                resampled_patch = normalized_patch

            # Apply data augmentation
            augmented_patches = self.apply_data_augmentation(resampled_patch)

            # Save patches
            for i, aug_patch in enumerate(augmented_patches):
                # Create filename
                if i == 0:
                    filename = f"{annotation_id}.npy"
                else:
                    filename = f"{annotation_id}_aug_{i}.npy"

                # Save image
                image_path = os.path.join(output_dir, "image", filename)
                np.save(image_path, aug_patch.astype(np.float32))

                # Save metadata
                metadata = {
                    'annotation_id': annotation_id,
                    'patient_id': patient_id,
                    'label': label,
                    'original_coords': (coord_x, coord_y, coord_z),
                    'voxel_coords': center_coords,
                    'original_spacing': spacing,
                    'target_spacing': (self.spacing_mm, self.spacing_mm, self.spacing_mm),
                    'origin': origin,
                    'direction': direction,
                    'is_augmented': (i > 0)
                }

                metadata_path = os.path.join(output_dir, "metadata", filename)
                np.save(metadata_path, metadata)

            self.stats['successful'] += 1

            if self.stats['total_processed'] % 100 == 0:
                logger.info(f"Processed {self.stats['total_processed']}/{len(self.annotations)} "
                          f"(Success: {self.stats['successful']}, Failed: {self.stats['failed']})")

            return True

        except Exception as e:
            self.stats['failed'] += 1
            logger.error(f"Failed to process annotation {annotation_id}: {e}")
            return False

    def process_annotations(self, annotations_df, ct_scans_dir, output_dir):
        """
        Process all annotations and extract nodule blocks.

        Args:
            annotations_df (pd.DataFrame): Annotations DataFrame
            ct_scans_dir (str): Directory containing CT scans
            output_dir (str): Output directory for nodule blocks
        """
        # Create output directories
        os.makedirs(os.path.join(output_dir, "image"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "metadata"), exist_ok=True)

        # Store annotations for statistics
        self.annotations = annotations_df

        logger.info(f"Processing {len(annotations_df)} annotations...")
        logger.info(f"Output directory: {output_dir}")
        logger.info(f"Patch size: {self.patch_size}x{self.patch_size}x{self.patch_size}")
        logger.info(f"Target spacing: {self.spacing_mm}mm")
        logger.info(f"Data augmentation: {self.augmentation_enabled}")
        logger.info(f"Quality check: {self.quality_check_enabled}")

        # Process annotations in parallel
        process_func = partial(
            self.process_single_annotation,
            ct_scans_dir=ct_scans_dir,
            output_dir=output_dir
        )

        # Use multiprocessing for faster processing
        num_workers = min(mp.cpu_count(), 8)  # Limit to 8 workers to avoid memory issues

        with mp.Pool(processes=num_workers) as pool:
            results = list(tqdm(
                pool.imap(process_func, [row for _, row in annotations_df.iterrows()]),
                total=len(annotations_df),
                desc="Extracting nodule blocks"
            ))

        # Log final statistics
        success_rate = self.stats['successful'] / self.stats['total_processed'] * 100

        logger.info("=" * 50)
        logger.info("PROCESSING COMPLETE")
        logger.info("=" * 50)
        logger.info(f"Total annotations: {self.stats['total_processed']}")
        logger.info(f"Successful: {self.stats['successful']} ({success_rate:.1f}%)")
        logger.info(f"Failed: {self.stats['failed']}")
        logger.info(f"Quality rejected: {self.stats['quality_rejected']}")
        logger.info(f"Augmented samples: {self.stats['augmented_samples']}")

        # Save statistics
        stats_path = os.path.join(output_dir, "preprocessing_stats.json")
        import json
        with open(stats_path, 'w') as f:
            json.dump(self.stats, f, indent=2)

        logger.info(f"Statistics saved to: {stats_path}")


def create_default_config():
    """
    Create default configuration for optimal nodule block extraction.

    Returns:
        dict: Default configuration dictionary
    """
    return {
        'patch_size': 96,          # 96x96x96 voxels - good balance between context and resolution
        'spacing_mm': 0.7,         # 0.7mm isotropic spacing - good for lung nodule detail
        'hu_range': [-1000, 400],  # Standard lung CT window
        'data_augmentation': True, # Enable augmentation for better generalization
        'quality_check': True,     # Enable quality checks to filter bad patches
    }


def main():
    """Main preprocessing function."""
    parser = argparse.ArgumentParser(
        description="Optimized LUNA25 nodule blocks preprocessing"
    )
    parser.add_argument(
        '--annotations_path',
        type=str,
        required=True,
        help='Path to annotations CSV file'
    )
    parser.add_argument(
        '--ct_scans_dir',
        type=str,
        required=True,
        help='Directory containing CT scan files'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Output directory for nodule blocks'
    )
    parser.add_argument(
        '--patch_size',
        type=int,
        default=96,
        help='Size of nodule blocks (default: 96)'
    )
    parser.add_argument(
        '--spacing_mm',
        type=float,
        default=0.7,
        help='Target voxel spacing in mm (default: 0.7)'
    )
    parser.add_argument(
        '--hu_range',
        type=int,
        nargs=2,
        default=[-1000, 400],
        help='HU value range for normalization (default: [-1000, 400])'
    )
    parser.add_argument(
        '--data_augmentation',
        action='store_true',
        help='Enable data augmentation'
    )
    parser.add_argument(
        '--quality_check',
        action='store_true',
        help='Enable quality checks (default: enabled)'
    )
    parser.add_argument(
        '--no_quality_check',
        action='store_false',
        dest='quality_check',
        help='Disable quality checks'
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=None,
        help='Number of worker processes (default: CPU count)'
    )

    args = parser.parse_args()

    # Validate inputs
    if not os.path.exists(args.annotations_path):
        logger.error(f"Annotations file not found: {args.annotations_path}")
        sys.exit(1)

    if not os.path.exists(args.ct_scans_dir):
        logger.error(f"CT scans directory not found: {args.ct_scans_dir}")
        sys.exit(1)

    # Create configuration
    config = create_default_config()
    config.update({
        'patch_size': args.patch_size,
        'spacing_mm': args.spacing_mm,
        'hu_range': tuple(args.hu_range),
        'data_augmentation': args.data_augmentation,
        'quality_check': args.quality_check,
    })

    # Load annotations
    logger.info(f"Loading annotations from: {args.annotations_path}")
    try:
        annotations_df = pd.read_csv(args.annotations_path)
        logger.info(f"Loaded {len(annotations_df)} annotations")

        # Check required columns
        required_columns = ['AnnotationID', 'patient_id', 'coordX', 'coordY', 'coordZ']
        missing_columns = [col for col in required_columns if col not in annotations_df.columns]
        if missing_columns:
            logger.error(f"Missing required columns: {missing_columns}")
            sys.exit(1)

    except Exception as e:
        logger.error(f"Failed to load annotations: {e}")
        sys.exit(1)

    # Create extractor and process
    extractor = NoduleBlockExtractor(config)
    extractor.process_annotations(annotations_df, args.ct_scans_dir, args.output_dir)

    logger.info("Preprocessing completed successfully!")


if __name__ == "__main__":
    main()