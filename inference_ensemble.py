"""
Ensemble inference script for predicting malignancy of lung nodules using trained ensemble models.
Supports multi_slice and basic ensemble models trained with train_ensemble.py

Usage:
    python inference_ensemble.py --model_path /path/to/your/ensemble/model
    python inference_ensemble.py --model_path /path/to/model --auto_detect
"""
from typing import Dict, Tuple
from pathlib import Path
import json
from glob import glob
import SimpleITK
import numpy as np
from scipy.special import logit
import joblib
import torch
import torch.nn as nn
import dataloader
from models.model_ensemble import create_ensemble_model
import logging
import argparse
import os

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s][%(asctime)s] %(message)s",
    datefmt="%I:%M:%S",
)

INPUT_PATH = Path("test/input")
OUTPUT_PATH = Path("test/output")
RESOURCE_PATH = Path("/results")

def transform(input_image, point):
    """
    Transform point coordinates from image space to physical space.

    Parameters
    ----------
    input_image: SimpleITK Image
    point: array of points

    Returns
    -------
    tNumpyOrigin
    """
    return np.array(
        list(
            reversed(
                input_image.TransformContinuousIndexToPhysicalPoint(
                    list(reversed(point))
                )
            )
        )
    )

def itk_image_to_numpy_image(input_image):
    """
    Convert SimpleITK image to numpy image with metadata.

    Parameters
    ----------
    input_image: SimpleITK image

    Returns
    -------
    numpyImage: SimpleITK image to numpy image
    header: dict containing origin, spacing and transform in numpy format
    """
    numpyImage = SimpleITK.GetArrayFromImage(input_image)
    numpyOrigin = np.array(list(reversed(input_image.GetOrigin())))
    numpySpacing = np.array(list(reversed(input_image.GetSpacing())))

    # get numpyTransform
    tNumpyOrigin = transform(input_image, np.zeros((numpyImage.ndim,)))
    tNumpyMatrixComponents = [None] * numpyImage.ndim
    for i in range(numpyImage.ndim):
        v = [0] * numpyImage.ndim
        v[i] = 1
        tNumpyMatrixComponents[i] = transform(input_image, v) - tNumpyOrigin
    numpyTransform = np.vstack(tNumpyMatrixComponents).dot(np.diag(1 / numpySpacing))

    # define necessary image metadata in header
    header = {
        "origin": numpyOrigin,
        "spacing": numpySpacing,
        "transform": numpyTransform,
    }

    return numpyImage, header


class EnsembleMalignancyProcessor:
    """
    Loads a chest CT scan, and predicts the malignancy around nodule(s) using ensemble models
    """

    def __init__(self, model_path, mode="ensemble", model_config=None, suppress_logs=False):
        """
        Initialize the ensemble processor.

        Args:
            model_path (str): Path to the trained ensemble model directory
            mode (str): Should be "ensemble" for ensemble models
            model_config (dict): Configuration for the ensemble model
            suppress_logs (bool): Whether to suppress logging messages
        """
        self.size_px = 64
        self.size_mm = 50

        self.model_path = model_path
        self.mode = mode
        self.suppress_logs = suppress_logs
        self.model_config = model_config or {}

        if not self.suppress_logs:
            logging.info(f"Initializing ensemble deep learning system")
            logging.info(f"Loading model from: {model_path}")

        # Set device
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # Load model configuration
        self._load_model_config()

        # Create and load the ensemble model
        self.model = create_ensemble_model(self)
        self.model.to(self.device)

        # Load trained weights
        self._load_model_weights()

    def _load_model_config(self):
        """Load model configuration from saved config file."""
        config_path = Path(self.model_path) / "config.npy"
        if config_path.exists():
            try:
                config_data = np.load(config_path, allow_pickle=True).item()
                if 'config' in config_data:
                    # Extract relevant config parameters
                    saved_config = config_data['config']
                    self.ENSEMBLE_TYPE = config_data.get('model_type', 'basic')
                    self.FUSION_STRATEGY = config_data.get('fusion_strategy', 'late')
                    self.NUM_CLASSES = 1
                    self.USE_ATTENTION = True
                    self.DROPOUT_RATE = 0.3

                    if self.ENSEMBLE_TYPE == 'multi_slice':
                        self.NUM_SLICES = getattr(self, 'NUM_SLICES', 3)
                        self.SLICE_SPACING = getattr(self, 'SLICE_SPACING', 16)

                    if not self.suppress_logs:
                        logging.info(f"Loaded model config: {self.ENSEMBLE_TYPE} ensemble with {self.FUSION_STRATEGY} fusion")
                else:
                    # Use default config
                    self._set_default_config()
            except Exception as e:
                if not self.suppress_logs:
                    logging.warning(f"Could not load config file: {e}. Using defaults.")
                self._set_default_config()
        else:
            self._set_default_config()

    def _set_default_config(self):
        """Set default configuration parameters."""
        self.ENSEMBLE_TYPE = 'multi_slice'  # Default to match your trained model
        self.FUSION_STRATEGY = 'early'      # Default to match your trained model
        self.NUM_CLASSES = 1
        self.USE_ATTENTION = True
        self.DROPOUT_RATE = 0.3
        self.NUM_SLICES = 3
        self.SLICE_SPACING = 16

    def _load_model_weights(self):
        """Load the trained model weights."""
        model_file = Path(self.model_path) / "best_metric_model.pth"

        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")

        try:
            checkpoint = torch.load(model_file, map_location=self.device)

            # Handle different checkpoint formats
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)

            if not self.suppress_logs:
                logging.info("Model weights loaded successfully")

            # Set model to evaluation mode
            self.model.eval()

        except Exception as e:
            raise RuntimeError(f"Failed to load model weights: {e}")

    def define_inputs(self, image, header, coords):
        """Define input data for processing."""
        self.image = image
        self.header = header
        self.coords = coords

    def extract_patch(self, coord, output_shape, mode):
        """Extract a patch from the CT image around the given coordinate."""
        patch = dataloader.extract_patch(
            CTData=self.image,
            coord=coord,
            srcVoxelOrigin=self.header["origin"],
            srcWorldMatrix=self.header["transform"],
            srcVoxelSpacing=self.header["spacing"],
            output_shape=output_shape,
            voxel_spacing=(
                self.size_mm / self.size_px,
                self.size_mm / self.size_px,
                self.size_mm / self.size_px,
            ),
            coord_space_world=True,
            mode=mode,
        )

        # ensure same datatype...
        patch = patch.astype(np.float32)

        # clip and scale...
        patch = dataloader.clip_and_scale(patch)
        return patch

    def predict(self):
        """
        Run ensemble prediction on defined inputs.

        Returns:
            tuple: (probabilities, logits)
        """
        if not self.suppress_logs:
            logging.info(f"Processing {len(self.coords)} nodule(s) with ensemble model")

        # Prepare inputs for both 2D and 3D processing
        patches_2d = []
        patches_3d = []

        for _coord in self.coords:
            # Extract 2D patch (single slice)
            output_shape_2d = [1, self.size_px, self.size_px]
            patch_2d = self.extract_patch(_coord, output_shape_2d, mode="2D")
            patches_2d.append(patch_2d)

            # Extract 3D patch (volume)
            output_shape_3d = [self.size_px, self.size_px, self.size_px]
            patch_3d = self.extract_patch(_coord, output_shape_3d, mode="3D")
            patches_3d.append(patch_3d)

        # Convert to tensors
        patches_2d = np.array(patches_2d)  # (num_nodules, 3, 1, 64, 64)
        patches_3d = np.array(patches_3d)  # (num_nodules, 1, 64, 64, 64)

        # Convert to torch tensors
        patches_2d = torch.from_numpy(patches_2d).float().to(self.device)
        patches_3d = torch.from_numpy(patches_3d).float().to(self.device)

        # Run inference
        with torch.no_grad():
            logits = self.model(patches_2d, patches_3d)
            logits = logits.cpu().numpy()

        # Convert to probabilities
        probabilities = torch.sigmoid(torch.from_numpy(logits)).numpy()

        return probabilities, logits


class EnsembleNoduleProcessor:
    """Main processor for ensemble nodule malignancy prediction."""

    def __init__(self, ct_image_file, nodule_locations, clinical_information, model_path, mode="ensemble"):
        """
        Parameters
        ----------
        ct_image_file: Path to the CT image file
        nodule_locations: Dictionary containing nodule coordinates and annotationIDs
        clinical_information: Dictionary containing clinical information (Age and Gender)
        model_path: Path to the trained ensemble model
        mode: Should be "ensemble" for ensemble models
        """
        self._image_file = ct_image_file
        self.nodule_locations = nodule_locations
        self.clinical_information = clinical_information
        self.mode = mode
        self.model_path = model_path

        self.processor = EnsembleMalignancyProcessor(
            model_path=model_path,
            mode=mode,
            suppress_logs=False
        )

    def predict(self, input_image: SimpleITK.Image, coords: np.array) -> Dict:
        """
        Predict malignancy risk for the given nodules.

        Parameters
        ----------
        input_image: SimpleITK Image
        coords: numpy array with list of nodule coordinates

        Returns
        -------
        malignancy risk of the nodules
        """
        numpyImage, header = itk_image_to_numpy_image(input_image)
        self.processor.define_inputs(numpyImage, header, coords)

        malignancy_risks, logits = self.processor.predict()
        malignancy_risks = np.array(malignancy_risks).reshape(-1)

        return list(malignancy_risks)

    def load_inputs(self):
        """Load input image and nodule coordinates."""
        print(f"Reading {self._image_file}")
        image = SimpleITK.ReadImage(str(self._image_file))

        self.annotationIDs = [p["name"] for p in self.nodule_locations["points"]]
        self.coords = np.array([p["point"] for p in self.nodule_locations["points"]])
        self.coords = np.flip(self.coords, axis=1)  # reverse to [z, y, x] format

        return image, self.coords, self.annotationIDs

    def process(self):
        """
        Load CT scan(s) and nodule coordinates, predict malignancy risk and write the outputs
        Returns
        -------
        None
        """
        image, coords, annotationIDs = self.load_inputs()
        output = self.predict(image, coords)

        assert len(output) == len(annotationIDs), "Number of outputs should match number of inputs"
        results = {
            "name": "Points of interest",
            "type": "Multiple points",
            "points": [],
            "version": {
                "major": 1,
                "minor": 0
            }
        }

        # Populate the "points" section dynamically
        coords = np.flip(coords, axis=1)
        for i in range(len(annotationIDs)):
            results["points"].append(
                    {
                    "name": annotationIDs[i],
                    "point": coords[i].tolist(),
                    "probability": float(output[i])
                    }
                )
        return results


def find_latest_model(base_path="/home/ubuntu/training/luna25-baseline-public/results"):
    """Find the latest trained ensemble model."""
    base_path = Path(base_path)

    # Look for ensemble model directories
    ensemble_dirs = [d for d in base_path.iterdir() if d.is_dir() and "ensemble" in d.name]

    if not ensemble_dirs:
        raise FileNotFoundError(f"No ensemble model directories found in {base_path}")

    # Sort by modification time (most recent first)
    latest_dir = max(ensemble_dirs, key=lambda x: x.stat().st_mtime)

    return str(latest_dir)


def run_ensemble(model_path):
    """Run ensemble inference with the specified model path."""
    # Validate model path
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    # Check for required model files
    model_file = Path(model_path) / "best_metric_model.pth"
    if not model_file.exists():
        raise FileNotFoundError(f"Model weights not found: {model_file}")

    # Read the inputs
    input_nodule_locations = load_json_file(
        location=INPUT_PATH / "nodule-locations.json",
    )
    input_clinical_information = load_json_file(
        location=INPUT_PATH / "clinical-information-lung-ct.json",
    )
    input_chest_ct = load_image_path(
        location=INPUT_PATH / "images/chest-ct",
    )

    # Validate access to GPU
    _show_torch_cuda_info()

    # Run the ensemble algorithm
    processor = EnsembleNoduleProcessor(
        ct_image_file=input_chest_ct,
        nodule_locations=input_nodule_locations,
        clinical_information=input_clinical_information,
        model_path=model_path,
        mode="ensemble"
    )
    malignancy_risks = processor.process()

    # Save the output
    write_json_file(
        location=OUTPUT_PATH / "lung-nodule-malginancy-likelihoods.json",
        content=malignancy_risks,
    )
    print(f"Completed writing output to {OUTPUT_PATH}")
    print(f"Output: {malignancy_risks}")
    return 0


def load_json_file(*, location):
    """Reads a json file."""
    with open(location, "r") as f:
        return json.loads(f.read())


def write_json_file(*, location, content):
    """Writes a json file."""
    with open(location, "w") as f:
        f.write(json.dumps(content, indent=4))


def load_image_path(*, location):
    """Use SimpleITK to read a file."""
    input_files = (
        glob(str(location / "*.tif"))
        + glob(str(location / "*.tiff"))
        + glob(str(location / "*.mha"))
    )

    assert (
                len(input_files) == 1
            ), "Please upload only one .mha file per job for grand-challenge.org"

    result = input_files[0]
    return result


def _show_torch_cuda_info():
    """Display Torch CUDA information."""
    import torch

    print("=+=" * 10)
    print("Collecting Torch CUDA information")
    print(f"Torch version: {torch.version.cuda}")
    print(f"Torch CUDA is available: {(available := torch.cuda.is_available())}")
    if available:
        print(f"\tnumber of devices: {torch.cuda.device_count()}")
        print(f"\tcurrent device: { (current_device := torch.cuda.current_device())}")
        print(f"\tproperties: {torch.cuda.get_device_properties(current_device)}")
    print("=+=" * 10)


def main():
    """Main function with command line argument parsing."""
    parser = argparse.ArgumentParser(
        description="Ensemble inference for lung nodule malignancy prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use specific model
  python inference_ensemble.py --model_path /path/to/ensemble/model

  # Auto-detect latest model
  python inference_ensemble.py --auto_detect

  # Use your specific trained model
  python inference_ensemble.py --model_path /home/ubuntu/training/luna25-baseline-public/results/ensemble-multi_slice-early--e30-bs32-lr0.0001-20251117
        """
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--model_path",
        type=str,
        help="Path to the trained ensemble model directory"
    )
    group.add_argument(
        "--auto_detect",
        action="store_true",
        help="Automatically find the latest ensemble model"
    )

    args = parser.parse_args()

    if args.auto_detect:
        try:
            model_path = find_latest_model()
            print(f"Auto-detected latest model: {model_path}")
        except FileNotFoundError as e:
            print(f"Error: {e}")
            return 1
    else:
        model_path = args.model_path

    print("Running ensemble inference with model:")
    print(f"  {model_path}")

    try:
        return run_ensemble(model_path=model_path)
    except Exception as e:
        print(f"Error during inference: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())