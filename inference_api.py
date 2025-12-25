"""
FastAPI-based lung nodule malignancy prediction API

This API provides endpoints for predicting malignancy risk of lung nodules
using trained ensemble models.

Usage:
    uvicorn inference_api:app --host 0.0.0.0 --port 8000
"""
from typing import Dict, List, Optional, Union
from pathlib import Path
import json
import base64
import io
import logging
import traceback
from datetime import datetime

import numpy as np
import SimpleITK
import torch
import torch.nn as nn
from pydantic import BaseModel, Field, field_validator
from fastapi import FastAPI, HTTPException, File, UploadFile, BackgroundTasks, status, Form
from contextlib import asynccontextmanager
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Import existing modules
import dataloader
from models.model_ensemble import create_ensemble_model

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s][%(asctime)s] %(message)s",
    datefmt="%I:%M:%S",
)
logger = logging.getLogger(__name__)

# Global variables for model
model_processor = None
model_info = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    # Startup: Initialize the API
    logger.info("Starting Lung Nodule Malignancy Prediction API")
    logger.info("Model will be loaded when first request is made")

    yield

    # Shutdown: Cleanup if needed
    logger.info("Application shutting down")

# Initialize FastAPI app
app = FastAPI(
    title="Lung Nodule Malignancy Prediction API",
    description="API for predicting malignancy risk of lung nodules using ensemble deep learning models",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class NodulePoint(BaseModel):
    name: str = Field(..., description="Unique identifier for the nodule")
    point: List[float] = Field(..., description="3D coordinates [x, y, z] of the nodule center")

    @field_validator('point')
    @classmethod
    def validate_point(cls, v):
        if len(v) != 3:
            raise ValueError('Point must have exactly 3 coordinates [x, y, z]')
        return v

class ClinicalInformation(BaseModel):
    age: Optional[int] = Field(None, description="Patient age in years")
    gender: Optional[str] = Field(None, description="Patient gender (M/F)")

    @field_validator('gender')
    @classmethod
    def validate_gender(cls, v):
        if v and v.upper() not in ['M', 'F']:
            raise ValueError('Gender must be either M or F')
        return v.upper() if v else v

class PredictionRequest(BaseModel):
    nodule_locations: Dict[str, List[NodulePoint]] = Field(
        ...,
        description="Dictionary containing nodule locations with 'points' key"
    )
    clinical_information: ClinicalInformation = Field(
        ...,
        description="Clinical information about the patient"
    )
    model_path: Optional[str] = Field(
        "./results",
        description="Path to the trained model directory"
    )

class NodulePrediction(BaseModel):
    name: str
    point: List[float]
    probability: float = Field(..., ge=0.0, le=1.0, description="Malignancy probability (0-1)")

class PredictionResponse(BaseModel):
    name: str
    type: str
    points: List[NodulePrediction]
    version: Dict[str, int]
    model_info: Dict[str, str]
    timestamp: str

# New models for single nodule prediction
class SingleNodulePredictionData(BaseModel):
    seriesInstanceUID: str = Field(..., description="Series Instance UID")
    lesionID: int = Field(..., description="Lesion ID")
    probability: float = Field(..., ge=0.0, le=1.0, description="Malignancy probability (0-1)")
    predictionLabel: int = Field(..., ge=0, le=1, description="Binary prediction label (0 or 1)")
    processingTimeMs: int = Field(..., description="Processing time in milliseconds")

class SingleNodulePredictionResponse(BaseModel):
    status: str = Field(..., description="Request status")
    data: SingleNodulePredictionData = Field(..., description="Prediction result data")

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_info: Dict[str, Union[str, bool]]
    timestamp: str

class ModelLoadRequest(BaseModel):
    model_path: str = Field(..., description="Path to the trained model directory")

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
            logger.info(f"Initializing ensemble deep learning system")
            logger.info(f"Loading model from: {model_path}")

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
                        logger.info(f"Loaded model config: {self.ENSEMBLE_TYPE} ensemble with {self.FUSION_STRATEGY} fusion")
                else:
                    # Use default config
                    self._set_default_config()
            except Exception as e:
                if not self.suppress_logs:
                    logger.warning(f"Could not load config file: {e}. Using defaults.")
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
                logger.info("Model weights loaded successfully")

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
            logger.info(f"Processing {len(self.coords)} nodule(s) with ensemble model")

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


def transform(input_image, point):
    """Transform point coordinates from image space to physical space."""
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
    """Convert SimpleITK image to numpy image with metadata."""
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


def load_model(model_path: str):
    """Load the ensemble model."""
    global model_processor, model_info

    try:
        # Validate model path
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model path does not exist: {model_path}")

        # Check for required model files
        model_file = Path(model_path) / "best_metric_model.pth"
        if not model_file.exists():
            raise FileNotFoundError(f"Model weights not found: {model_file}")

        # Load model
        model_processor = EnsembleMalignancyProcessor(
            model_path=model_path,
            mode="ensemble",
            suppress_logs=False
        )

        # Store model info
        model_info = {
            "model_path": model_path,
            "model_type": getattr(model_processor, 'ENSEMBLE_TYPE', 'unknown'),
            "fusion_strategy": getattr(model_processor, 'FUSION_STRATEGY', 'unknown'),
            "device": str(model_processor.device),
            "loaded_at": datetime.now().isoformat()
        }

        logger.info(f"Model loaded successfully from {model_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        model_processor = None
        model_info = {}
        return False


def auto_load_default_model():
    """Auto-load default model if not already loaded."""
    global model_processor
    if model_processor is None:
        default_model_path = "./results/ensemble-multi_slice-early--e100-bs32-lr0.0001-20251117"
        if Path(default_model_path).exists():
            logger.info(f"Auto-loading default model from: {default_model_path}")
            load_model(default_model_path)
        else:
            logger.warning(f"Default model path not found: {default_model_path}")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health status and model loading."""
    # Try to auto-load default model if not loaded
    auto_load_default_model()

    return HealthResponse(
        status="healthy",
        model_loaded=model_processor is not None,
        model_info=model_info if model_info else {"loaded": False},
        timestamp=datetime.now().isoformat()
    )


@app.post("/load_model")
async def load_model_endpoint(request: ModelLoadRequest):
    """Load a specific model."""
    success = load_model(request.model_path)

    if success:
        return {
            "status": "success",
            "message": f"Model loaded successfully from {request.model_path}",
            "model_info": model_info
        }
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to load model from {request.model_path}"
        )


@app.post("/api/v1/predict/lesion", response_model=SingleNodulePredictionResponse)
async def predict_single_nodule(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="CT image file (.mha, .nii, .nii.gz, .tif, .tiff)"),
    seriesInstanceUID: str = Form(..., description="Series Instance UID"),
    lesionID: int = Form(..., description="Lesion ID"),
    coordX: float = Form(..., description="X coordinate of nodule center"),
    coordY: float = Form(..., description="Y coordinate of nodule center"),
    coordZ: float = Form(..., description="Z coordinate of nodule center"),
    patientID: Optional[str] = Form(None, description="Patient ID"),
    studyDate: Optional[str] = Form(None, description="Study date"),
    ageAtStudyDate: Optional[int] = Form(None, description="Age at study date"),
    gender: Optional[str] = Form(None, description="Gender (Male/Female)"),
    model_path: Optional[str] = Form(None, description="Optional model path override")
):
    """
    Predict malignancy risk for a single lung nodule using individual form fields.

    This endpoint accepts a single nodule prediction request with coordinates and metadata
    as individual form fields rather than JSON strings.
    """
    global model_processor
    import time

    # Start timing
    start_time = time.time()

    # Check if model is loaded
    if model_processor is None:
        if model_path:
            # Try to load specified model
            if not load_model(model_path):
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Model not loaded and failed to load specified model"
                )
        else:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No model loaded. Please load a model first using /load_model endpoint"
            )

    # Override model if path is provided
    if model_path and model_path != model_info.get("model_path"):
        if not load_model(model_path):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to load model from {model_path}"
            )

    try:
        # Read CT image
        image_bytes = await file.read()

        # Check file extension
        filename = file.filename.lower()
        if not any(filename.endswith(ext) for ext in ['.mha', '.nii', '.nii.gz', '.tif', '.tiff']):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unsupported file format. Please use .mha, .nii, .nii.gz, .tif, or .tiff"
            )

        # Create temporary file for image
        temp_file = Path(f"/tmp/temp_{file.filename}")
        with open(temp_file, "wb") as f:
            f.write(image_bytes)

        # Read image with SimpleITK
        try:
            image = SimpleITK.ReadImage(str(temp_file))
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to read CT image: {str(e)}"
            )
        finally:
            # Schedule cleanup
            background_tasks.add_task(temp_file.unlink, missing_ok=True)

        # Create nodule coordinate array
        coord = np.array([coordX, coordY, coordZ])

        # Convert to image coordinate format [z, y, x]
        coord_image = np.flip(coord)  # [z, y, x] format

        # Run prediction
        numpyImage, header = itk_image_to_numpy_image(image)
        model_processor.define_inputs(numpyImage, header, np.array([coord_image]))

        malignancy_risks, logits = model_processor.predict()
        malignancy_risks = np.array(malignancy_risks).reshape(-1)

        # Get the probability for the single nodule
        probability = float(malignancy_risks[0])

        # Convert to binary prediction (threshold at 0.5)
        prediction_label = 1 if probability >= 0.5 else 0

        # Calculate processing time
        processing_time_ms = int((time.time() - start_time) * 1000)

        # Prepare response
        prediction_data = SingleNodulePredictionData(
            seriesInstanceUID=seriesInstanceUID,
            lesionID=lesionID,
            probability=probability,
            predictionLabel=prediction_label,
            processingTimeMs=processing_time_ms
        )

        response = SingleNodulePredictionResponse(
            status="success",
            data=prediction_data
        )

        logger.info(f"Successfully processed nodule {lesionID} with probability {probability:.3f}")
        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error during prediction: {str(e)}"
        )


@app.post("/predict", response_model=PredictionResponse)
async def predict_malignancy(
    background_tasks: BackgroundTasks,
    ct_image: UploadFile = File(..., description="CT image file (.mha, .nii, .nii.gz, .tif, .tiff)"),
    nodule_locations_json: str = Form(..., description="JSON string containing nodule locations"),
    clinical_info_json: str = Form(..., description="JSON string containing clinical information"),
    model_path: Optional[str] = Form(None, description="Optional model path override")
):
    """
    Predict malignancy risk for lung nodules.

    Args:
        ct_image: CT image file
        nodule_locations_json: JSON string with nodule locations format:
            {"name": "Points of interest", "type": "Multiple points", "points": [{"name": "nodule1", "point": [x, y, z]}, ...]}
        clinical_info_json: JSON string with clinical information format:
            {"Age": 65, "Gender": "M"}
        model_path: Optional path to override the loaded model

    Returns:
        PredictionResponse with malignancy probabilities for each nodule
    """
    global model_processor

    # Check if model is loaded
    if model_processor is None:
        if model_path:
            # Try to load specified model
            if not load_model(model_path):
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Model not loaded and failed to load specified model"
                )
        else:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No model loaded. Please load a model first using /load_model endpoint"
            )

    # Override model if path is provided
    if model_path and model_path != model_info.get("model_path"):
        if not load_model(model_path):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to load model from {model_path}"
            )

    try:
        # Parse JSON inputs
        nodule_locations = json.loads(nodule_locations_json)
        clinical_information = json.loads(clinical_info_json)

        # Validate required fields
        if "points" not in nodule_locations:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="nodule_locations must contain 'points' field"
            )

        # Read CT image
        image_bytes = await ct_image.read()

        # Check file extension
        filename = ct_image.filename.lower()
        if not any(filename.endswith(ext) for ext in ['.mha', '.nii', '.nii.gz', '.tif', '.tiff']):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unsupported file format. Please use .mha, .nii, .nii.gz, .tif, or .tiff"
            )

        # Create temporary file for image
        temp_file = Path(f"/tmp/temp_{ct_image.filename}")
        with open(temp_file, "wb") as f:
            f.write(image_bytes)

        # Read image with SimpleITK
        try:
            image = SimpleITK.ReadImage(str(temp_file))
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to read CT image: {str(e)}"
            )
        finally:
            # Schedule cleanup
            background_tasks.add_task(temp_file.unlink, missing_ok=True)

        # Extract nodule coordinates
        nodule_points = nodule_locations["points"]
        annotationIDs = [p["name"] for p in nodule_points]
        coords = np.array([p["point"] for p in nodule_points])
        coords = np.flip(coords, axis=1)  # reverse to [z, y, x] format

        # Run prediction
        numpyImage, header = itk_image_to_numpy_image(image)
        model_processor.define_inputs(numpyImage, header, coords)

        malignancy_risks, logits = model_processor.predict()
        malignancy_risks = np.array(malignancy_risks).reshape(-1)

        # Prepare response
        predictions = []
        coords = np.flip(coords, axis=1)  # Flip back to [x, y, z] format

        for i in range(len(annotationIDs)):
            predictions.append(
                NodulePrediction(
                    name=annotationIDs[i],
                    point=coords[i].tolist(),
                    probability=float(malignancy_risks[i])
                )
            )

        response = PredictionResponse(
            name="Points of interest",
            type="Multiple points",
            points=predictions,
            version={"major": 1, "minor": 0},
            model_info=model_info,
            timestamp=datetime.now().isoformat()
        )

        logger.info(f"Successfully processed {len(annotationIDs)} nodules")
        return response

    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON format: {str(e)}"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error during prediction: {str(e)}"
        )


@app.post("/predict_json", response_model=PredictionResponse)
async def predict_malignancy_json(request: PredictionRequest):
    """
    Alternative endpoint that accepts JSON for nodule locations and clinical info.
    Still requires CT image to be uploaded separately.

    Note: This is a convenience endpoint. The main prediction still requires
    the CT image to be uploaded via the /predict endpoint.
    """
    # This endpoint stores the prediction request data temporarily
    # In a production system, you'd want to use a proper session management
    return {
        "status": "request_received",
        "message": "Please upload CT image using /predict endpoint with the same parameters",
        "request_data": request.dict(exclude_unset=True)
    }


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Lung Nodule Malignancy Prediction API",
        "version": "1.0.0",
        "description": "API for predicting malignancy risk of lung nodules using ensemble deep learning models",
        "endpoints": {
            "health": "/health - Check API and model status",
            "load_model": "/load_model - Load a specific model",
            "predict": "/predict - Predict malignancy (POST with JSON data and file upload)",
            "predict_lesion": "/api/v1/predict/lesion - Predict single lesion (POST with form fields)",
            "docs": "/docs - Interactive API documentation",
            "redoc": "/redoc - Alternative API documentation"
        },
        "model_loaded": model_processor is not None,
        "model_info": model_info
    }


if __name__ == "__main__":
    uvicorn.run(
        "inference_api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )