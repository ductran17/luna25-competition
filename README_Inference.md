# Lung Nodule Malignancy Prediction API

A FastAPI-based REST API for predicting malignancy risk of lung nodules using trained ensemble deep learning models.

## Features

- 🚀 FastAPI-based REST API with async support
- 🏥 Medical imaging support (CT scans in .mha, .nii, .tiff formats)
- 🤖 Ensemble deep learning model (2D + 3D CNN)
- 🐳 Docker containerization with GPU support
- 📚 Interactive API documentation (Swagger/ReDoc)
- 🔍 Health check endpoints
- 📊 Malignancy probability predictions (0-1 scale)

## Quick Start

### Using Docker (Recommended)

1. **Make the run script executable (Linux/macOS):**
   ```bash
   chmod +x run_docker_api.sh
   ```

2. **Run the API:**
   ```bash
   ./run_docker_api.sh
   ```

3. **Access the API:**
   - API: http://localhost:8000
   - Documentation: http://localhost:8000/docs
   - Health Check: http://localhost:8000/health

### Using Docker Compose

```bash
docker-compose up -d
```

### Running Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the API:**
   ```bash
   python inference_api.py
   ```

## API Usage

### Making a Prediction

### Using cURL

```bash
curl -X POST http://localhost:8000/api/v1/predict/lesion \    
-H "Content-Type: multipart/form-data" \    
-F "file=@1.3.6.1.4.1.14519.5.2.1.7009.9004.302654768337221344067573753621.mha" \    
-F "seriesInstanceUID=1.3.6.1.4.1.14519.5.2.1.7009.9004.302654768337221344067573753621" \ 
-F "lesionID=1" \
-F "coordX=-112.11" \
-F "coordY=4.7" \
-F "coordZ=-159.92" \
-F "patientID=212849" \
-F "syDate=20000102" \
-F "ageAtStudyDate=72" \
-F "gender=Female"
```

## Model Information

The API uses an ensemble model trained on lung nodule data:
- **Model Type**: Multi-slice ensemble with early fusion
- **Architecture**: Combines 2D ResNet and 3D I3D features
- **Input**: 64×64×64 voxels patches around nodule coordinates
- **Output**: Malignancy probability (0-1)

## Health Check

```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "success",
  "data": {
    "seriesInstanceUID": "1.2.840.113654.2.55.323804676332963457174235140303454945005",
    "lesionID": 1,
    "probability": 0.985,
    "predictionLabel": 1,
    "processingTimeMs": 150
  }
}
```

## Error Handling

- **400**: Invalid input format or missing fields
- **500**: Model inference error
- **503**: Model not loaded

## Security Notes

- No authentication implemented (add for production)
- Temporary files are automatically cleaned up
- No persistent patient data storage

## Troubleshooting

1. **Model not found**: Ensure model path is correct and contains `best_metric_model.pth`
2. **CUDA errors**: Check GPU availability or run without GPU
3. **Memory issues**: Reduce batch size or use CPU inference

## License

Please refer to the main project license.