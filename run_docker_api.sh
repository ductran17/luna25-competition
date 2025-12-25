#!/bin/bash

# Lung Nodule Malignancy Prediction API Docker Runner
# This script builds and runs the API in a Docker container

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
MODEL_PATH="${MODEL_PATH:-./results/ensemble-multi_slice-early--e100-bs32-lr0.0001-20251117}"
API_PORT="${API_PORT:-8000}"
CONTAINER_NAME="${CONTAINER_NAME:-lung-nodule-api}"

echo -e "${GREEN}Starting Lung Nodule Malignancy Prediction API Docker Setup${NC}"
echo "Model Path: ${MODEL_PATH}"
echo "API Port: ${API_PORT}"
echo "Container Name: ${CONTAINER_NAME}"
echo ""

# Check if model exists
if [ ! -d "$MODEL_PATH" ]; then
    echo -e "${RED}Error: Model path not found at ${MODEL_PATH}${NC}"
    echo "Please ensure the model is available or set MODEL_PATH environment variable"
    exit 1
fi

# Check if model file exists
if [ ! -f "$MODEL_PATH/best_metric_model.pth" ]; then
    echo -e "${RED}Error: Model weights not found at ${MODEL_PATH}/best_metric_model.pth${NC}"
    exit 1
fi

# Create necessary directories
mkdir -p temp

echo -e "${YELLOW}Building Docker image...${NC}"
docker build -t lung-nodule-api:latest .

# Stop and remove existing container
if [ "$(docker ps -aq -f name=$CONTAINER_NAME)" ]; then
    echo -e "${YELLOW}Stopping and removing existing container...${NC}"
    docker stop $CONTAINER_NAME || true
    docker rm $CONTAINER_NAME || true
fi

echo -e "${YELLOW}Starting API container...${NC}"
docker run -d \
  --name $CONTAINER_NAME \
  --gpus all \
  -p $API_PORT:8000 \
  -v $(pwd)/results:/app/results:ro \
  -v $(pwd)/temp:/app/temp \
  -e MODEL_PATH=$MODEL_PATH \
  lung-nodule-api:latest

echo -e "${GREEN}Container started!${NC}"
echo ""
echo "API will be available at: http://localhost:$API_PORT"
echo "API Documentation: http://localhost:$API_PORT/docs"
echo "Health Check: http://localhost:$API_PORT/health"
echo ""
echo "Waiting for API to be ready..."

# Wait for the container to be healthy
max_attempts=30
attempt=1
while [ $attempt -le $max_attempts ]; do
    if curl -s http://localhost:$API_PORT/health > /dev/null 2>&1; then
        echo -e "${GREEN}API is ready!${NC}"
        echo ""
        echo "You can now use the API with:"
        echo "  curl http://localhost:$API_PORT/health"
        echo ""
        echo "Or open your browser to:"
        echo "  http://localhost:$API_PORT/docs"
        break
    else
        echo -e "${YELLOW}Attempt $attempt/$max_attempts: Waiting for API to start...${NC}"
        sleep 2
        attempt=$((attempt + 1))
    fi
done

if [ $attempt -gt $max_attempts ]; then
    echo -e "${RED}Error: API failed to start within expected time${NC}"
    echo "Check logs with: docker logs $CONTAINER_NAME"
    exit 1
fi

# Show logs
echo ""
echo "Showing recent logs:"
docker logs --tail 20 $CONTAINER_NAME

