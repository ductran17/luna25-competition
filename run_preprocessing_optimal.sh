#!/bin/bash

# Optimal preprocessing script for LUNA25 nodule blocks
# This script uses the best parameters based on research and experience

echo "=== LUNA25 Optimal Nodule Blocks Preprocessing ==="
echo "Starting preprocessing with optimized parameters..."
echo

# Set paths - UPDATE THESE PATHS
ANNOTATIONS_PATH="data/annotations.csv"          # Path to your annotations CSV
CT_SCANS_DIR="data/luna16_scans"                 # Directory with CT scans (.mhd/.raw)
OUTPUT_DIR="luna25_nodule_blocks_optimized"       # Output directory

# OPTIMAL PARAMETERS BASED ON RESEARCH:
PATCH_SIZE=96                                    # 96³ voxels - good balance of context vs resolution
SPACING_MM=0.7                                   # 0.7mm isotropic - optimal for lung nodules
HU_RANGE="-1000 400"                             # Standard lung window
NUM_WORKERS=8                                    # Parallel processing

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "Configuration:"
echo "  - Patch size: ${PATCH_SIZE}³ voxels"
echo "  - Target spacing: ${SPACING_MM}mm isotropic"
echo "  - HU range: $HU_RANGE"
echo "  - Data augmentation: ENABLED"
echo "  - Quality checks: ENABLED"
echo "  - Output directory: $OUTPUT_DIR"
echo

# Run the optimized preprocessing
python preprocess_nodule_blocks_optimized.py \
    --annotations_path "$ANNOTATIONS_PATH" \
    --ct_scans_dir "$CT_SCANS_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --patch_size $PATCH_SIZE \
    --spacing_mm $SPACING_MM \
    --hu_range $HU_RANGE \
    --data_augmentation \
    --quality_check \
    --num_workers $NUM_WORKERS

echo
echo "=== Preprocessing Complete! ==="
echo "Output saved to: $OUTPUT_DIR"
echo "Check preprocessing_stats.json for detailed statistics"

# Display output statistics
if [ -f "$OUTPUT_DIR/preprocessing_stats.json" ]; then
    echo
    echo "=== Processing Statistics ==="
    python -c "
import json
with open('$OUTPUT_DIR/preprocessing_stats.json', 'r') as f:
    stats = json.load(f)
print(f'Total processed: {stats[\"total_processed\"]}')
print(f'Successful: {stats[\"successful\"]}')
print(f'Failed: {stats[\"failed\"]}')
print(f'Quality rejected: {stats[\"quality_rejected\"]}')
print(f'Augmented samples: {stats[\"augmented_samples\"]}')
success_rate = stats[\"successful\"] / stats[\"total_processed\"] * 100
print(f'Success rate: {success_rate:.1f}%')
"
fi

echo
echo "Directory structure created:"
ls -la "$OUTPUT_DIR"
echo "  Image files: $(ls -1 $OUTPUT_DIR/image/ 2>/dev/null | wc -l) files"
echo "  Metadata files: $(ls -1 $OUTPUT_DIR/metadata/ 2>/dev/null | wc -l) files"