# Image Pipeline

Batch and notebook pipeline for processing `.czi` and `.tif` images 
of TL and GFP channels with automatic scalebars and QC outputs.

## Features
- Handles Zeiss `.czi` and TIFF input
- Saves:
  - Raw 12-bit images (unaltered)
  - 12-bit visualization with scalebars
  - 8-bit QC outputs (percentile stretch, CLAHE, gamma options)
- Command-line batch mode
- Notebook mode for interactive testing

## Repository Layout
```
01.Script/       - Python scripts and notebooks
02.Raw/          - Input images (not pushed to repo)
03.Processed/    - Output results (not pushed to repo)
env/             - Conda environment file
examples/        - Tiny sample images
```

## Installation
```bash
conda env create -f env/environment.yml
conda activate image_pipeline
```

## Usage
### Batch processing
```bash
python 01.Script/batch_tl_gfp_pipeline.py INPUT_DIR OUTPUT_DIR PIXEL_SIZE_UM BAR_UM
```

Example:
```bash
python 01.Script/batch_tl_gfp_pipeline.py 02.Raw 03.Processed 0.645 100
```

### Notebook
Open `01.Script/universal_tl_gfp_pipeline.ipynb` in Jupyter and run cell by cell.

## Notes
- Raw and processed data (`02.Raw`, `03.Processed`) are excluded from git.
- Example test images are in `examples/`.
