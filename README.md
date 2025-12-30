# Environment Setup & Training Guide for chlMask+YOLOv8 Chloroplast Segmentation
This document provides a comprehensive, step-by-step guide for setting up the Linux/WSL environment (exclusively) required to run the **chlMask+YOLOv8** chloroplast segmentation model. It covers Conda environment creation, CUDA 12.6-compatible dependency installation, chlMask backbone configuration, dataset preparation (with the specified config), and model training.

## 1. Prerequisites
Ensure the following requirements are met before starting the setup process:
- **Operating System**: Linux (Ubuntu 20.04/22.04 recommended). For Windows users, first deploy **Windows Subsystem for Linux (WSL)** (run PowerShell as Administrator):
  ```bash
  # Enable WSL and install the default Ubuntu distribution
  wsl --install
  # Restart your computer, then launch Ubuntu from the Start Menu to complete the initial setup
  ```
- **CUDA 12.6**: Verify CUDA 12.6 is installed on your Linux/WSL system with the command below. If not, follow the [NVIDIA CUDA 12.6 Installation Guide](https://developer.nvidia.com/cuda-12.6.0-download-archive) for Linux.
  ```bash
  nvcc --version
  ```
- **Conda**: Anaconda or Miniconda must be pre-installed. Download from the [official Anaconda website](https://www.anaconda.com/download/success).

## 2. Create & Activate Conda Environment
Create a dedicated Conda environment with Python 3.10 (mandatory for dependency compatibility with chlMask and YOLOv8) and activate it:
```bash
# Create an environment named "chlmask-yolo" with Python 3.10
conda create -n chlmask-yolo python=3.10 -y

# Activate the environment (critical for all subsequent operations)
conda activate chlmask-yolo
```

## 3. Install Core Dependencies
### 3.1 Install PyTorch (CUDA 12.6 Optimized)
Install PyTorch 2.6.0 and its companion libraries (torchvision, torchaudio) that are fully compatible with CUDA 12.6:
```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126
```

### 3.2 Install YOLOv8 & Replace with chlMask Modules
Install the official Ultralytics YOLOv8 package, then replace its default neural network (nn) modules with the custom chlMask modules to enable the chlMask backbone:
```bash
# Install the official Ultralytics YOLOv8 library
pip install ultralytics

# Replace YOLOv8's default nn modules with custom chlMask modules
# Note: Ensure your custom chlMask files (e.g., chlMask.py, vmamba.py) are ready
# 1. Locate the YOLOv8 nn directory (example path; adjust based on your installation)
#    export YOLO_NN_PATH=$(python -c "import ultralytics; print(ultralytics.__path__[0])")/nn
# 2. Overwrite the default nn directory with your chlMask-enabled nn files
#    cp -r /path/to/your/custom/chlMask-nn/* $YOLO_NN_PATH/
```

### 3.3 Install Causal Conv1D & Mamba SSM (CUDA 12.6 Compatible)
Download and install pre-built wheel packages for `causal_conv1d` and `mamba_ssm` (optimized for Python 3.10, Linux x86_64, CUDA 12.6, and PyTorch 2.6.0)—these are core dependencies for chlMask:
```bash
# Step 1: Download causal_conv1d v1.5.1 wheel
wget https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.1/causal_conv1d-1.5.1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# Step 2: Download mamba_ssm v2.2.5 wheel
wget https://github.com/state-spaces/mamba/releases/download/v2.2.5/mamba_ssm-2.2.5+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# Step 3: Install the downloaded wheel files
pip install causal_conv1d-1.5.1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install mamba_ssm-2.2.5+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```

## 4. chlMask Backbone Configuration
To ensure chlMask works seamlessly with YOLOv8, configure the backbone files correctly by following these steps:
1. Place all custom chlMask backbone files (e.g., `chlMask.py`, `vmamba.py`) in the YOLOv8 backbone directory:
   - Default path: `<ultralytics-install-path>/ultralytics/nn/backbone/`
   - You can locate the path via the command:
     ```bash
     python -c "import ultralytics; print(f'YOLOv8 Backbone Path: {ultralytics.__path__[0]}/nn/backbone/')"
     ```
2. Verify that the chlMask backbone is referenced correctly in your YOLOv8 configuration file (e.g., `yolov8-seg-chlmask.yaml`).

## 5. Dataset Preparation
### 5.1 Dataset Configuration File
Use the following YAML configuration (save as `chloroplast_dataset.yaml`)—it is tailored for single-class (chloroplast) segmentation with the specified image and mask formats:
```yaml
# Chloroplast Dataset Configuration for chlMask+YOLOv8
nc: 1  # Number of classes (only chloroplast)
names: ["chloroplast"]  # Class name

# Training and validation image paths
train: dataset/chloroplast/rice/train/image
val: dataset/chloroplast/rice/test/image

# Supported image and mask formats
img_formats: [jpg, jpeg, png, bmp]
mask_formats: [txt]  # Segmentation masks stored in TXT format
```

### 5.2 Dataset Directory Structure
Organize your chloroplast dataset to match the paths in the configuration file (this ensures YOLOv8 can load images and masks correctly):
```
dataset/
└── chloroplast/
    └── rice/
        ├── train/
        │   └── image/  # Contains training images (jpg/jpeg/png/bmp)
        │   └── [mask directory]  # Contains corresponding TXT masks (matching image filenames)
        └── test/
            └── image/  # Contains validation images (jpg/jpeg/png/bmp)
            └── [mask directory]  # Contains corresponding TXT masks (matching image filenames)
```
> Note: Ensure TXT masks are formatted correctly (e.g., polygon coordinates or pixel-wise segmentation labels) to be compatible with YOLOv8.

## 6. Verify Installation
Run the following commands to confirm all dependencies and chlMask-related libraries are installed and functional (no errors indicate successful setup):
```bash
# Verify PyTorch and CUDA availability (critical for GPU acceleration)
python -c "import torch; print(f'PyTorch Version: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"

# Verify Causal Conv1D and Mamba SSM (core chlMask dependencies)
python -c "import causal_conv1d; import mamba_ssm; print('Causal Conv1D & Mamba SSM Installed Successfully')"

# Verify YOLOv8 and chlMask integration (no import errors = success)
python -c "import ultralytics; from ultralytics.nn.backbone import chlMask; print('chlMask+YOLOv8 Integrated Successfully')"
```
- **Expected Outcome**: All commands execute without errors, and `CUDA Available: True` is displayed (confirming proper CUDA 12.6 integration).

## 7. Model Training Command
Launch the chlMask+YOLOv8 chloroplast segmentation training with the following command. Adjust GPU IDs and parameters based on your hardware capabilities:
```bash
# Train chlMask+YOLOv8 chloroplast segmentation model
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_NVML_BASED_CUDA_CHECK=1 CUDA_VISIBLE_DEVICES=0,1,2,3 \
yolo segment train \
model=yolov8-seg-chlmask.yaml \
data=chloroplast_dataset.yaml \
epochs=200 \
batch=2 \
device=0 \
single_cls=True
```

### Key Parameter Explanations
| Parameter                | Description                                                                 |
|--------------------------|-----------------------------------------------------------------------------|
| `CUDA_VISIBLE_DEVICES`   | Specifies GPU IDs to use (e.g., `0,1,2,3` for 4 GPUs; adjust as needed)      |
| `model`                  | Path to your chlMask-enabled YOLOv8 configuration file                      |
| `data`                   | Path to the `chloroplast_dataset.yaml` dataset configuration file           |
| `epochs=200`             | Total number of training epochs (adjust based on your training needs)       |
| `batch=2`                | Batch size per GPU (reduce if you encounter GPU memory overflow errors)     |
| `device=0`               | Primary GPU for training (matches the first GPU in `CUDA_VISIBLE_DEVICES`)  |
| `single_cls=True`        | Enables single-class segmentation (required for chloroplast-only training)  |

## 8. Important Notes
1.  **Permission Issues**: If you encounter `Permission denied` errors during `pip install`, append the `--user` flag to the command (e.g., `pip install --user ultralytics`).
2.  **WSL-Specific Setup**: For WSL users, follow the [NVIDIA WSL User Guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) to ensure CUDA 12.6 works properly with your GPU.
3.  **Wheel Compatibility**: The `causal_conv1d` and `mamba_ssm` wheels provided are only compatible with:
    - Python 3.10
    - Linux x86_64 architecture
    - CUDA 12.6
    - PyTorch 2.6.0
4.  **Disk Space Cleanup**: After successful installation, delete the downloaded `.whl` files to free up disk space:
    ```bash
    rm causal_conv1d-1.5.1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
    rm mamba_ssm-2.2.5+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
    ```
5.  **Mask Format Compatibility**: Ensure your TXT masks are formatted correctly for YOLOv8 segmentation. If you encounter mask loading errors, refer to the [YOLOv8 Segmentation Dataset Guide](https://docs.ultralytics.com/tasks/segment/#dataset-format).