# DrishtiAI2 👁️✨

DrishtiAI2 is the next-generation iteration of the VisionClearAI (DrishtiAI) project. It is a comprehensive computer vision pipeline designed for real-time image enhancement and object detection. By combining a custom, lightweight residual convolutional neural network (DrishtiEnhance V1) with state-of-the-art YOLO-based object detection, DrishtiAI2 aims to dramatically improve visual clarity and detection accuracy in degraded or low-visibility conditions.

---

## 📁 Folder Structure

```text
DrishtiAI2/
│
├── enhancement_net/      # Custom image enhancement models (DrishtiEnhance)
├── trainer/              # Training loops and scripts
├── configs/              # Configuration YAMLs
├── utils/                # Utility functions and helpers
├── tests/                # Unit tests
├── docs/                 # Project documentation and architectural notes
├── streamlit/            # Interactive Streamlit web application code
│
├── checkpoints/          # Model weights and checkpoints
│   ├── local/
│   └── colab/
│
├── outputs/              # Generated outputs
│   ├── images/
│   ├── metrics/
│   └── logs/
│
├── datasets/             # Dataset assets (ignored by git)
│
├── requirements.txt      # Python dependencies
├── README.md             # Project overview
└── .gitignore            # Git ignore rules
```

---

## 🚀 Installation

Follow these steps to set up the local development environment.

1. **Navigate to the project directory:**

   ```bash
   cd DrishtiAI2
   ```

2. **Create and activate a virtual environment:**

   ```powershell
   # Create a virtual environment
   python -m venv env

   # Activate the environment (Windows PowerShell)
   .\env\Scripts\Activate.ps1
   ```

3. **Install the dependencies:**

   ```bash
   # Upgrade pip
   python -m pip install --upgrade pip

   # Install required packages
   pip install -r requirements.txt
   ```

---

## 📊 Dataset Setup

1. Place your raw images and annotation files into the `datasets/` directory.
2. Ensure the dataset is appropriately split into `train`, `val`, and `test` sub-directories, conforming to standard YOLO formatting.
3. Update the data configuration YAML files in the respective `yolo/` and `enhancement_net/` directories to point to your local dataset paths.

---

## 🏋️ Training

### 1. Image Enhancement Network (DrishtiEnhance)

To train the lightweight enhancement model:

```bash
# Note: Update with actual training script path once implemented
python enhancement_net/train.py --config enhancement_net/configs/default.yaml
```

### 2. YOLO Object Detection

To train the YOLO detection model on your enhanced dataset:

```bash
yolo task=detect mode=train data=datasets/data.yaml model=yolov8n.pt epochs=100 imgsz=640
```

---

## 📈 Evaluation

### Evaluating the Enhancement Model

To calculate image quality metrics (e.g., PSNR, SSIM) or visually inspect the enhanced images:

```bash
# Note: Update with actual evaluation script path once implemented
python enhancement_net/evaluate.py --weights checkpoints/best_enhancement.pt
```

### Evaluating the YOLO Model

To run validation and generate mAP metrics for the object detector:

```bash
yolo task=detect mode=val model=runs/detect/train/weights/best.pt data=datasets/data.yaml
```

---

## 👥 Research Team

**Lead Researcher & Developer:**

- Sourav Paitandy

**Team Members:**

- Abhijit Kumar Majee
- Sumit Kumar
- Supratip Roy

**Project Guide:**

- Mr. Rahul Shyam - Assistant Professor, Dept. of Computer Science and Engineering, NSHM Knowledge Campus, Durgapur
