# ☕ Simple Barista Performance Tracking System

A streamlined barista performance tracking system using YOLOv8 and advanced tracking algorithms (ByteTrack/BoT-SORT).

## 🚀 Quick Start

### 1. Setup
```bash
python3 setup_simple.py
```

### 2. Run Tracker
```bash
# Auto-select best tracker
python3 simple_tracker.py --tracker auto

# Use ByteTrack
python3 simple_tracker.py --tracker byte_track

# Use BoT-SORT
python3 simple_tracker.py --tracker bot_sort
```

## 📊 Features

- **Real-time Object Detection**: YOLOv8-based detection
- **Advanced Tracking**: ByteTrack or BoT-SORT algorithms
- **Performance Metrics**: Cups served, efficiency scores
- **Work Zone Analysis**: Track time in different areas
- **Live Overlay**: Real-time visualization

## 🎯 Performance Metrics

- **Cups Served**: Count of coffee cups handled
- **Efficiency Score**: Performance score (0-100)
- **Zone Utilization**: Time spent in productive areas
- **Workflow Analysis**: Movement patterns

## 🔧 Installation

### Automatic Setup
```bash
python3 setup_simple.py
```

### Manual Setup
```bash
# Install dependencies
pip3 install -r requirements.txt
pip3 install lap cython-bbox

# Install tracking algorithm
pip3 install git+https://github.com/ifzhang/ByteTrack.git
```

## 📁 Project Structure

```
MLAD/
├── simple_tracker.py          # Main tracking system
├── setup_simple.py           # Simple setup script
├── requirements.txt          # Dependencies
├── README_SIMPLE.md          # This file
├── analytics.py              # Analytics (optional)
├── dashboard.py              # Web dashboard (optional)
├── train_yolo.py            # Model training (optional)
└── Camera_Coffee_Tracker.v27i.yolov8/  # Dataset
```

## 🎮 Usage

### Basic Tracking
```bash
python3 simple_tracker.py
```

### With Custom Model
```bash
python3 simple_tracker.py --model best_model.pt
```

### With Video File
```bash
python3 simple_tracker.py --video /path/to/video.mp4
```

### Controls
- **'q'**: Quit
- **'r'**: Generate report
- **'s'**: Save report

## 📈 Reports

The system generates JSON reports with:
- Session duration
- Total cups served
- Barista performance metrics
- Efficiency scores

## 🔧 Troubleshooting

### No Tracking Algorithms
```
❌ Error: No tracking algorithms available
```
**Solution**: Install a tracker:
```bash
pip3 install git+https://github.com/ifzhang/ByteTrack.git
```

### Import Errors
```
❌ ImportError: No module named 'ultralytics'
```
**Solution**: Install dependencies:
```bash
pip3 install -r requirements.txt
```

## 🎯 Algorithm Comparison

| Feature | ByteTrack | BoT-SORT |
|---------|-----------|----------|
| **Speed** | ⚡ Fast | 🐌 Slower |
| **Accuracy** | 🎯 Good | 🎯 Excellent |
| **Installation** | ✅ Easy | ⚠️ Complex |
| **Best For** | Real-time | High accuracy |

## 📚 Optional Components

- **analytics.py**: Advanced analytics and reporting
- **dashboard.py**: Streamlit web interface
- **train_yolo.py**: Custom model training

## 🎉 Ready to Use!

The system is now simplified and ready for barista performance tracking!
