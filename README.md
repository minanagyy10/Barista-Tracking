# ☕ Barista Performance Tracking System

A comprehensive real-time performance tracking system for baristas using YOLOv8 object detection and BoT-SORT tracking algorithms. This system automatically detects baristas and coffee cups, tracks their movements, and generates detailed performance analytics.

## 🎯 Features

- **Real-time Object Detection**: YOLOv8-based detection of baristas and coffee cups
- **Advanced Tracking**: BoT-SORT algorithm for persistent object tracking
- **Performance Metrics**: Speed, accuracy, and workflow efficiency analysis
- **Live Video Overlay**: Real-time tracking visualization
- **Analytics Dashboard**: Streamlit-based web interface
- **Comprehensive Reporting**: Detailed performance reports and insights
- **Work Zone Analysis**: Track time spent in different work areas

## 📊 Performance Metrics

- **Cups Served**: Count of coffee cups handled by each barista
- **Efficiency Score**: Composite score based on speed and accuracy
- **Zone Utilization**: Time spent in productive work zones
- **Workflow Analysis**: Identification of bottlenecks and optimization opportunities
- **Comparative Rankings**: Performance comparison across baristas

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd /Applications/TH/MLAD

# Install dependencies
pip install -r requirements.txt
```

### 2. Train the Model (Optional)

```bash
# Train YOLOv8 on the best dataset (v27i with 4,939 images)
python train_yolo.py
```

### 3. Run the Tracker

```bash
# Basic tracking with webcam
python barista_tracker.py

# Or use the Streamlit dashboard
streamlit run dashboard.py
```

## 📁 Project Structure

```
MLAD/
├── barista_tracker.py          # Main tracking system
├── dashboard.py                 # Streamlit web interface
├── analytics.py                 # Advanced analytics and reporting
├── train_yolo.py               # YOLO model training script
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── Camera_Coffee_Tracker.v27i.yolov8/  # Best dataset (4,939 images)
├── Camera_Coffee_Tracker.v29i.yolov8/  # Alternative dataset (3,474 images)
├── Camera_Coffee_Tracker.v30i.yolov8/  # Alternative dataset (4,146 images)
│
└── outputs/                    # Generated reports and visualizations
    ├── performance_reports/
    ├── analytics_output/
    └── trained_models/
```

## 🔧 Configuration

### Model Selection

The system uses the **v27i dataset** (4,939 images) as it provides the most comprehensive training data. The dataset includes:

- **Classes**: `coffee_cup`, `left_side`, `serving_table`
- **Training Images**: 4,506
- **Validation Images**: 327
- **Test Images**: 106

### Work Zones

The system defines four work zones for performance tracking:

- **Counter**: Primary service area
- **Prep Area**: Coffee preparation zone
- **Serving Table**: Order delivery area
- **Coffee Station**: Equipment and brewing area

### Tracking Parameters

- **Detection Confidence**: 0.5 (adjustable)
- **Tracking Threshold**: 100 pixels (cup-to-barista distance)
- **FPS**: 30 frames per second
- **Session Duration**: Configurable

## 📈 Usage Examples

### Basic Tracking

```python
from barista_tracker import BaristaPerformanceTracker

# Initialize tracker
tracker = BaristaPerformanceTracker()

# Process video frames
cap = cv2.VideoCapture(0)  # Webcam
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Process frame
    processed_frame = tracker.process_frame(frame)
    
    # Display result
    cv2.imshow('Barista Tracker', processed_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Generate report
report = tracker.generate_report()
tracker.save_report()
```

### Analytics and Reporting

```python
from analytics import BaristaAnalytics

# Load performance data
analytics = BaristaAnalytics('performance_report.json')

# Generate insights
insights = analytics.generate_insights()

# Create visualizations
analytics.create_visualizations('output/')

# Export comprehensive report
analytics.export_report('barista_analytics_report.html')
```

### Streamlit Dashboard

```bash
# Launch the web dashboard
streamlit run dashboard.py
```

The dashboard provides:
- Live video feed with tracking overlay
- Real-time performance metrics
- Interactive charts and visualizations
- Export capabilities for reports

## 📊 Performance Analytics

### Key Metrics

1. **Efficiency Score**: Composite metric (0-100)
   - Cups per hour (40% weight)
   - Zone utilization (30% weight)
   - Activity consistency (30% weight)

2. **Zone Utilization**: Time spent in productive areas
   - Counter time vs. total time
   - Work zone efficiency
   - Movement patterns

3. **Workflow Analysis**: Process optimization
   - Bottleneck identification
   - Staff allocation recommendations
   - Process improvement suggestions

### Report Generation

The system generates comprehensive reports including:

- **Session Summary**: Overall performance metrics
- **Barista Rankings**: Individual performance comparison
- **Efficiency Analysis**: Statistical performance distribution
- **Workflow Analysis**: Process optimization insights
- **Recommendations**: Actionable improvement suggestions

## 🎛️ Advanced Configuration

### Custom Model Training

```python
# Train on custom dataset
python train_yolo.py

# Training parameters
epochs = 100
image_size = 640
batch_size = 16
```

### Tracking Parameters

```python
# Customize tracking settings
tracker = BaristaPerformanceTracker()
tracker.fps = 30
tracker.work_zones = {
    "custom_zone": (x1, y1, x2, y2)
}
```

### Analytics Customization

```python
# Custom analytics configuration
analytics = BaristaAnalytics()
analytics.performance_thresholds = {
    'high_performer': 80,
    'average_performer': 60
}
```

## 🔍 Troubleshooting

### Common Issues

1. **Model Loading Error**
   ```bash
   # Ensure model file exists
   ls -la best_barista_model.pt
   ```

2. **Camera Access Issues**
   ```python
   # Try different camera indices
   cap = cv2.VideoCapture(0)  # or 1, 2, etc.
   ```

3. **Performance Issues**
   ```python
   # Reduce image resolution
   tracker.model.predict(frame, imgsz=416)  # Instead of 640
   ```

### Dependencies

Ensure all required packages are installed:

```bash
pip install ultralytics opencv-python torch torchvision
pip install streamlit plotly pandas matplotlib seaborn
pip install bot-sort lap cython-bbox scipy
```

## 📈 Performance Optimization

### For Real-time Processing

1. **Use GPU acceleration** when available
2. **Reduce image resolution** for faster processing
3. **Limit tracking objects** to essential items
4. **Optimize work zone definitions**

### For Accuracy

1. **Train on domain-specific data**
2. **Fine-tune detection confidence**
3. **Adjust tracking parameters**
4. **Regular model retraining**

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **YOLOv8**: Ultralytics for the object detection framework
- **BoT-SORT**: ByteTrack and DeepSORT for tracking algorithms
- **Roboflow**: Dataset platform for training data
- **Streamlit**: Web application framework
- **OpenCV**: Computer vision library

## 📞 Support

For questions, issues, or contributions:

1. Check the troubleshooting section
2. Review the documentation
3. Open an issue on GitHub
4. Contact the development team

---

**Built with ❤️ for coffee shop efficiency and barista performance optimization.**
