# LiDAR-Camera Fusion for Autonomous Driving

**3D-to-2D Projection and Multi-Sensor Consistency Analysis**

This repository implements a robust 3D-to-2D projection pipeline for cross-sensor validation between LiDAR and camera detections in autonomous driving scenarios. The project provides sensor fusion capabilities for the Waymo Open Dataset.

## 🎯 Purpose

Project 3D LiDAR bounding boxes to 2D camera coordinates and perform consistency analysis between:
- **PointPillars** (LiDAR 3D detection)
- **YOLOv8** (Camera 2D detection)

## 📁 Repository Structure

```
lidar-camera-fusion/
├── src/
│   ├── projection/          # 3D→2D projection utilities
│   ├── detection/           # PointPillars & YOLO inference
│   └── utils/               # Waymo dataset helpers
├── examples/                # Usage examples
├── tests/                   # Unit tests
└── docs/                    # Documentation
```

## 🚀 Key Features

### 1. **3D-to-2D Projection**
- Uses Waymo's official `py_camera_model_ops.world_to_image()` projection
- Handles rolling shutter effects
- Corrects lens distortion
- Transforms vehicle → world → camera → image coordinates

### 2. **Multi-Modal Detection**
- **PointPillars**: State-of-the-art LiDAR 3D object detection
- **YOLOv8**: Real-time camera 2D object detection
- Automatic frame matching between sensors

### 3. **Consistency Analysis**
- Cross-sensor validation
- IoU computation
- Confidence score comparison
- Feature extraction for ML models

## 📋 Requirements

```bash
torch
tensorflow
waymo-open-dataset
ultralytics (for YOLO)
opencv-python
numpy
```

## 🔧 Usage

### Run PointPillars Detection + Projection

```bash
python src/detection/run_pointpillars_working.py
```

Outputs: `pointpillars_2d_projected.json`

### Run YOLO Detection

```bash
python src/detection/run_yolo.py
```

Outputs: `yolo_2d_detections.json`

### Run Full Consistency Analysis

```bash
sbatch run_consistency_analysis.slurm
```

## 📊 Projection Pipeline

```
LiDAR 3D Box (vehicle frame)
    ↓ [Transform with extrinsic]
Camera 3D Box (camera frame)
    ↓ [Project with intrinsic]
Camera 2D Box (image pixels)
    ↓ [Compare with YOLO]
Consistency Features
```

## 🎓 Key Technical Details

### Coordinate Systems
- **Vehicle Frame**: X=forward, Y=left, Z=up
- **Camera Frame**: X=right, Y=down, Z=forward
- **Image Frame**: u=horizontal, v=vertical (pixels)

### Projection Method
```python
# Use Waymo's official projection (supports rolling shutter, distortion)
projected = py_camera_model_ops.world_to_image(
    extrinsic,      # Camera→vehicle transform
    intrinsic,      # Camera parameters
    metadata,       # Image dimensions, shutter type
    camera_pose,    # Vehicle→world pose
    corners_3d      # 3D box corners in world coords
)
```

## 🔬 Research Application

This repository is part of **Smart Coach**, a confidence score refinement system for LiDAR detections:
- **Input**: Raw PointPillars detections
- **Auxiliary Info**: Camera detections, consistency features
- **Output**: Refined confidence scores
- **Method**: Deep Reinforcement Learning (PPO)

## 📝 Related Repositories

- **Waymo Consistency Analysis**: Detection pipeline
- **AV Perception Validation**: Smart Coach RL model
- **LiDAR-Camera Fusion**: This repository

## 🤝 Contributing

This is research code. For issues or questions, please open a GitHub issue.

## 📄 License

MIT License - See LICENSE file for details

## 🙏 Acknowledgments

- Waymo Open Dataset team
- OpenPCDet contributors
- Ultralytics YOLO team
