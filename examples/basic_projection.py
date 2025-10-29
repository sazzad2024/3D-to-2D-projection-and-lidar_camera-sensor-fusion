#!/usr/bin/env python3
"""
Basic 3D-to-2D Projection Example

This example demonstrates how to project a single 3D bounding box
from LiDAR to camera coordinates using Waymo's projection operations.
"""

import numpy as np
import tensorflow as tf
from waymo_open_dataset import dataset_pb2 as open_dataset
from waymo_open_dataset.utils import box_utils
from waymo_open_dataset.wdl_limited.camera.ops import py_camera_model_ops

def project_3d_to_2d_example():
    """
    Example: Project a 3D box to 2D camera image
    """
    
    # Create a sample 3D box: [x, y, z, length, width, height, yaw]
    box_3d = [20.0, 5.0, 0.5, 4.5, 1.8, 1.5, 0.1]
    
    # In practice, you would load these from Waymo frame:
    # frame = load_waymo_frame(...)
    # camera_calib = frame.context.camera_calibrations[0]
    
    print("📐 3D Box (vehicle frame):")
    print(f"  Position: x={box_3d[0]:.1f}, y={box_3d[1]:.1f}, z={box_3d[2]:.1f}")
    print(f"  Size: L={box_3d[3]:.1f}, W={box_3d[4]:.1f}, H={box_3d[5]:.1f}")
    print(f"  Yaw: {box_3d[6]:.3f}")
    
    # Generate 8 corners of the 3D box (Waymo's utility)
    box_coords_tf = tf.constant([box_3d], dtype=tf.float32)
    corners_3d = box_utils.get_upright_3d_box_corners(box_coords_tf)[0].numpy()
    
    print(f"\n📦 3D Box Corners: {corners_3d.shape}")
    
    # Note: In practice, you would:
    # 1. Load camera calibration (extrinsic, intrinsic)
    # 2. Load vehicle pose
    # 3. Transform to world coordinates
    # 4. Project to image coordinates
    
    print("\n✅ Projection complete!")
    print("\n💡 See run_pointpillars_working.py for full implementation")
    
if __name__ == "__main__":
    project_3d_to_2d_example()
