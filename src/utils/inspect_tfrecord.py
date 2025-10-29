#!/usr/bin/env python3
"""
Inspect TFRecord frame structure and available parameters
"""
import tensorflow as tf
import os
import sys

# Add Waymo dataset path
waymo_path = '/Users/apple/Documents/My Code/yolo_research1/Waymo/waymo-open-dataset'
sys.path.append(waymo_path)

from waymo_open_dataset import dataset_pb2 as open_dataset

def inspect_frame(tfrecord_path, frame_idx=0):
    """Inspect a single frame and print all available fields"""
    
    print(f"=== Inspecting Frame {frame_idx} ===")
    print(f"TFRecord: {tfrecord_path}\n")
    
    # Load frame
    dataset = tf.data.TFRecordDataset(tfrecord_path, compression_type='')
    for i, data in enumerate(dataset):
        if i == frame_idx:
            frame = open_dataset.Frame()
            frame.ParseFromString(bytearray(data.numpy()))
            
            print("=" * 80)
            print("FRAME STRUCTURE")
            print("=" * 80)
            
            # Context
            print("\n--- CONTEXT ---")
            print(f"Name: {frame.context.name}")
            print(f"Stats: {frame.context.stats}")
            
            # Camera Calibrations
            print("\n--- CAMERA CALIBRATIONS ---")
            for i, calib in enumerate(frame.context.camera_calibrations):
                print(f"\nCamera {i}: {open_dataset.CameraName.Name(calib.name)}")
                print(f"  Width x Height: {calib.width} x {calib.height}")
                print(f"  Intrinsic (9 params): {list(calib.intrinsic)}")
                
                extrinsic = calib.extrinsic.transform
                print(f"  Extrinsic (16 params - 4x4 matrix):")
                for row in range(4):
                    print(f"    [{extrinsic[row*4]:.6f}, {extrinsic[row*4+1]:.6f}, {extrinsic[row*4+2]:.6f}, {extrinsic[row*4+3]:.6f}]")
                
                print(f"  Rolling shutter: {calib.rolling_shutter_direction}")
            
            # Laser Calibrations
            print("\n--- LASER CALIBRATIONS ---")
            for i, calib in enumerate(frame.context.laser_calibrations):
                print(f"\nLaser {i}: {open_dataset.LaserName.Name(calib.name)}")
                print(f"  Beam inclinations: {list(calib.beam_inclinations)[:5]}... (showing first 5)")
                
                extrinsic = calib.extrinsic.transform
                print(f"  Extrinsic (16 params - 4x4 matrix):")
                for row in range(4):
                    print(f"    [{extrinsic[row*4]:.6f}, {extrinsic[row*4+1]:.6f}, {extrinsic[row*4+2]:.6f}, {extrinsic[row*4+3]:.6f}]")
            
            # Frame data
            print("\n--- FRAME DATA ---")
            print(f"Timestamp: {frame.timestamp_micros}")
            print(f"Pose: {frame.pose}")
            print(f"Number of images: {len(frame.images)}")
            print(f"Number of laser returns: {len(frame.lasers)}")
            print(f"Number of labels: {len(frame.laser_labels)}")
            print(f"Number of camera labels: {len(frame.camera_labels)}")
            
            # Check for projected labels
            if len(frame.camera_labels) > 0:
                print("\n--- CAMERA LABELS (FRONT) ---")
                for cam_label in frame.camera_labels:
                    if cam_label.name == 1:  # FRONT camera
                        print(f"  Number of labels: {len(cam_label.labels)}")
                        if len(cam_label.labels) > 0:
                            label = cam_label.labels[0]
                            print(f"  Sample label fields:")
                            print(f"    - Has box: {label.HasField('box')}")
                            if label.HasField('box'):
                                print(f"      Box: center_x={label.box.center_x:.1f}, center_y={label.box.center_y:.1f}, "
                                      f"length={label.box.length:.1f}, width={label.box.width:.1f}")
                            print(f"    - Type: {label.type}")
                            print(f"    - ID: {label.id}")
                        break
            
            # Sample camera image info
            if len(frame.images) > 0:
                print("\n--- CAMERA IMAGES ---")
                for img in frame.images:
                    print(f"  Camera {open_dataset.CameraName.Name(img.name)}: {img.pose.transform[:4]}")
            
            # Sample laser data
            if len(frame.lasers) > 0:
                print("\n--- LASER DATA ---")
                for laser in frame.lasers:
                    print(f"  Laser {open_dataset.LaserName.Name(laser.name)}: {len(laser.ri_return1.range_image_compressed)} bytes")
            
            print("\n" + "=" * 80)
            return
    
    print(f"Frame {frame_idx} not found!")

if __name__ == "__main__":
    # Use the same TFRecord as your script
    tfrecord_path = "/Users/apple/Documents/My Code/yolo_research1/Waymo/segment-10017090168044687777_6380_000_6400_000_with_camera_labels.tfrecord"
    
    if len(sys.argv) > 1:
        frame_idx = int(sys.argv[1])
    else:
        frame_idx = 0
    
    inspect_frame(tfrecord_path, frame_idx)

