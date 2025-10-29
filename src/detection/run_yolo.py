#!/usr/bin/env python3
"""
YOLO Detection Script
Runs YOLO inference on camera images for consistency analysis
"""

import sys
import os
import json
import numpy as np
import tensorflow as tf
import cv2
from ultralytics import YOLO
from waymo_open_dataset import dataset_pb2 as open_dataset

# === Configuration ===
YOLO_MODEL_PATH = '/project/yzhang/alam/waymo-env/waymo-od/research1/code/OpenPCDet/data/waymo/Yolo/output/yolo/waymo_yolov8s_2gpu/weights/best.pt'
# Use same TFRecord directory as PointPillars
TFRECORD_DIR = '/project/yzhang/alam/waymo-env/waymo-od/research1/code/OpenPCDet/data/waymo/raw_data'
# Load PointPillars results to get matching frame IDs
POINTPILLARS_RESULTS = 'pointpillars_2d_projected.json'
OUTPUT_FILE = 'yolo_2d_detections.json'

def load_yolo_model():
    """Load YOLO model"""
    print("Loading YOLO model...")
    yolo_model = YOLO(YOLO_MODEL_PATH)
    yolo_model.to('cpu')  # Keep on CPU initially
    print("✅ YOLO model loaded successfully (on CPU)")
    return yolo_model

def load_frame_by_id(frame_id, tfrecord_dir=None):
    """Load specific frame matching PointPillars frame_id"""
    if tfrecord_dir is None:
        tfrecord_dir = TFRECORD_DIR
    
    # Parse frame_id: segment-{ID}_{start}_{end}_with_camera_labels_{frame_idx}
    parts = frame_id.rsplit('_', 1)
    if len(parts) != 2:
        print(f"Warning: Could not parse frame_id: {frame_id}")
        return None
    
    segment_name = parts[0]
    frame_idx = int(parts[1])
    
    # Find TFRecord file
    tfrecord_path = os.path.join(tfrecord_dir, f"{segment_name}.tfrecord")
    if not os.path.exists(tfrecord_path):
        print(f"Warning: TFRecord not found: {tfrecord_path}")
        return None
    
    # Load specific frame
    dataset = tf.data.TFRecordDataset(tfrecord_path, compression_type='')
    for i, data in enumerate(dataset):
        if i == frame_idx:
            frame = open_dataset.Frame()
            frame.ParseFromString(bytearray(data.numpy()))
            return frame
    
    return None

def get_pointpillars_frame_ids():
    """Load frame IDs from PointPillars results"""
    if not os.path.exists(POINTPILLARS_RESULTS):
        print(f"Error: PointPillars results not found: {POINTPILLARS_RESULTS}")
        print("Run run_pointpillars_working.py first!")
        return []
    
    try:
        with open(POINTPILLARS_RESULTS, 'r') as f:
            content = f.read()
            print(f"PointPillars file size: {len(content)} bytes")
            print(f"First 500 chars:\n{content[:500]}")
            
            # Try to parse
            pp_results = json.loads(content)
        
        if not pp_results:
            print("Warning: PointPillars results file is empty!")
            return []
        
        # Get unique frame IDs
        frame_ids = list(set([r['frame_id'] for r in pp_results]))
        print(f"Found {len(frame_ids)} unique frames in PointPillars results")
        return frame_ids
        
    except json.JSONDecodeError as e:
        print(f"Error: PointPillars JSON is corrupted!")
        print(f"JSON error: {e}")
        print(f"Check file: {POINTPILLARS_RESULTS}")
        return []

def get_yolo_class_name(class_id):
    """Map YOLO class ID to name"""
    class_names = {
        0: 'vehicle',
        1: 'pedestrian', 
        2: 'cyclist'
    }
    return class_names.get(int(class_id), 'unknown')

def run_yolo_detection(frame, yolo_model, camera_name=open_dataset.CameraName.FRONT):
    """Run YOLO detection on camera image"""
    try:
        # Extract camera image
        camera_image = None
        for image in frame.images:
            if image.name == camera_name:
                # Decode image
                img = tf.image.decode_jpeg(image.image).numpy()
                camera_image = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                break
        
        if camera_image is None:
            print(f"No image found for camera {camera_name}")
            return []
        
        # Check ground truth for this camera
        print(f"\n=== GROUND TRUTH CHECK ===")
        gt_count = 0
        for cam_labels in frame.camera_labels:
            if cam_labels.name == camera_name:
                print(f"Camera labels found: {len(cam_labels.labels)} objects")
                for label in cam_labels.labels:
                    if label.type in [open_dataset.Label.Type.TYPE_VEHICLE, 
                                    open_dataset.Label.Type.TYPE_PEDESTRIAN, 
                                    open_dataset.Label.Type.TYPE_CYCLIST]:
                        gt_count += 1
                        print(f"  GT {gt_count}: {label.type} at [{label.box.center_x:.1f}, {label.box.center_y:.1f}] size [{label.box.length:.1f}x{label.box.width:.1f}]")
                break
        print(f"Total GT objects: {gt_count}")
        print(f"=== END GROUND TRUTH ===\n")
        
        # Move YOLO to GPU for inference
        yolo_model.to('cuda')
        
        # Run YOLO inference
        results = yolo_model(camera_image)
        
        # Extract detections
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    confidence = float(box.conf.cpu().numpy()[0])
                    # Debug: print all detections regardless of confidence
                    print(f"  YOLO detection: conf={confidence:.3f}, class={get_yolo_class_name(box.cls.cpu().numpy()[0])}")
                    
                    detection = {
                        'bbox_2d': box.xyxy.cpu().numpy()[0].tolist(),  # [x1, y1, x2, y2]
                        'confidence': confidence,
                        'class': get_yolo_class_name(box.cls.cpu().numpy()[0])
                    }
                    detections.append(detection)
        
        # Move YOLO back to CPU
        yolo_model.to('cpu')
        
        return detections
        
    except Exception as e:
        print(f"YOLO inference error: {e}")
        # Move YOLO back to CPU on error
        try:
            yolo_model.to('cpu')
        except:
            pass
        return []

def main():
    """Main function"""
    print("=== YOLO Detection Script ===")
    print("Matching frames with PointPillars results...")
    
    # Get frame IDs from PointPillars results
    frame_ids = get_pointpillars_frame_ids()
    if not frame_ids:
        print("Error: No PointPillars results found. Exiting.")
        return
    
    # Load YOLO model
    yolo_model = load_yolo_model()
    
    all_results = []
    
    # Process each frame that PointPillars processed
    for i, frame_id in enumerate(frame_ids):
        print(f"\n--- YOLO Frame {i+1}/{len(frame_ids)} ---")
        print(f"Frame ID: {frame_id}")
        
        # Load matching frame
        frame = load_frame_by_id(frame_id)
        if frame is None:
            print(f"Skipping - frame not found")
            continue
        
        # Run YOLO detection on FRONT camera
        detections = run_yolo_detection(frame, yolo_model)
        print(f"YOLO: {len(detections)} detections")
        
        # Add frame info to detections
        for detection in detections:
            detection['frame_id'] = frame_id  # Use full frame_id with index
            all_results.append(detection)
    
    # Save results
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✅ YOLO detection complete!")
    print(f"Total detections: {len(all_results)}")
    print(f"Results saved to: {OUTPUT_FILE}")
    print(f"\nNow you can compare:")
    print(f"  - PointPillars: {POINTPILLARS_RESULTS}")
    print(f"  - YOLOv8: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()







