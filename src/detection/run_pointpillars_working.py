#!/usr/bin/env python3
"""
PointPillars Detection Script - Based on Working p1_lidar.py
Extracts PointPillars detection and projects 3D to 2D for consistency analysis
"""

import os
import sys

# CRITICAL: Configure GPU memory BEFORE importing TensorFlow/PyTorch
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:32'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

# Now import GPU libraries
import json
import numpy as np
import torch
import cv2
import tensorflow as tf
import gc
from pathlib import Path

# Add OpenPCDet to path (relative to research1 directory)
current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
openpcdet_path = os.path.join(current_dir, 'code', 'OpenPCDet')
sys.path.insert(0, openpcdet_path)

# Debug: Print paths to verify
print(f"Current directory: {current_dir}")
print(f"OpenPCDet path: {openpcdet_path}")
print(f"OpenPCDet exists: {os.path.exists(openpcdet_path)}")

# Import Waymo modules
from waymo_open_dataset import dataset_pb2 as open_dataset
from waymo_open_dataset.utils import frame_utils, box_utils
from waymo_open_dataset.wdl_limited.camera.ops import py_camera_model_ops

# Import OpenPCDet modules
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.models import build_network
from pcdet.datasets import WaymoDataset
from pcdet.utils import common_utils

# Set paths (absolute paths like working p1_lidar.py)
POINTPILLARS_MODEL_PATH = '/project/yzhang/alam/waymo-env/waymo-od/research1/code/OpenPCDet/output/project/yzhang/alam/waymo-env/waymo-od/research1/code/OpenPCDet/tools/cfgs/waymo_models/pointpillar_1x/default/ckpt/checkpoint_epoch_30.pth'
POINTPILLARS_CONFIG_PATH = '/project/yzhang/alam/waymo-env/waymo-od/research1/code/OpenPCDet/tools/cfgs/waymo_models/pointpillar_1x.yaml'
TFRECORD_DIR = '/project/yzhang/alam/waymo-env/waymo-od/research1/code/OpenPCDet/data/waymo/raw_data'
OUTPUT_FILE = 'pointpillars_2d_projected.json'

def load_pointpillars_model():
    """Load PointPillars model using exact training pipeline"""
    print("Loading PointPillars model...")
    
    # Clear GPU cache before loading
    torch.cuda.empty_cache()
    gc.collect()
    
    # Load configuration
    cfg_from_yaml_file(POINTPILLARS_CONFIG_PATH, cfg)
    
    # Build dataset exactly like training
    dataset = WaymoDataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        root_path=None,  # Match training exactly
        training=False,
        logger=common_utils.create_logger()
    )
    
    # Build model
    model = build_network(
        model_cfg=cfg.MODEL,
        num_class=len(cfg.CLASS_NAMES),
        dataset=dataset
    )
    
    # Load checkpoint
    import logging
    logger = logging.getLogger(__name__)
    model.load_params_from_file(filename=POINTPILLARS_MODEL_PATH, to_cpu=True, logger=logger)
    
    # Clear cache again before moving to GPU
    torch.cuda.empty_cache()
    gc.collect()
    
    # Move to GPU
    model.cuda()
    model.eval()
    
    print("✅ PointPillars model loaded successfully")
    return model, cfg, dataset

def load_frame_by_id(frame_id, tfrecord_dir=None):
    """
    Load a specific frame from TFRecord by matching frame_id
    
    Args:
        frame_id: e.g., 'segment-6193696614129429757_2420_000_2440_000_with_camera_labels_000'
        tfrecord_dir: Directory containing TFRecord files
    
    Returns:
        Frame object or None if not found
    """
    if tfrecord_dir is None:
        tfrecord_dir = TFRECORD_DIR
    
    # Parse frame_id to get segment name and frame index
    # Format: segment-{ID}_{start}_{end}_with_camera_labels_{frame_idx}
    parts = frame_id.rsplit('_', 1)
    if len(parts) != 2:
        print(f"Warning: Could not parse frame_id: {frame_id}")
        return None
    
    segment_name = parts[0]  # segment-xxx_with_camera_labels
    frame_idx = int(parts[1])  # frame number within segment
    
    # Find corresponding TFRecord file
    tfrecord_path = os.path.join(tfrecord_dir, f"{segment_name}.tfrecord")
    
    if not os.path.exists(tfrecord_path):
        print(f"Warning: TFRecord not found: {tfrecord_path}")
        return None
    
    print(f"Loading frame {frame_idx} from {segment_name}...")
    
    # Load the specific frame
    dataset = tf.data.TFRecordDataset(tfrecord_path, compression_type='')
    for i, data in enumerate(dataset):
        if i == frame_idx:
            frame = open_dataset.Frame()
            frame.ParseFromString(bytearray(data.numpy()))
            print(f"✓ Loaded frame {frame_idx}")
            
            # Debug: Print ALL available frame fields (only once)
            global _frame_debug_done
            if not globals().get('_frame_debug_done', False):
                print(f"\n{'='*70}")
                print(f"FRAME STRUCTURE - All Available Fields")
                print(f"{'='*70}")
                print(f"Context name: {frame.context.name}")
                print(f"Timestamp: {frame.timestamp_micros}")
                print(f"Number of camera_calibrations: {len(frame.context.camera_calibrations)}")
                print(f"Number of laser_calibrations: {len(frame.context.laser_calibrations)}")
                print(f"Number of images: {len(frame.images)}")
                print(f"Number of lasers: {len(frame.lasers)}")
                print(f"Number of laser_labels: {len(frame.laser_labels)}")
                print(f"Number of camera_labels: {len(frame.camera_labels)}")
                
                # Print FRONT camera calibration
                print(f"\n--- FRONT Camera Calibration ---")
                for calib in frame.context.camera_calibrations:
                    if calib.name == 1:  # FRONT = 1
                        print(f"Camera ID: {calib.name} (FRONT)")
                        print(f"Width x Height: {calib.width} x {calib.height}")
                        print(f"Intrinsic: {list(calib.intrinsic)}")
                        extrinsic_vals = list(calib.extrinsic.transform)
                        print(f"Extrinsic (16 values):")
                        for row in range(4):
                            print(f"  [{extrinsic_vals[row*4]:.4f}, {extrinsic_vals[row*4+1]:.4f}, {extrinsic_vals[row*4+2]:.4f}, {extrinsic_vals[row*4+3]:.4f}]")
                        print(f"Translation: X={extrinsic_vals[3]:.3f}m, Y={extrinsic_vals[7]:.3f}m, Z={extrinsic_vals[11]:.3f}m")
                        break
                
                # Print FRONT camera image info (if available)
                print(f"\n--- FRONT Camera Image Info ---")
                for img in frame.images:
                    if img.name == 1:  # FRONT = 1
                        print(f"Has pose: {img.HasField('pose')}")
                        if img.HasField('pose'):
                            pose_vals = list(img.pose.transform)
                            print(f"Image pose (vehicle→global, first row): [{pose_vals[0]:.4f}, {pose_vals[1]:.4f}, {pose_vals[2]:.4f}, {pose_vals[3]:.4f}]")
                        print(f"Pose timestamp: {img.pose_timestamp if img.HasField('pose_timestamp') else 'N/A'}")
                        break
                
                print("=" * 70)
                print()
                globals()['_frame_debug_done'] = True
            
            return frame
    
    print(f"Warning: Frame {frame_idx} not found in TFRecord")
    return None

def project_3d_to_2d(box_3d, camera_calibration, vehicle_pose, camera_image, image_width=1920, image_height=1280):
    """
    Project 3D bounding box to 2D image coordinates
    
    Args:
        box_3d: [x, y, z, length, width, height, yaw]
        camera_calibration: Camera calibration object
        image_width: Image width
        image_height: Image height
    
    Returns:
        2D bounding box [x1, y1, x2, y2] or None if projection fails
    """
    try:
        x, y, z, length, width, height, yaw = box_3d
        
        # Debug: Print every call
        global _proj_call_count
        _proj_call_count = globals().get('_proj_call_count', 0) + 1
        if _proj_call_count <= 5:
            print(f"  → project_3d_to_2d call #{_proj_call_count}: x={x:.1f}, y={y:.1f}")
        
        # Debug: Print first box
        global _first_box_debug
        if not globals().get('_first_box_debug', False):
            print(f"\n=== DEBUG First Box ===")
            print(f"Box (vehicle): x={x:.1f}m, y={y:.1f}m, z={z:.1f}m")
            globals()['_first_box_debug'] = True
        
        # Quick check: Skip objects that are clearly behind vehicle
        # Assuming vehicle forward is +X axis, front camera sees objects with X > 0
        
        # Skip objects behind vehicle (simple sanity check)
        if x < 0:
            return None
        
        # Use Waymo's official corner generation (same as tutorial)
        import tensorflow as tf
        box_coords_tf = tf.constant([[x, y, z, length, width, height, yaw]], dtype=tf.float32)
        corners_vehicle_tf = box_utils.get_upright_3d_box_corners(box_coords_tf)[0]
        corners_vehicle = corners_vehicle_tf.numpy()  # [8, 3]
        
        # USE WAYMO'S OFFICIAL PROJECTION OP (same as tutorial)
        import tensorflow as tf
        
        # Prepare inputs for Waymo's world_to_image op
        extrinsic = tf.reshape(
            tf.constant(list(camera_calibration.extrinsic.transform), dtype=tf.float32),
            [4, 4])
        intrinsic = tf.constant(list(camera_calibration.intrinsic), dtype=tf.float32)
        metadata = tf.constant([
            camera_calibration.width,
            camera_calibration.height,
            open_dataset.CameraCalibration.GLOBAL_SHUTTER,
        ], dtype=tf.int32)
        
        # Transform vehicle → world first
        pose_matrix = np.array(vehicle_pose.transform).reshape(4, 4)
        corners_world = []
        for corner in corners_vehicle:
            cx, cy, cz, _ = np.matmul(pose_matrix, [*corner, 1])
            corners_world.append([cx, cy, cz])
        corners_world = np.array(corners_world)
        
        # Camera metadata - use IMAGE pose if available (accounts for rolling shutter timing)
        if camera_image and camera_image.HasField('pose'):
            camera_pose_to_use = camera_image.pose
            print(f"    Using camera image pose (timestamp-specific)")
        else:
            camera_pose_to_use = vehicle_pose
            print(f"    Using frame vehicle pose (no image pose)")
        
        camera_image_metadata = list(camera_pose_to_use.transform) + [0.0] * 10
        
        # Project using Waymo's op: world → image
        projected = py_camera_model_ops.world_to_image(
            extrinsic, intrinsic, metadata,
            camera_image_metadata,
            corners_world).numpy()  # Returns [N, 3] with (u, v, ok)
        
        # Extract u, v, ok from Waymo's projection
        corners_2d = []
        behind_camera = 0
        out_of_bounds = 0
        
        for idx, (u, v, ok) in enumerate(projected):
            # Debug first corner
            if abs(x - 19.0) < 1.0 and idx == 0:
                print(f"    Waymo corner {idx}: u={u:.1f}, v={v:.1f}, ok={ok}", flush=True)
            
            if ok > 0:  # Waymo says projection is geometrically valid
                if 0 <= u < image_width and 0 <= v < image_height:
                    corners_2d.append([u, v])
                else:
                    out_of_bounds += 1
                    if abs(x - 19.0) < 1.0 and idx == 0:
                        print(f"    → Out of bounds (u={u:.0f} not in 0-{image_width})", flush=True)
            else:
                behind_camera += 1
        
        if len(corners_2d) < 4:  # Need at least 4 visible corners
            # This is NORMAL for objects outside FOV!
            if abs(x - 19.0) < 1.0:
                print(f"    [Outside FOV] {len(corners_2d)}/8 visible (object too far left/right)", flush=True)
            return None
        
        corners_2d = np.array(corners_2d)
        
        # Create 2D bounding box
        x1 = float(np.min(corners_2d[:, 0]))
        y1 = float(np.min(corners_2d[:, 1]))
        x2 = float(np.max(corners_2d[:, 0]))
        y2 = float(np.max(corners_2d[:, 1]))
        
        # Success!
        print(f"✓ Projected box: x={x:.1f}m, 2D=[{x1:.0f},{y1:.0f}]-[{x2:.0f},{y2:.0f}]")
        return [x1, y1, x2, y2]
        
    except Exception as e:
        print(f"!!! PROJECTION ERROR: {e}")
        import traceback
        traceback.print_exc()
        print(f"Box values were: {box_3d}")
        return None

def run_pointpillars_detector_on_sample(sample, pointpillars_model, cfg, dataset):
    """Run PointPillars detector on a sample - exact match to training pipeline"""
    try:
        # Clear cache before each inference
        torch.cuda.empty_cache()
        gc.collect()
        
        print(f"Sample frame ID: {sample['frame_id']}")
        print(f"Points shape: {sample['points'].shape}")
        print(f"Sample keys: {list(sample.keys())}")
        if 'gt_boxes' in sample and len(sample['gt_boxes']) > 0:
            print(f"GT box sample: {sample['gt_boxes'][0][:7]}")  # [x,y,z,l,w,h,heading]
            print(f"  → These are in VEHICLE FRAME (OpenPCDet already transformed LiDAR→vehicle)")
        
        # Use dataset's collate function to properly preprocess (voxelization)
        batch_dict = dataset.collate_batch([sample])
        print(f"Batch dict keys: {batch_dict.keys()}")
        if 'voxels' in batch_dict:
            print(f"Voxels shape: {batch_dict['voxels'].shape}")
            print(f"Voxels type: {type(batch_dict['voxels'])}")
            print(f"Voxels dtype: {batch_dict['voxels'].dtype if hasattr(batch_dict['voxels'], 'dtype') else 'No dtype'}")
        if 'voxel_num_points' in batch_dict:
            print(f"Voxel num points type: {type(batch_dict['voxel_num_points'])}")
            print(f"Voxel num points dtype: {batch_dict['voxel_num_points'].dtype if hasattr(batch_dict['voxel_num_points'], 'dtype') else 'No dtype'}")
        
        # Ensure all data is PyTorch tensors and move to GPU
        for key, val in batch_dict.items():
            if isinstance(val, np.ndarray):
                # Only convert numeric arrays, skip strings and other types
                if val.dtype.kind in ['f', 'i', 'u', 'b']:  # float, int, uint, bool
                    if val.dtype.kind == 'f':  # float arrays
                        batch_dict[key] = torch.from_numpy(val).float()
                    else:  # int, uint, bool arrays
                        batch_dict[key] = torch.from_numpy(val)
                else:
                    print(f"Skipping non-numeric array {key} with dtype {val.dtype}")
                    continue
            
            if isinstance(batch_dict[key], torch.Tensor):
                batch_dict[key] = batch_dict[key].cuda()
                # Free CPU memory immediately
                if isinstance(val, np.ndarray):
                    del val
        
        # Run inference exactly like training
        with torch.no_grad():
            pred_dicts, ret_dict = pointpillars_model(batch_dict)
        
        # Extract detections
        detections = []
        if len(pred_dicts) > 0 and 'pred_boxes' in pred_dicts[0]:
            boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()
            scores = pred_dicts[0]['pred_scores'].cpu().numpy()
            labels = pred_dicts[0]['pred_labels'].cpu().numpy()
            
            print(f"Raw detections: {len(boxes)} boxes")
            print(f"  Score range: {scores.min():.2f} to {scores.max():.2f}, mean: {scores.mean():.2f}")
            print(f"  High conf (>0.5): {(scores > 0.5).sum()}, Medium (0.3-0.5): {((scores > 0.3) & (scores <= 0.5)).sum()}, Low (<0.3): {(scores <= 0.3).sum()}")
            
            # Debug: Show where high-confidence detections are
            high_conf_idx = scores > 0.5
            if high_conf_idx.sum() > 0:
                print(f"  High-conf locations (x, y, z):")
                for idx in np.where(high_conf_idx)[0][:5]:  # Show first 5
                    box = boxes[idx]
                    print(f"    Score {scores[idx]:.2f}: x={box[0]:.1f}m, y={box[1]:.1f}m, z={box[2]:.1f}m")
            
            for i in range(len(boxes)):
                if scores[i] > 0.1:  # Filter by confidence threshold (lowered to get more detections)
                    detection = {
                        'bbox_3d': boxes[i],
                        'confidence': float(scores[i]),
                        'class': cfg.CLASS_NAMES[labels[i]] if labels[i] < len(cfg.CLASS_NAMES) else 'Unknown'
                    }
                    detections.append(detection)
        
        print(f"Filtered detections: {len(detections)}")
        
        # Clear GPU memory after inference
        torch.cuda.empty_cache()
        gc.collect()
        
        return detections
        
    except Exception as e:
        print(f"PointPillars inference error: {e}")
        import traceback
        traceback.print_exc()
        
        # Clear GPU memory on error
        torch.cuda.empty_cache()
        gc.collect()
        
        return []

def main():
    """Main function"""
    print("=== PointPillars Detection Script (Working Version) ===")
    
    # Load model
    model, cfg, dataset = load_pointpillars_model()
    
    # Load Waymo samples
    samples = []
    for i in range(min(3, len(dataset))):
        sample = dataset[i]
        samples.append(sample)
    
    all_results = []
    
    # Process each sample
    for i, sample in enumerate(samples):
        print(f"\n--- Sample {i+1} ---")
        print(f"Frame ID: {sample['frame_id']}")
        
        # Run PointPillars detection
        detections_3d = run_pointpillars_detector_on_sample(sample, model, cfg, dataset)
        print(f"PointPillars: {len(detections_3d)} detections")
        
        # Load the MATCHING frame for camera calibration
        frame = load_frame_by_id(sample['frame_id'])
        
        if frame is not None:
            # CRITICAL CHECK: Verify frame timestamps match AND GT boxes match
            print(f"  Sample frame_id: {sample['frame_id']}")
            print(f"  TFRecord context: {frame.context.name}")
            print(f"  TFRecord timestamp: {frame.timestamp_micros}")
            
            # COMPARE POINTPILLARS DETECTIONS WITH 3D GROUND TRUTH
            print(f"\n=== COMPARING POINTPILLARS WITH 3D GROUND TRUTH ===")
            print(f"LiDAR ground truth labels: {len(frame.laser_labels)}")
            
            for i, detection in enumerate(detections_3d[:5]):  # Check first 5 detections
                pp_box = detection['bbox_3d']
                pp_x, pp_y, pp_z = pp_box[0], pp_box[1], pp_box[2]
                pp_confidence = detection['confidence']
                
                print(f"\nPointPillars Detection {i+1}:")
                print(f"  3D position: [{pp_x:.2f}, {pp_y:.2f}, {pp_z:.2f}]")
                print(f"  confidence: {pp_confidence:.3f}")
                print(f"  class: {detection['class']}")
                
                # Find closest GT label
                min_dist = float('inf')
                closest_gt = None
                for gt_label in frame.laser_labels:
                    gt_box = gt_label.box
                    gt_x, gt_y, gt_z = gt_box.center_x, gt_box.center_y, gt_box.center_z
                    dist = np.sqrt((pp_x - gt_x)**2 + (pp_y - gt_y)**2 + (pp_z - gt_z)**2)
                    
                    if dist < min_dist:
                        min_dist = dist
                        closest_gt = gt_label
                
                if closest_gt and min_dist < 2.0:  # Within 2 meters
                    gt_box = closest_gt.box
                    print(f"  ✓ MATCH: Closest GT at distance {min_dist:.2f}m")
                    print(f"    GT position: [{gt_box.center_x:.2f}, {gt_box.center_y:.2f}, {gt_box.center_z:.2f}]")
                    print(f"    GT type: {closest_gt.type}")
                else:
                    print(f"  ✗ NO MATCH: Closest GT is {min_dist:.2f}m away (>2m threshold)")
            
            print(f"=== END GT COMPARISON ===\n")
            
            # DIAGNOSTIC: Match projected label with laser label by ID
            print(f"\n  === DIAGNOSTIC: Checking Waymo's pre-computed projections ===")
            if len(frame.projected_lidar_labels) > 0:
                for proj_labels in frame.projected_lidar_labels:
                    if proj_labels.name == 1:  # FRONT camera
                        print(f"  Found {len(proj_labels.labels)} projected GT labels for FRONT camera")
                        if len(proj_labels.labels) > 0:
                            # Get first projected label
                            proj_label = proj_labels.labels[0]
                            proj_box_2d = proj_label.box
                            proj_id = proj_label.id
                            
                            # Find corresponding 3D box in laser_labels
                            for laser_label in frame.laser_labels:
                                if laser_label.id == proj_id:
                                    box_3d = laser_label.box
                                    print(f"  Projected label ID: {proj_id}")
                                    print(f"  3D position: [{box_3d.center_x:.2f}, {box_3d.center_y:.2f}, {box_3d.center_z:.2f}]")
                                    print(f"  2D projection (Waymo): center=({proj_box_2d.center_x:.1f}, {proj_box_2d.center_y:.1f}), size=({proj_box_2d.length:.1f}x{proj_box_2d.width:.1f})")
                                    break
                        break
            else:
                print(f"  No projected_lidar_labels found")
                
            # Compare GT boxes - CHECK camera_synced_box vs regular box!
            if len(frame.laser_labels) > 0:
                tfr_gt = frame.laser_labels[0].box
                print(f"\n  TFRecord GT 3D box (LiDAR time): [{tfr_gt.center_x:.2f}, {tfr_gt.center_y:.2f}, {tfr_gt.center_z:.2f}]")
                
                # Check if camera_synced_box exists
                if frame.laser_labels[0].camera_synced_box.ByteSize():
                    cam_sync = frame.laser_labels[0].camera_synced_box
                    print(f"  TFRecord camera_synced_box:      [{cam_sync.center_x:.2f}, {cam_sync.center_y:.2f}, {cam_sync.center_z:.2f}]")
                    offset = np.sqrt((tfr_gt.center_x - cam_sync.center_x)**2 + (tfr_gt.center_y - cam_sync.center_y)**2)
                    print(f"  → Offset between LiDAR-sync and camera-sync: {offset:.2f}m")
                else:
                    print(f"  No camera_synced_box available")
                
                if 'gt_boxes' in sample and len(sample['gt_boxes']) > 0:
                    npy_gt = sample['gt_boxes'][0]
                    print(f"  Sample GT box (from .npy):       [{npy_gt[0]:.2f}, {npy_gt[1]:.2f}, {npy_gt[2]:.2f}]")
                    dist = np.sqrt((tfr_gt.center_x - npy_gt[0])**2 + (tfr_gt.center_y - npy_gt[1])**2)
                    print(f"  → Distance: {dist:.2f}m {'✓ MATCH' if dist < 1.0 else '✗ MISMATCH!'}")
            
            # Find front camera calibration
            front_camera_calib = None
            for calib in frame.context.camera_calibrations:
                if calib.name == open_dataset.CameraName.FRONT:
                    front_camera_calib = calib
                    break
            
            print(f"Front camera calib found: {front_camera_calib is not None}")
            
            # Get front camera image (for pose)
            front_camera_image = None
            for img in frame.images:
                if img.name == open_dataset.CameraName.FRONT:
                    front_camera_image = img
                    break
            
            if front_camera_calib:
                # Project 3D detections to 2D
                projected_detections = []
                print(f"Attempting projection for {len(detections_3d)} detections...")
                for idx, detection in enumerate(detections_3d):
                    try:
                        bbox_3d = detection['bbox_3d'].tolist() if hasattr(detection['bbox_3d'], 'tolist') else detection['bbox_3d']
                        x, y = bbox_3d[0], bbox_3d[1]
                        if idx < 3:  # Print first 3
                            print(f"  Box {idx+1}: x={x:.1f}, y={y:.1f}, |y/x|={abs(y/x):.2f}, conf={detection['confidence']:.2f}")
                            print(f"    bbox_3d length: {len(bbox_3d)}, values: {bbox_3d}")
                            print(f"    Calling project_3d_to_2d...")
                        bbox_2d = project_3d_to_2d(bbox_3d, front_camera_calib, frame.pose, front_camera_image)
                        if idx < 3:
                            print(f"    Result: {bbox_2d}")
                    except Exception as e:
                        print(f"  ERROR in loop iteration {idx}: {e}")
                        import traceback
                        traceback.print_exc()
                        continue
                    
                    if bbox_2d:
                        projected_detection = {
                            'frame_id': sample['frame_id'],
                            'bbox_3d': bbox_3d,
                            'bbox_2d': bbox_2d,
                            'confidence': detection['confidence'],
                            'class': detection['class']
                        }
                        projected_detections.append(projected_detection)
                
                all_results.extend(projected_detections)
                print(f"Projected: {len(projected_detections)} detections")
    
    # Save results
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✅ PointPillars detection complete!")
    print(f"Total detections: {len(all_results)}")
    print(f"Results saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
