"""
Train YOLOv8 model on the barista tracking dataset
Uses the best dataset (v27i) with 4,939 images
"""

import os
import yaml
from ultralytics import YOLO
import torch
import shutil
from pathlib import Path

def prepare_dataset(dataset_path: str, target_path: str = "dataset"):
    """Prepare dataset for training by copying and organizing files"""
    print(f"Preparing dataset from {dataset_path}")
    
    # Create target directory structure
    os.makedirs(f"{target_path}/images/train", exist_ok=True)
    os.makedirs(f"{target_path}/images/val", exist_ok=True)
    os.makedirs(f"{target_path}/images/test", exist_ok=True)
    os.makedirs(f"{target_path}/labels/train", exist_ok=True)
    os.makedirs(f"{target_path}/labels/val", exist_ok=True)
    os.makedirs(f"{target_path}/labels/test", exist_ok=True)
    
    # Copy images and labels
    for split in ['train', 'valid', 'test']:
        src_images = f"{dataset_path}/{split}/images"
        src_labels = f"{dataset_path}/{split}/labels"
        
        if split == 'valid':
            dst_split = 'val'
        else:
            dst_split = split
            
        if os.path.exists(src_images):
            print(f"Copying {split} images...")
            for img_file in os.listdir(src_images):
                if img_file.endswith(('.jpg', '.jpeg', '.png')):
                    shutil.copy2(f"{src_images}/{img_file}", f"{target_path}/images/{dst_split}/")
        
        if os.path.exists(src_labels):
            print(f"Copying {split} labels...")
            for label_file in os.listdir(src_labels):
                if label_file.endswith('.txt'):
                    shutil.copy2(f"{src_labels}/{label_file}", f"{target_path}/labels/{dst_split}/")
    
    # Create data.yaml file
    data_config = {
        'path': os.path.abspath(target_path),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': 3,
        'names': ['coffee_cup', 'left_side', 'serving_table']
    }
    
    with open(f"{target_path}/data.yaml", 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False)
    
    print(f"Dataset prepared at {target_path}")
    return f"{target_path}/data.yaml"

def train_model(data_yaml: str, epochs: int = 100, imgsz: int = 640, batch_size: int = 16):
    """Train YOLOv8 model on the dataset"""
    print("Starting YOLOv8 training...")
    
    # Initialize model
    model = YOLO('yolov8n.pt')  # Start with nano version for speed
    
    # Train the model
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device='auto',  # Use GPU if available
        project='barista_tracking',
        name='yolov8_barista',
        save=True,
        save_period=10,  # Save checkpoint every 10 epochs
        patience=20,     # Early stopping patience
        optimizer='AdamW',
        lr0=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
        cos_lr=True,
        close_mosaic=10,
        resume=False,
        amp=True,        # Automatic Mixed Precision
        fraction=1.0,   # Use full dataset
        profile=False,
        freeze=None,    # Don't freeze any layers
        multi_scale=False,
        overlap_mask=True,
        mask_ratio=4,
        drop_path=0.0,
        copy_paste=0.0,
        auto_augment='randaugment',
        erasing=0.4,
        crop_fraction=1.0
    )
    
    print("Training completed!")
    return results

def validate_model(model_path: str, data_yaml: str):
    """Validate the trained model"""
    print("Validating trained model...")
    
    model = YOLO(model_path)
    results = model.val(data=data_yaml, split='val')
    
    print(f"Validation mAP50: {results.box.map50:.4f}")
    print(f"Validation mAP50-95: {results.box.map:.4f}")
    
    return results

def main():
    """Main training function"""
    # Dataset configuration
    best_dataset = "Camera_Coffee_Tracker.v27i.yolov8"
    dataset_path = f"/Applications/TH/MLAD/{best_dataset}"
    
    print("=== Barista Performance Tracking - YOLO Training ===")
    print(f"Using dataset: {best_dataset} (4,939 images)")
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        return
    
    # Prepare dataset
    data_yaml = prepare_dataset(dataset_path)
    
    # Training parameters
    epochs = 100
    imgsz = 640
    batch_size = 16
    
    # Check GPU availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    if device == 'cpu':
        print("Warning: Training on CPU will be very slow. Consider using GPU.")
        batch_size = 4  # Reduce batch size for CPU
    
    # Train model
    print(f"\nTraining parameters:")
    print(f"- Epochs: {epochs}")
    print(f"- Image size: {imgsz}")
    print(f"- Batch size: {batch_size}")
    print(f"- Device: {device}")
    
    results = train_model(data_yaml, epochs, imgsz, batch_size)
    
    # Get the best model path
    best_model_path = "barista_tracking/yolov8_barista/weights/best.pt"
    
    if os.path.exists(best_model_path):
        print(f"\nBest model saved at: {best_model_path}")
        
        # Validate model
        val_results = validate_model(best_model_path, data_yaml)
        
        print("\n=== Training Summary ===")
        print(f"Best model: {best_model_path}")
        print(f"Validation mAP50: {val_results.box.map50:.4f}")
        print(f"Validation mAP50-95: {val_results.box.map:.4f}")
        
        # Copy best model to main directory
        shutil.copy2(best_model_path, "best_barista_model.pt")
        print("Best model copied to: best_barista_model.pt")
        
    else:
        print("Error: Best model not found after training")

if __name__ == "__main__":
    main()
