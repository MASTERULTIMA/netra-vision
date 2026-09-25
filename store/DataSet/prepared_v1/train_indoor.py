"""
NETRA-VISION: Indoor Perception Training Script
Supports both Local GPU (NVIDIA GTX 1650) and Google Colab (Tesla T4) environments.

Experiments:
  1. Natural Baseline:    python train_indoor.py --experiment natural --epochs 50 --batch 16
  2. Balanced Intervention: python train_indoor.py --experiment balanced --epochs 50 --batch 16
"""

import argparse
import sys
from pathlib import Path

def check_environment():
    print("=" * 60)
    print("NETRA-VISION Training Environment Check")
    print("=" * 60)
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        cuda_avail = torch.cuda.is_available()
        print(f"CUDA available: {cuda_avail}")
        if cuda_avail:
            print(f"GPU device: {torch.cuda.get_device_name(0)}")
            print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
            return "cuda:0"
        else:
            print("WARNING: CUDA is NOT available! Running on CPU will be extremely slow (~35 min/epoch).")
            print("Recommendation: Use Google Colab with a free T4 GPU.")
            return "cpu"
    except ImportError:
        print("ERROR: PyTorch is not installed in this environment.")
        print("Please install PyTorch with CUDA support:")
        print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")
        print("  pip install ultralytics")
        sys.exit(1)

def run_experiment(exp_name, epochs, batch, device, cls_weight, mixup):
    from ultralytics import YOLO

    base_dir = Path(__file__).resolve().parent
    
    if exp_name == "natural":
        yaml_path = base_dir / "data_natural.yaml"
        run_name = "yolo11n_indoor_natural"
        desc = "Baseline: Natural Distribution (12,474 train images, 88.4% Chair)"
    elif exp_name == "balanced":
        yaml_path = base_dir / "data_balanced.yaml"
        run_name = "yolo11n_indoor_balanced"
        desc = "Intervention: Class-Balanced (5,706 train images, Chair-capped, minority oversampled)"
    else:
        raise ValueError(f"Unknown experiment: {exp_name}")

    print("\n" + "=" * 60)
    print(f"Starting Experiment: {exp_name.upper()}")
    print(f"Description: {desc}")
    print(f"Dataset config: {yaml_path}")
    print(f"Target epochs: {epochs}, Batch size: {batch}, Device: {device}")
    print(f"Tunable Hypotheses -> cls_weight: {cls_weight}, mixup: {mixup}")
    print("=" * 60 + "\n")

    model = YOLO("yolo11n.pt")

    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=640,
        batch=batch,
        device=device,
        workers=4 if device != "cpu" else 0,
        optimizer="auto",
        cos_lr=True,
        lr0=0.01,
        lrf=0.01,
        patience=15,
        save=True,
        project="NETRA_VISION_Experiments",
        name=run_name,
        seed=42,
        deterministic=True,
        cls=cls_weight,
        mixup=mixup,
        mosaic=1.0
    )

    print("\n" + "=" * 60)
    print(f"Experiment {exp_name.upper()} Completed!")
    print("Evaluating on identical Validation Split (Zero-Leakage Benchmark)...")
    val_results = model.val(data=str(yaml_path), split="val")
    
    print("\nEvaluating on identical Test Split (Zero-Leakage Benchmark)...")
    test_results = model.val(data=str(yaml_path), split="test")

    print("\nEvaluating on Preserved Original Test Set (Historical Benchmark)...")
    orig_test_yaml = base_dir / "data_original_test.yaml"
    orig_results = model.val(data=str(orig_test_yaml), split="test")

    print("=" * 60)
    print("All evaluations complete. Metrics saved under runs/.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLO11n Indoor Perception Models")
    parser.add_argument("--experiment", choices=["natural", "balanced"], required=True,
                        help="Choose 'natural' for baseline or 'balanced' for intervention")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs (default: 50)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--device", type=str, default=None, help="Device ('0', 'cpu', etc.)")
    parser.add_argument("--cls", type=float, default=1.0, help="Classification loss gain (default: 1.0, tunable)")
    parser.add_argument("--mixup", type=float, default=0.0, help="Mixup augmentation probability (default: 0.0, tunable)")
    
    args = parser.parse_args()

    detected_device = check_environment()
    chosen_device = args.device if args.device is not None else (0 if detected_device != "cpu" else "cpu")

    run_experiment(
        exp_name=args.experiment,
        epochs=args.epochs,
        batch=args.batch,
        device=chosen_device,
        cls_weight=args.cls,
        mixup=args.mixup
    )
