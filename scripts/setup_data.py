"""
Setup script to create directory structure and download sample PlantVillage data.
Run this first to prepare your environment.
"""

import os
import requests
from pathlib import Path
from config import DATA_ROOT, PREPARED_ROOT, ARTIFACTS_DIR

def create_directories():
    """Create necessary directory structure."""
    print("Creating directory structure...")
    
    # Create main directories
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    PREPARED_ROOT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories for prepared data
    for split in ['train', 'val', 'test']:
        (PREPARED_ROOT / split).mkdir(exist_ok=True)
    
    print(f"✓ Created {DATA_ROOT}")
    print(f"✓ Created {PREPARED_ROOT}")
    print(f"✓ Created {ARTIFACTS_DIR}")

def create_sample_classes():
    """Create sample class directories for recommended tomato diseases."""
    recommended_classes = [
        "Tomato___Early_blight",
        "Tomato___Late_blight", 
        "Tomato___Septoria_leaf_spot",
        "Tomato___Leaf_Mold",
        "Tomato___healthy"
    ]
    
    print("\nCreating sample class directories...")
    for class_name in recommended_classes:
        class_dir = DATA_ROOT / class_name
        class_dir.mkdir(exist_ok=True)
        print(f"✓ Created {class_dir}")
    
    return recommended_classes

def download_sample_images():
    """Download a few sample images for testing (placeholder implementation)."""
    print("\nTo get PlantVillage dataset:")
    print("1. Visit: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset")
    print("2. Download the dataset")
    print("3. Extract and copy class folders to:", DATA_ROOT.absolute())
    print("\nAlternatively, you can:")
    print("- Search for 'PlantVillage dataset' on Google")
    print("- Use any plant disease images organized in class folders")
    print("- Each class folder should contain 50+ images for good training")

def main():
    """Main setup function."""
    print("🌱 Plant Disease Detection - Data Setup")
    print("=" * 50)
    
    create_directories()
    classes = create_sample_classes()
    download_sample_images()
    
    print(f"\n✅ Setup complete!")
    print(f"\nNext steps:")
    print(f"1. Add images to class folders in: {DATA_ROOT.absolute()}")
    print(f"2. Run: python scripts/data_prep.py")
    print(f"3. Run: python scripts/train_cnn.py")
    
    print(f"\nRecommended classes created:")
    for cls in classes:
        print(f"  - {cls}")

if __name__ == "__main__":
    main()
