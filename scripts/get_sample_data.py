import requests
import zipfile
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from scripts.config import DATA_ROOT

def download_sample_images():
    """Download a small sample of PlantVillage images for testing"""
    
    print("🌱 Downloading sample PlantVillage images...")
    
    # Create class directories
    classes = [
        "Tomato___Early_blight",
        "Tomato___healthy", 
        "Tomato___Late_blight",
        "Tomato___Leaf_Mold",
        "Tomato___Septoria_leaf_spot"
    ]
    
    for class_name in classes:
        class_dir = DATA_ROOT / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {class_dir}")
    
    print("\n📋 MANUAL SETUP REQUIRED:")
    print("1. Go to: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset")
    print("2. Download the dataset (you may need to create a Kaggle account)")
    print("3. Extract the zip file")
    print("4. Copy images from these folders to your project:")
    print()
    
    for class_name in classes:
        print(f"   From: PlantVillage/color/{class_name}/")
        print(f"   To:   {DATA_ROOT}/{class_name}/")
        print(f"   (Copy 50-100 images per class)")
        print()
    
    print("5. Run: python scripts/data_prep.py")
    print("\n✅ Directory structure created successfully!")

if __name__ == "__main__":
    download_sample_images()
