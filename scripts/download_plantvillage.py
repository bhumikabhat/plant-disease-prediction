"""
Helper script to download PlantVillage dataset from Kaggle.
Requires kaggle API setup: pip install kaggle
"""

import os
import zipfile
import shutil
from pathlib import Path
from config import DATA_ROOT


def download_from_kaggle():
    """Download PlantVillage dataset using Kaggle API."""
    try:
        import kaggle
        print("Downloading PlantVillage dataset from Kaggle...")
        
        # Download dataset
        kaggle.api.dataset_download_files(
            'abdallahalidev/plantvillage-dataset',
            path='temp_download',
            unzip=True
        )
        
        # Move relevant folders to our data directory
        source_path = Path('temp_download/PlantVillage')
        if source_path.exists():
            print("Extracting class folders...")
            for class_folder in source_path.iterdir():
                if class_folder.is_dir():
                    dest_folder = DATA_ROOT / class_folder.name
                    if dest_folder.exists():
                        shutil.rmtree(dest_folder)
                    shutil.move(str(class_folder), str(dest_folder))
                    print(f"✓ Moved {class_folder.name}")
        
        # Cleanup
        shutil.rmtree('temp_download', ignore_errors=True)
        print("✅ Download complete!")
        
    except ImportError:
        print("❌ Kaggle API not installed. Install with: pip install kaggle")
        print("Then setup your API credentials: https://github.com/Kaggle/kaggle-api")
    except Exception as e:
        print(f"❌ Error downloading: {e}")
        print("Manual download instructions:")
        print("1. Go to: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset")
        print("2. Download and extract to:", DATA_ROOT.absolute())

def select_classes(classes_to_keep):
    """Keep only specified classes, remove others."""
    print(f"Selecting {len(classes_to_keep)} classes...")
    
    for class_folder in DATA_ROOT.iterdir():
        if class_folder.is_dir():
            if class_folder.name not in classes_to_keep:
                print(f"Removing {class_folder.name}")
                shutil.rmtree(class_folder)
            else:
                print(f"✓ Keeping {class_folder.name}")

def main():
    """Main download function."""
    print("🌱 PlantVillage Dataset Downloader")
    print("=" * 40)
    
    # Create data directory
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    
    # Download dataset
    download_from_kaggle()
    
    # Optional: Select only specific classes
    recommended_classes = [
        "Tomato___Early_blight",
        "Tomato___Late_blight", 
        "Tomato___Septoria_leaf_spot",
        "Tomato___Leaf_Mold",
        "Tomato___healthy"
    ]
    
    response = input(f"\nKeep only recommended 5 tomato classes? (y/n): ")
    if response.lower() == 'y':
        select_classes(recommended_classes)
    
    print(f"\n✅ Ready for training!")
    print(f"Run: python scripts/data_prep.py")

if __name__ == "__main__":
    main()
