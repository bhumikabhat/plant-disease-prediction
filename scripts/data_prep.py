import argparse
import shutil
import sys
from pathlib import Path
from typing import List

sys.path.append(str(Path(__file__).parent.parent))

from sklearn.model_selection import train_test_split

from scripts.config import DATA_ROOT, PREPARED_ROOT, IMG_SIZE, COLOR_MODE, SEED, TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT, NORMALIZATION_JSON
from scripts.utils_images import list_class_dirs, list_images_in_dir, compute_channel_stats, save_json

def copy_files(files: List[Path], dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in files:
        out = dst_dir / p.name
        shutil.copy2(p, out)

def main(selected_classes: List[str] = None):
    assert abs((TRAIN_SPLIT + VAL_SPLIT + TEST_SPLIT) - 1.0) < 1e-6, "Splits must sum to 1.0"
    PREPARED_ROOT.mkdir(parents=True, exist_ok=True)

    class_dirs = list_class_dirs(DATA_ROOT)
    class_names = [d.name for d in class_dirs]
    if selected_classes:
        class_dirs = [d for d in class_dirs if d.name in selected_classes]
        class_names = [d.name for d in class_dirs]
        if len(class_dirs) < 2:
            raise ValueError("Please select at least two classes")

    print(f"Using classes: {class_names}")

    if not class_dirs:
        print(f"\n❌ ERROR: No class directories found in {DATA_ROOT}")
        print("Please create class folders and add images:")
        print("  data/plantvillage_selected/Tomato___Early_blight/")
        print("  data/plantvillage_selected/Tomato___healthy/")
        print("  data/plantvillage_selected/Tomato___Late_blight/")
        print("  data/plantvillage_selected/Tomato___Leaf_Mold/")
        print("  data/plantvillage_selected/Tomato___Septoria_leaf_spot/")
        print("\nDownload PlantVillage dataset from:")
        print("  https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset")
        return

    # Gather all images with labels
    X_paths = []
    y_labels = []
    for idx, d in enumerate(class_dirs):
        imgs = list_images_in_dir(d)
        X_paths.extend(imgs)
        y_labels.extend([d.name] * len(imgs))
        print(f"  {d.name}: {len(imgs)} images")

    if len(X_paths) == 0:
        print(f"\n❌ ERROR: No images found in any class directories!")
        print("Please add .jpg, .jpeg, or .png images to your class folders:")
        for d in class_dirs:
            print(f"  {d}")
        print("\nDownload PlantVillage dataset from:")
        print("  https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset")
        return

    print(f"\nTotal images found: {len(X_paths)}")

    # First split train vs temp (val+test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_paths, y_labels, test_size=(1.0 - TRAIN_SPLIT), random_state=SEED, stratify=y_labels
    )
    # Split temp into val and test by relative ratios
    rel_test = TEST_SPLIT / (VAL_SPLIT + TEST_SPLIT)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=rel_test, random_state=SEED, stratify=y_temp
    )

    print(f"\nCopying files to prepared dataset...")
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    total_files = len(X_train) + len(X_val) + len(X_test)
    copied_count = 0
    
    # Copy files into prepared folders
    for subset, Xs, ys in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        print(f"\nCopying {subset} set ({len(Xs)} files)...")
        for i, (p, label) in enumerate(zip(Xs, ys)):
            copy_files([p], PREPARED_ROOT / subset / label)
            copied_count += 1
            
            # Show progress every 100 files
            if (i + 1) % 100 == 0 or (i + 1) == len(Xs):
                progress = (copied_count / total_files) * 100
                print(f"  Progress: {copied_count}/{total_files} ({progress:.1f}%) - {subset}: {i+1}/{len(Xs)}")

    print(f"\n✅ Successfully copied all {total_files} files!")

    # Compute normalization stats on train set only
    print("\nComputing channel statistics for normalization...")
    train_imgs = []
    for cls in class_names:
        train_imgs += list_images_in_dir(PREPARED_ROOT / "train" / cls)
    stats = compute_channel_stats(train_imgs, IMG_SIZE, COLOR_MODE)
    print(f"Channel mean: {stats['mean']}\nChannel std: {stats['std']}")
    save_json(stats, NORMALIZATION_JSON)
    print(f"\n✅ Successfully prepared dataset at: {PREPARED_ROOT.resolve()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare dataset from class-per-folder directory.")
    parser.add_argument("--classes", nargs="*", help="Optional subset of class folder names to include (4-5 recommended).")
    args = parser.parse_args()
    main(args.classes)
