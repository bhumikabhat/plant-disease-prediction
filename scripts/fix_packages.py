import subprocess
import sys

def fix_tensorflow_installation():
    """Clean reinstall of TensorFlow and dependencies"""
    print("🔧 Fixing TensorFlow Installation")
    print("=" * 50)
    
    packages_to_remove = [
        "tensorflow", "keras", "pandas", "numpy"
    ]
    
    packages_to_install = [
        "numpy==1.24.3",
        "pandas==2.0.3", 
        "tensorflow==2.13.0"
    ]
    
    print("Step 1: Removing conflicting packages...")
    for package in packages_to_remove:
        try:
            subprocess.run([sys.executable, "-m", "pip", "uninstall", package, "-y"], 
                         check=False, capture_output=True)
            print(f"  ✅ Removed {package}")
        except:
            print(f"  ⚠️  {package} not found")
    
    print("\nStep 2: Installing compatible versions...")
    for package in packages_to_install:
        try:
            result = subprocess.run([sys.executable, "-m", "pip", "install", package], 
                                  check=True, capture_output=True, text=True)
            print(f"  ✅ Installed {package}")
        except subprocess.CalledProcessError as e:
            print(f"  ❌ Failed to install {package}: {e}")
            return False
    
    print("\nStep 3: Testing installation...")
    try:
        import tensorflow as tf
        print(f"  ✅ TensorFlow {tf.__version__} working!")
        return True
    except ImportError as e:
        print(f"  ❌ TensorFlow still not working: {e}")
        return False

if __name__ == "__main__":
    if fix_tensorflow_installation():
        print("\n🎉 TensorFlow installation fixed! Try running train_minimal.py")
    else:
        print("\n❌ Installation failed. Try manual installation:")
        print("pip install tensorflow==2.13.0")
