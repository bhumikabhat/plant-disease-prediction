import sys
import subprocess
import importlib.util

def check_and_fix_tensorflow():
    """Check TensorFlow installation and provide fixes"""
    print("🔧 TensorFlow Installation Diagnostics")
    print("=" * 50)
    
    # Check Python version
    python_version = sys.version_info
    print(f"Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version >= (3, 12):
        print("⚠️  WARNING: Python 3.12+ may have TensorFlow compatibility issues")
        print("   Consider using Python 3.9-3.11 for better compatibility")
    
    # Check if TensorFlow is installed
    tf_spec = importlib.util.find_spec("tensorflow")
    if tf_spec is None:
        print("❌ TensorFlow not found. Installing...")
        subprocess.run([sys.executable, "-m", "pip", "install", "tensorflow==2.13.0"])
    else:
        print("✅ TensorFlow found")
        
        # Try to import and check version
        try:
            import tensorflow as tf
            print(f"✅ TensorFlow version: {tf.__version__}")
            
            # Test basic functionality
            print("🧪 Testing TensorFlow functionality...")
            test_tensor = tf.constant([1, 2, 3])
            print(f"✅ Basic tensor operations work: {test_tensor}")
            
        except Exception as e:
            print(f"❌ TensorFlow import failed: {str(e)}")
            print("\n🔧 Attempting to fix...")
            
            # Uninstall and reinstall TensorFlow
            print("Uninstalling current TensorFlow...")
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "tensorflow", "-y"])
            
            print("Installing TensorFlow 2.13.0 (stable version)...")
            subprocess.run([sys.executable, "-m", "pip", "install", "tensorflow==2.13.0"])
            
            print("Installing additional dependencies...")
            subprocess.run([sys.executable, "-m", "pip", "install", "tensorflow-intel==2.13.0"])
    
    print("\n🚀 Next steps:")
    print("1. Restart your terminal/command prompt")
    print("2. Try running: python scripts/train_cnn.py")
    print("3. If issues persist, try: python scripts/train_simple.py")

if __name__ == "__main__":
    check_and_fix_tensorflow()
