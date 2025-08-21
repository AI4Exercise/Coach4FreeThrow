#!/usr/bin/env python3
"""
Test script to verify FreeThrowCoach installation
"""

import sys

def test_imports():
    """Test if all required packages can be imported."""
    print("Testing package imports...")
    
    packages = [
        ("cv2", "OpenCV"),
        ("numpy", "NumPy"),
        ("torch", "PyTorch"),
        ("transformers", "Transformers"),
        ("moviepy.editor", "MoviePy"),
        ("PIL", "Pillow"),
        ("ultralytics", "Ultralytics YOLO"),
        ("supervision", "Supervision"),
        ("ffmpeg", "FFmpeg-Python"),
        ("tqdm", "tqdm")
    ]
    
    failed = []
    
    for package, name in packages:
        try:
            __import__(package)
            print(f"✅ {name} imported successfully")
        except ImportError as e:
            print(f"❌ Failed to import {name}: {e}")
            failed.append(name)
    
    return failed

def test_torch():
    """Test PyTorch installation."""
    print("\nTesting PyTorch...")
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        print(f"✅ CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✅ CUDA device: {torch.cuda.get_device_name(0)}")
    except Exception as e:
        print(f"❌ PyTorch test failed: {e}")

def test_models():
    """Test if models can be loaded."""
    print("\nTesting model availability...")
    
    # Test YOLO
    try:
        from ultralytics import YOLO
        print("✅ YOLO import successful")
        print("   Note: Models will download on first use")
    except Exception as e:
        print(f"❌ YOLO test failed: {e}")
    
    # Test Transformers
    try:
        from transformers import AutoProcessor
        print("✅ Transformers import successful")
        print("   Note: Qwen2-VL model will download on first use")
    except Exception as e:
        print(f"❌ Transformers test failed: {e}")

def test_ffmpeg():
    """Test FFmpeg availability. Returns True if FFmpeg is installed."""
    print("\nTesting FFmpeg...")
    try:
        import subprocess
        result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ FFmpeg is installed")
            ffmpeg_version = result.stdout.split('\n')[0]
            print(f"   Version: {ffmpeg_version}")
            return True
        else:
            print("❌ FFmpeg not found in PATH")
            return False
    except FileNotFoundError:
        print("❌ FFmpeg is not installed. Please install FFmpeg:")
        print("   Ubuntu/Debian: sudo apt-get install ffmpeg")
        print("   MacOS: brew install ffmpeg")
        print("   Windows: Download from https://ffmpeg.org/download.html")
        return False

def main():
    print("="*50)
    print("FreeThrowCoach Installation Test")
    print("="*50)
    
    # Test imports
    failed_imports = test_imports()
    
    # Test PyTorch
    test_torch()
    
    # Test models
    test_models()
    
    # Test FFmpeg
    ffmpeg_installed = test_ffmpeg()
    
    # Summary
    print("\n" + "="*50)
    print("Summary")
    print("="*50)
    
    has_errors = False
    
    if failed_imports:
        has_errors = True
        print(f"❌ Failed imports: {', '.join(failed_imports)}")
        print("\nPlease install missing packages:")
        print("pip install -r requirements_freethrow.txt")
    
    if not ffmpeg_installed:
        has_errors = True
        print("❌ FFmpeg is not installed!")
        print("FFmpeg is required for video processing.")
        print("Please install it using the instructions above.")
    
    if has_errors:
        print("\n❌ Some dependencies are missing. Please fix the issues above.")
        sys.exit(1)
    else:
        print("✅ All required packages and dependencies are installed!")
        print("\nYou're ready to use FreeThrowCoach!")
        print("Try: python example_usage.py your_video.mp4")

if __name__ == "__main__":
    main() 