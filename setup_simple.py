#!/usr/bin/env python3
"""
Simple setup script for Barista Performance Tracking System
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e.stderr}")
        return False

def install_dependencies():
    """Install required dependencies"""
    print("📦 Installing dependencies...")
    
    commands = [
        ("pip3 install -r requirements.txt", "Installing core dependencies"),
        ("pip3 install lap cython-bbox", "Installing tracking dependencies"),
    ]
    
    success = True
    for command, description in commands:
        if not run_command(command, description):
            success = False
    
    return success

def install_trackers():
    """Install tracking algorithms"""
    print("\n🔧 Installing tracking algorithms...")
    
    # Try ByteTrack first (easier to install)
    if run_command("pip3 install git+https://github.com/ifzhang/ByteTrack.git", "Installing ByteTrack"):
        print("✅ ByteTrack installed successfully")
        return True
    
    # Try BoT-SORT as fallback
    if run_command("pip3 install git+https://github.com/nirantari/BOT-SORT.git", "Installing BoT-SORT"):
        print("✅ BoT-SORT installed successfully")
        return True
    
    print("⚠️ Could not install tracking algorithms automatically")
    print("Please install manually:")
    print("pip3 install git+https://github.com/ifzhang/ByteTrack.git")
    return False

def test_installation():
    """Test the installation"""
    print("\n🧪 Testing installation...")
    
    try:
        import cv2
        import numpy as np
        import torch
        from ultralytics import YOLO
        print("✅ Core dependencies working")
        
        # Test tracking algorithms
        try:
            from byte_tracker import BYTETracker
            print("✅ ByteTrack available")
            return True
        except ImportError:
            pass
        
        try:
            from bot_sort import BoTSORT
            print("✅ BoT-SORT available")
            return True
        except ImportError:
            pass
        
        print("⚠️ No tracking algorithms available")
        return False
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def main():
    """Main setup function"""
    print("☕ Simple Barista Performance Tracking Setup")
    print("=" * 45)
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Setup failed at dependency installation")
        return
    
    # Install trackers
    install_trackers()
    
    # Test installation
    if test_installation():
        print("\n🎉 Setup completed successfully!")
        print("\nUsage:")
        print("python3 simple_tracker.py --tracker auto")
        print("python3 simple_tracker.py --tracker byte_track")
        print("python3 simple_tracker.py --tracker bot_sort")
    else:
        print("\n⚠️ Setup completed with warnings")
        print("Some features may not work properly")

if __name__ == "__main__":
    main()
