#!/usr/bin/env python3
"""
Comprehensive testing script for Lane Detection System
Tests all major features: training, inference, evaluation
"""

import os
import sys
import time
import config
from src.train import train_model
from src.inference import LaneDetector
from src.data_loader import load_data
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib.image import imread

def test_setup():
    """Test project setup"""
    print("="*60)
    print("TESTING PROJECT SETUP")
    print("="*60)

    required_dirs = [
        config.DATA_DIR,
        config.MODEL_DIR,
        config.RESULTS_DIR,
        config.TRAIN_IMG_DIR,
        config.TRAIN_MASK_DIR,
        config.VAL_IMG_DIR,
        config.VAL_MASK_DIR,
        config.TEST_IMG_DIR,
        config.TEST_MASK_DIR
    ]

    missing_dirs = [d for d in required_dirs if not os.path.exists(d)]

    if missing_dirs:
        print("❌ FAIL: Missing directories:")
        for d in missing_dirs:
            print(f"  - {d}")
        return False

    # Check training data
    train_images = os.listdir(config.TRAIN_IMG_DIR)
    if not train_images:
        print("❌ FAIL: No training images found!")
        return False

    print(f"✅ PASS: Found {len(train_images)} training images")

    # Check if model exists
    if os.path.exists(config.MODEL_PATH):
        print("✅ PASS: Pre-trained model found")
    else:
        print("⚠️  WARN: No pre-trained model found (will need training)")

    return True

def test_data_loading():
    """Test data loading functionality"""
    print("\n" + "="*60)
    print("TESTING DATA LOADING")
    print("="*60)

    try:
        # Test training data
        X_train, y_train = load_data(
            config.TRAIN_IMG_DIR,
            config.TRAIN_MASK_DIR,
            img_size=(config.IMG_HEIGHT, config.IMG_WIDTH)
        )
        print(f"✅ PASS: Training data loaded - {len(X_train)} samples")

        # Test validation data
        X_val, y_val = load_data(
            config.VAL_IMG_DIR,
            config.VAL_MASK_DIR,
            img_size=(config.IMG_HEIGHT, config.IMG_WIDTH)
        )
        print(f"✅ PASS: Validation data loaded - {len(X_val)} samples")

        # Test test data
        X_test, y_test = load_data(
            config.TEST_IMG_DIR,
            config.TEST_MASK_DIR,
            img_size=(config.IMG_HEIGHT, config.IMG_WIDTH)
        )
        print(f"✅ PASS: Test data loaded - {len(X_test)} samples")

        return True

    except Exception as e:
        print(f"❌ FAIL: Data loading error - {str(e)}")
        return False

def test_model_training():
    """Test model training"""
    print("\n" + "="*60)
    print("TESTING MODEL TRAINING")
    print("="*60)

    try:
        print("Starting model training...")
        start_time = time.time()

        # Run training for a few epochs to test
        train_model(epochs=2)  # Limited epochs for testing

        end_time = time.time()
        training_time = end_time - start_time

        print(f"Training completed in {training_time:.2f} seconds")
        # Check if model was saved
        if os.path.exists(config.MODEL_PATH):
            print("✅ PASS: Model saved successfully")
        else:
            print("❌ FAIL: Model not saved")
            return False

        # Check if training history was saved
        history_path = os.path.join(config.RESULTS_DIR, 'training_history.png')
        if os.path.exists(history_path):
            print("✅ PASS: Training history plot saved")
        else:
            print("❌ FAIL: Training history not saved")
            return False

        return True

    except Exception as e:
        print(f"❌ FAIL: Training error - {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_inference():
    """Test inference on image"""
    print("\n" + "="*60)
    print("TESTING INFERENCE")
    print("="*60)

    try:
        # Initialize detector
        detector = LaneDetector(config.MODEL_PATH,
                               input_size=(config.IMG_HEIGHT, config.IMG_WIDTH))

        # Test on a sample image
        test_images = os.listdir(config.TEST_IMG_DIR)
        if not test_images:
            print("❌ FAIL: No test images available")
            return False

        test_image_path = os.path.join(config.TEST_IMG_DIR, test_images[0])
        output_path = os.path.join(config.RESULTS_DIR, 'test_inference_result.jpg')

        print(f"Testing inference on: {test_image_path}")
        detector.process_image(test_image_path, output_path)

        if os.path.exists(output_path):
            print("✅ PASS: Image inference completed, result saved")
        else:
            print("❌ FAIL: Image inference failed")
            return False

        return True

    except Exception as e:
        print(f"❌ FAIL: Inference error - {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_evaluation():
    """Test model evaluation"""
    print("\n" + "="*60)
    print("TESTING MODEL EVALUATION")
    print("="*60)

    try:
        # Load test data
        X_test, y_test = load_data(
            config.TEST_IMG_DIR,
            config.TEST_MASK_DIR,
            img_size=(config.IMG_HEIGHT, config.IMG_WIDTH)
        )

        if len(X_test) == 0:
            print("❌ FAIL: No test data available")
            return False

        print(f"Evaluating on {len(X_test)} test samples...")

        # Load model
        model = tf.keras.models.load_model(config.MODEL_PATH)

        # Evaluate
        results = model.evaluate(X_test, y_test, verbose=1)

        print("\nTest Set Metrics:")
        print("-" * 40)
        for metric_name, value in zip(model.metrics_names, results):
            print(f"{metric_name}: {value:.4f}")
        print("✅ PASS: Model evaluation completed")
        return True

    except Exception as e:
        print(f"❌ FAIL: Evaluation error - {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_training_history():
    """Test training history visualization"""
    print("\n" + "="*60)
    print("TESTING TRAINING HISTORY VIEW")
    print("="*60)

    try:
        history_path = os.path.join(config.RESULTS_DIR, 'training_history.png')

        if not os.path.exists(history_path):
            print("❌ FAIL: Training history plot not found")
            return False

        # Try to load and display (will work in non-interactive mode)
        img = imread(history_path)
        print(f"✅ PASS: Training history loaded successfully (shape: {img.shape})")

        return True

    except Exception as e:
        print(f"❌ FAIL: History view error - {str(e)}")
        return False

def run_all_tests():
    """Run comprehensive testing suite"""
    print("🚀 STARTING COMPREHENSIVE TESTING SUITE")
    print("Lane Detection System - Thorough Testing")
    print("="*60)

    test_results = []

    # Test setup
    test_results.append(("Setup Check", test_setup()))

    # Test data loading
    test_results.append(("Data Loading", test_data_loading()))

    # Test training (only if no model exists)
    if not os.path.exists(config.MODEL_PATH):
        test_results.append(("Model Training", test_model_training()))
    else:
        print("\n⏭️  SKIPPING: Model training (pre-trained model exists)")

    # Test inference
    test_results.append(("Inference", test_inference()))

    # Test evaluation
    test_results.append(("Evaluation", test_evaluation()))

    # Test history view
    test_results.append(("Training History", test_training_history()))

    # Summary
    print("\n" + "="*60)
    print("TESTING SUMMARY")
    print("="*60)

    passed = 0
    total = len(test_results)
    for test_name, result in test_results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:<20} {status}")
        if result:
            passed += 1

    print(f"\nOverall: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 ALL TESTS PASSED! System is working correctly.")
        return True
    else:
        print("⚠️  SOME TESTS FAILED. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
