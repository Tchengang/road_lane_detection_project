"""
Main execution script for Lane Detection Project
"""
import os
import sys

def print_menu():
    """Display main menu"""
    print("\n" + "="*60)
    print("AUTONOMOUS VEHICLE LANE DETECTION SYSTEM")
    print("="*60)
    print("\n1. Train Model")
    print("2. Test on Image")
    print("3. Test on Video")
    print("4. Test on Webcam")
    print("5. Evaluate Model")
    print("6. View Training History")
    print("7. Exit")
    print("\n" + "-"*60)


def train_model():
    """Execute training"""
    from src.train import train_model
    train_model()


def test_image():
    """Test on single image"""
    import config
    from src.inference import LaneDetector
    
    image_path = input("Enter image path: ")
    output_path = input("Enter output path (or press Enter to display): ")
    
    if not output_path:
        output_path = None
    
    detector = LaneDetector(config.MODEL_PATH, 
                           input_size=(config.IMG_HEIGHT, config.IMG_WIDTH))
    detector.process_image(image_path, output_path)


def test_video():
    """Test on video"""
    import config
    from src.inference import LaneDetector
    
    video_path = input("Enter video path: ")
    output_path = input("Enter output path (or press Enter to display): ")
    
    if not output_path:
        output_path = None
    
    detector = LaneDetector(config.MODEL_PATH,
                           input_size=(config.IMG_HEIGHT, config.IMG_WIDTH))
    detector.process_video(video_path, output_path)


def test_webcam():
    """Test on webcam"""
    import config
    from src.inference import LaneDetector
    
    print("\nStarting webcam... Press 'q' to quit")
    
    detector = LaneDetector(config.MODEL_PATH,
                           input_size=(config.IMG_HEIGHT, config.IMG_WIDTH))
    detector.process_webcam()


def evaluate_model():
    """Evaluate model on test set"""
    import config
    import tensorflow as tf
    from src.data_loader import load_data
    
    print("\nEvaluating model on test set...")
    
    # Load test data
    X_test, y_test = load_data(
        config.TEST_IMG_DIR,
        config.TEST_MASK_DIR,
        img_size=(config.IMG_HEIGHT, config.IMG_WIDTH)
    )
    
    print(f"Test samples: {len(X_test)}")
    
    # Load model
    model = tf.keras.models.load_model(config.MODEL_PATH)
    
    # Evaluate
    results = model.evaluate(X_test, y_test, verbose=1)
    
    print("\nTest Set Metrics:")
    print("-" * 40)
    for metric_name, value in zip(model.metrics_names, results):
        print(f"{metric_name}: {value:.4f}")


def view_history():
    """View training history plot"""
    import config
    import matplotlib.pyplot as plt
    from matplotlib.image import imread
    
    history_path = os.path.join(config.RESULTS_DIR, 'training_history.png')
    
    if not os.path.exists(history_path):
        print(f"\nTraining history not found at {history_path}")
        return
    
    img = imread(history_path)
    plt.figure(figsize=(15, 10))
    plt.imshow(img)
    plt.axis('off')
    plt.title('Training History')
    plt.tight_layout()
    plt.show()


def check_setup():
    """Check if project is properly set up"""
    import config
    
    required_dirs = [
        config.DATA_DIR,
        config.MODEL_DIR,
        config.RESULTS_DIR,
        config.TRAIN_IMG_DIR,
        config.TRAIN_MASK_DIR,
        config.VAL_IMG_DIR,
        config.VAL_MASK_DIR
    ]
    
    missing_dirs = [d for d in required_dirs if not os.path.exists(d)]
    
    if missing_dirs:
        print("\n⚠️  WARNING: Missing directories:")
        for d in missing_dirs:
            print(f"  - {d}")
        print("\nPlease set up your dataset first!")
        return False
    
    # Check if training data exists
    train_images = os.listdir(config.TRAIN_IMG_DIR)
    if not train_images:
        print("\n⚠️  WARNING: No training images found!")
        print(f"Please add images to: {config.TRAIN_IMG_DIR}")
        return False
    
    print(f"\n✓ Setup looks good! Found {len(train_images)} training images")
    return True


def main():
    """Main execution loop"""
    check_setup()
    
    while True:
        print_menu()
        
        try:
            choice = input("Enter your choice (1-7): ").strip()
            
            if choice == '1':
                train_model()
            
            elif choice == '2':
                test_image()
            
            elif choice == '3':
                test_video()
            
            elif choice == '4':
                test_webcam()
            
            elif choice == '5':
                evaluate_model()
            
            elif choice == '6':
                view_history()
            
            elif choice == '7':
                print("\nExiting... Goodbye!")
                sys.exit(0)
            
            else:
                print("\n❌ Invalid choice! Please enter 1-7")
        
        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Exiting...")
            sys.exit(0)
        
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()