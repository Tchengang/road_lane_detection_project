"""
Generate a small synthetic dataset for testing
"""
import cv2
import numpy as np
import os

def generate_lane_image(width=640, height=480):
    """Generate a synthetic road image with lanes"""
    # Create black background
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Add gray road
    road_color = (80, 80, 80)
    cv2.rectangle(img, (0, height//3), (width, height), road_color, -1)
    
    # Add some texture/noise to road
    noise = np.random.randint(-20, 20, (height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Define lane positions
    left_lane_x = width // 3
    right_lane_x = 2 * width // 3
    center_lane_x = width // 2
    
    # Draw left lane (white solid)
    cv2.line(img, (left_lane_x, height), (left_lane_x - 50, height//3), (255, 255, 255), 8)
    
    # Draw right lane (white solid)
    cv2.line(img, (right_lane_x, height), (right_lane_x + 50, height//3), (255, 255, 255), 8)
    
    # Draw center dashed lane (yellow)
    dash_length = 30
    gap_length = 20
    y_start = height
    while y_start > height//3:
        y_end = max(y_start - dash_length, height//3)
        x_start = center_lane_x + int((y_start - height) * 0.05)
        x_end = center_lane_x + int((y_end - height) * 0.05)
        cv2.line(img, (x_start, y_start), (x_end, y_end), (0, 255, 255), 6)
        y_start -= (dash_length + gap_length)
    
    return img

def generate_lane_mask(width=640, height=480):
    """Generate binary mask for lanes"""
    # Create black background
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # Define lane positions
    left_lane_x = width // 3
    right_lane_x = 2 * width // 3
    center_lane_x = width // 2
    
    # Draw left lane (white)
    cv2.line(mask, (left_lane_x, height), (left_lane_x - 50, height//3), 255, 15)
    
    # Draw right lane (white)
    cv2.line(mask, (right_lane_x, height), (right_lane_x + 50, height//3), 255, 15)
    
    # Draw center dashed lane
    dash_length = 30
    gap_length = 20
    y_start = height
    while y_start > height//3:
        y_end = max(y_start - dash_length, height//3)
        x_start = center_lane_x + int((y_start - height) * 0.05)
        x_end = center_lane_x + int((y_end - height) * 0.05)
        cv2.line(mask, (x_start, y_start), (x_end, y_end), 255, 12)
        y_start -= (dash_length + gap_length)
    
    return mask

def generate_dataset(output_dir='data', num_samples=100):
    """
    Generate synthetic dataset
    
    Args:
        output_dir: Output directory
        num_samples: Number of images to generate
    """
    # Create directories
    train_img_dir = os.path.join(output_dir, 'images', 'train')
    train_mask_dir = os.path.join(output_dir, 'masks', 'train')
    val_img_dir = os.path.join(output_dir, 'images', 'val')
    val_mask_dir = os.path.join(output_dir, 'masks', 'val')
    test_img_dir = os.path.join(output_dir, 'images', 'test')
    test_mask_dir = os.path.join(output_dir, 'masks', 'test')
    
    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(train_mask_dir, exist_ok=True)
    os.makedirs(val_img_dir, exist_ok=True)
    os.makedirs(val_mask_dir, exist_ok=True)
    os.makedirs(test_img_dir, exist_ok=True)
    os.makedirs(test_mask_dir, exist_ok=True)
    
    print(f"Generating {num_samples} synthetic lane images...")
    
    # Split: 70% train, 15% val, 15% test
    train_samples = int(num_samples * 0.7)
    val_samples = int(num_samples * 0.15)
    test_samples = num_samples - train_samples - val_samples
    
    # Generate training set
    print(f"Generating {train_samples} training samples...")
    for i in range(train_samples):
        img = generate_lane_image()
        mask = generate_lane_mask()
        
        # Add random variations
        if np.random.random() > 0.5:
            # Shift lanes slightly
            shift = np.random.randint(-30, 30)
            M = np.float32([[1, 0, shift], [0, 1, 0]])
            img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
            mask = cv2.warpAffine(mask, M, (mask.shape[1], mask.shape[0]))
        
        # Adjust brightness randomly
        brightness = np.random.randint(-50, 50)
        img = np.clip(img.astype(np.int16) + brightness, 0, 255).astype(np.uint8)
        
        cv2.imwrite(os.path.join(train_img_dir, f'lane_{i:04d}.png'), img)
        cv2.imwrite(os.path.join(train_mask_dir, f'lane_{i:04d}.png'), mask)
    
    # Generate validation set
    print(f"Generating {val_samples} validation samples...")
    for i in range(val_samples):
        img = generate_lane_image()
        mask = generate_lane_mask()
        cv2.imwrite(os.path.join(val_img_dir, f'lane_{i:04d}.png'), img)
        cv2.imwrite(os.path.join(val_mask_dir, f'lane_{i:04d}.png'), mask)
    
    # Generate test set
    print(f"Generating {test_samples} test samples...")
    for i in range(test_samples):
        img = generate_lane_image()
        mask = generate_lane_mask()
        cv2.imwrite(os.path.join(test_img_dir, f'lane_{i:04d}.png'), img)
        cv2.imwrite(os.path.join(test_mask_dir, f'lane_{i:04d}.png'), mask)
    
    print("\n" + "="*60)
    print("Dataset generated successfully!")
    print("="*60)
    print(f"Training samples: {train_samples}")
    print(f"Validation samples: {val_samples}")
    print(f"Test samples: {test_samples}")
    print(f"Total samples: {num_samples}")
    print("\nYou can now run: python main.py")

if __name__ == "__main__":
    generate_dataset(output_dir='data', num_samples=200)