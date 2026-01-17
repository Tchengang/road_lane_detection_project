"""
Webcam lane detection with browser-based display
Creates snapshots that can be viewed in a browser
"""
import cv2
import numpy as np
import tensorflow as tf
import config
import os
import time
from datetime import datetime

class WebcamDetectorBrowser:
    def __init__(self, model_path):
        """Initialize detector"""
        self.model = tf.keras.models.load_model(model_path)
        self.input_size = (config.IMG_HEIGHT, config.IMG_WIDTH)
        self.output_dir = "webcam_output"
        os.makedirs(self.output_dir, exist_ok=True)
        
        print(f"Model loaded from {model_path}")
        print(f"Output directory: {self.output_dir}")
        
        # Initialize webcam
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise Exception("Cannot open webcam!")
        
        print("Webcam opened successfully!")
    
    def preprocess(self, frame):
        """Preprocess frame for model input"""
        h, w = frame.shape[:2]
        resized = cv2.resize(frame, self.input_size)
        normalized = resized.astype(np.float32) / 255.0
        batched = np.expand_dims(normalized, axis=0)
        return batched, (h, w)
    
    def segment_lanes(self, frame):
        """Perform semantic segmentation"""
        processed, orig_size = self.preprocess(frame)
        prediction = self.model.predict(processed, verbose=0)[0]
        mask = (prediction > config.CONFIDENCE_THRESHOLD).astype(np.uint8) * 255
        mask = cv2.resize(mask, (orig_size[1], orig_size[0]))
        return mask.squeeze()
    
    def detect_lines(self, mask):
        """Detect lane lines using Hough Transform"""
        edges = cv2.Canny(mask, 50, 150)
        lines = cv2.HoughLinesP(edges, rho=2, theta=np.pi/180, 
                               threshold=50, minLineLength=40, maxLineGap=100)
        return lines
    
    def separate_lanes(self, lines, img_shape):
        """Separate left and right lanes"""
        left_lines, right_lines = [], []
        
        if lines is None:
            return [], []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 == 0:
                continue
            slope = (y2 - y1) / (x2 - x1)
            
            if slope < -0.5 and x1 < img_shape[1] / 2:
                left_lines.append(line[0])
            elif slope > 0.5 and x1 > img_shape[1] / 2:
                right_lines.append(line[0])
        
        return left_lines, right_lines
    
    def average_lines(self, lines, img_shape):
        """Average multiple line segments"""
        if not lines:
            return None
        
        x_coords, y_coords = [], []
        for line in lines:
            x1, y1, x2, y2 = line
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])
        
        if len(x_coords) < 2:
            return None
        
        poly = np.polyfit(y_coords, x_coords, 1)
        y1, y2 = img_shape[0], int(img_shape[0] * 0.6)
        x1, x2 = int(poly[0] * y1 + poly[1]), int(poly[0] * y2 + poly[1])
        
        return (x1, y1, x2, y2)
    
    def draw_lanes(self, frame, left_line, right_line):
        """Draw lane lines and fill area"""
        overlay = frame.copy()
        
        if left_line and right_line:
            x1_l, y1_l, x2_l, y2_l = left_line
            x1_r, y1_r, x2_r, y2_r = right_line
            
            pts = np.array([[x1_l, y1_l], [x2_l, y2_l], 
                           [x2_r, y2_r], [x1_r, y1_r]], np.int32)
            cv2.fillPoly(overlay, [pts], (0, 255, 0))
            cv2.line(overlay, (x1_l, y1_l), (x2_l, y2_l), (255, 0, 0), 8)
            cv2.line(overlay, (x1_r, y1_r), (x2_r, y2_r), (255, 0, 0), 8)
        
        return cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
    
    def process_frame(self, frame):
        """Process single frame"""
        mask = self.segment_lanes(frame)
        lines = self.detect_lines(mask)
        left_lines, right_lines = self.separate_lanes(lines, frame.shape)
        left_lane = self.average_lines(left_lines, frame.shape)
        right_lane = self.average_lines(right_lines, frame.shape)
        result = self.draw_lanes(frame, left_lane, right_lane)
        return result
    
    def run(self, duration=30, save_interval=1):
        """
        Run webcam detection and save snapshots
        
        Args:
            duration: How long to run (seconds)
            save_interval: Save a frame every N seconds
        """
        print("\n" + "="*60)
        print("WEBCAM LANE DETECTION - BROWSER MODE")
        print("="*60)
        print(f"Running for {duration} seconds...")
        print(f"Saving frames every {save_interval} second(s)")
        print(f"View results in: {self.output_dir}/")
        print("Press Ctrl+C to stop early")
        print()
        
        start_time = time.time()
        last_save = 0
        frame_count = 0
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Error: Cannot read from webcam")
                    break
                
                current_time = time.time()
                elapsed = current_time - start_time
                
                # Process frame
                result = self.process_frame(frame)
                
                # Save frame at intervals
                if elapsed - last_save >= save_interval:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"frame_{timestamp}.jpg"
                    filepath = os.path.join(self.output_dir, filename)
                    cv2.imwrite(filepath, result)
                    print(f"[{elapsed:.1f}s] Saved: {filename}")
                    last_save = elapsed
                
                frame_count += 1
                
                # Check if duration reached
                if elapsed >= duration:
                    print(f"\nCompleted! Processed {frame_count} frames")
                    break
                
                # Small delay
                time.sleep(0.03)  # ~30 fps
        
        except KeyboardInterrupt:
            print(f"\nStopped by user. Processed {frame_count} frames")
        
        finally:
            self.cap.release()
            print(f"\nResults saved in: {os.path.abspath(self.output_dir)}")
            print("Open the images in your browser or image viewer!")
    
    def __del__(self):
        """Cleanup"""
        if hasattr(self, 'cap'):
            self.cap.release()


if __name__ == "__main__":
    model_path = config.MODEL_PATH
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first")
        exit(1)
    
    try:
        detector = WebcamDetectorBrowser(model_path)
        
        # Run for 30 seconds, save frame every 2 seconds
        detector.run(duration=30, save_interval=2)
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()