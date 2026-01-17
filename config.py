"""
Configuration file for Lane Detection Project
"""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# Data paths
TRAIN_IMG_DIR = os.path.join(DATA_DIR, 'images', 'train')
TRAIN_MASK_DIR = os.path.join(DATA_DIR, 'masks', 'train')
VAL_IMG_DIR = os.path.join(DATA_DIR, 'images', 'val')
VAL_MASK_DIR = os.path.join(DATA_DIR, 'masks', 'val')
TEST_IMG_DIR = os.path.join(DATA_DIR, 'images', 'test')
TEST_MASK_DIR = os.path.join(DATA_DIR, 'masks', 'test')

# Model paths
MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.h5')
CHECKPOINT_PATH = os.path.join(MODEL_DIR, 'checkpoint.h5')

# Training parameters
IMG_HEIGHT = 256
IMG_WIDTH = 256
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 1e-4

# Model parameters
NUM_CLASSES = 1  # Binary segmentation

# Augmentation
USE_AUGMENTATION = True

# Inference
CONFIDENCE_THRESHOLD = 0.5