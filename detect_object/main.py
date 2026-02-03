# using numpy and pil

from PIL import Image as image
import numpy as np
import os

"""
Phase 1: Data Preparation
"""

# load dataset
TRAINING_PATH = 'data/training_data/'
TESTING_PATH = 'data/testing_data/'

# Read RGB Images
def read_images(base_path):
    """Read all images from subdirectories and return them with labels."""
    images = []
    labels = []
    
    # Collect all category based on subdirectories
    for category in os.listdir(base_path):
        category_path = os.path.join(base_path, category)
        
        if not os.path.isdir(category_path):
            continue
        
        print(f"Loading images from {category}...")
        
        # Read all images in this category
        for filename in os.listdir(category_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                file_path = os.path.join(category_path, filename)
                
                try:
                    with image.open(file_path) as img:
                        img = img.convert('RGB')
                        img_array = np.array(img)
                        images.append(img_array)
                        labels.append(category)
                        print(f"  Loaded: {filename} - Shape: {img_array.shape}")
                except Exception as e:
                    print(f"  Error loading {filename}: {e}")
    
    return np.array(images, dtype=object), np.array(labels)
    
def get_image_info(images, labels):
    """Display information about loaded images."""
    print(f"\nTotal images loaded: {len(images)}")
    
    # Count images per category
    unique_labels, counts = np.unique(labels, return_counts=True)
    print("\nImages per category:")
    for label, count in zip(unique_labels, counts):
        print(f"  {label}: {count}")
    
    # Display shapes
    print("\nImage shapes:")
    for i, (img, label) in enumerate(zip(images, labels)):
        print(f"  Image {i+1} ({label}): {img.shape}")
        
# Preprocessing / Resize all images to the same dimensions
def preprocess(img_list, target_size=(64, 64)):
    processed_images = []
    for img_array in img_list:
        # Convert back to PIL to use its high-quality resizing
        img = image.fromarray(img_array)
        img = img.resize(target_size)
        
        # Back to numpy and Normalize to [0, 1]
        img_np = np.array(img) / 255.0
        processed_images.append(img_np)
    
    # Now they are all the same shape, we can stack them!
    return np.array(processed_images)

# One-Hot Encoding:  Convert labels into numerical vectors
def onehotEncoding(labels):
    # Get alphabetical list of categories: ['BLOB', 'SQL', 'VM']
    unique_labels = sorted(np.unique(labels).tolist())
    n_classes = len(unique_labels)
    n_samples = len(labels)
    
    # Initialize matrix with zeros
    one_hot = np.zeros((n_samples, n_classes))
    
    for i, label in enumerate(labels):
        # Find which "switch" to turn on
        idx = unique_labels.index(label)
        one_hot[i, idx] = 1
        
    return one_hot, unique_labels

class ConvolutionLayer:
    def __init__(self, num_filters):
        pass
    def forward():
        pass

class MaxPoolingLayer:
    pass

if __name__ == "__main__":
    raw_train_imgs, train_labels = read_images(TRAINING_PATH)
    X_train = preprocess(raw_train_imgs, target_size=(64, 64))
    Y_train, class_names = onehotEncoding(train_labels)
    
    print(f"Final Input Shape: {X_train.shape}")
    print(f"Final Label Shape: {Y_train.shape}")