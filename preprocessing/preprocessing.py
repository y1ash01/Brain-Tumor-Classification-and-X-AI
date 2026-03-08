import os
import cv2
import numpy as np

def crop_brain_contour(image):
    """
    Finds the brain's contour in the MRI image and crops the extra black space.
    """
    # Convert the image to grayscale and apply a slight blur
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Threshold the image, then perform a series of erosions and dilations
    # to remove any small regions of noise
    thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    # Find contours in thresholded image, then grab the largest one
    cnts, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(cnts) == 0:
        return image # Return original if no contour found
        
    c = max(cnts, key=cv2.contourArea)
    
    # Find extreme points
    extLeft = tuple(c[c[:, :, 0].argmin()][0])
    extRight = tuple(c[c[:, :, 0].argmax()][0])
    extTop = tuple(c[c[:, :, 1].argmin()][0])
    extBot = tuple(c[c[:, :, 1].argmax()][0])
    
    # Crop the image
    new_image = image[extTop[1]:extBot[1], extLeft[0]:extRight[0]]
    return new_image

def preprocess_image(img_path, target_size=(224, 224)):
    """
    Loads, crops, filters, and resizes an MRI image.
    """
    img = cv2.imread(img_path)
    if img is None:
        return None
        
    # 1. Brain region extraction
    img = crop_brain_contour(img)
    
    # 2. Noise reduction using bilateral filtering
    img = cv2.bilateralFilter(img, 2, 50, 50)
    
    # 3. Resize to target dimension (224x224 for most CNNs)
    img = cv2.resize(img, target_size)
    
    # Normalize pixel values to [0, 1]
    img = img / 255.0
    
    return img

def load_data(dataset_dir, target_size=(224, 224)):
    """
    Loads the dataset from the specified directory.
    Returns images and one-hot encoded labels.
    """
    labels = ['glioma', 'meningioma', 'notumor', 'pituitary']
    X, y = [], []
    
    for label_idx, label in enumerate(labels):
        folder_path = os.path.join(dataset_dir, label)
        if not os.path.exists(folder_path):
            continue
            
        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            img = preprocess_image(img_path, target_size)
            
            if img is not None:
                X.append(img)
                y.append(label_idx)
                
    X = np.array(X)
    y = np.array(y)
    
    return X, y, labels