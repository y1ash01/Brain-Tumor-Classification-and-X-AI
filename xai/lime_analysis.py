import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from lime import lime_image
from skimage.segmentation import mark_boundaries
from tensorflow.keras.models import load_model

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.preprocess import preprocess_image

def generate_lime_explanation(model, img, top_labels=1, hide_color=0, num_samples=1000):
    """
    Generates a LIME explanation for a single image prediction.
    """
    explainer = lime_image.LimeImageExplainer()
    
    # We pass the image and the model's prediction function to the explainer
    explanation = explainer.explain_instance(
        img.astype('double'), 
        model.predict, 
        top_labels=top_labels, 
        hide_color=hide_color, 
        num_samples=num_samples
    )
    
    # Get the image and mask for the top predicted class
    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0], 
        positive_only=True, 
        num_features=5, 
        hide_rest=False
    )
    
    return temp, mask

def main():
    os.makedirs('results/xai', exist_ok=True)
    
    print("Loading base model for LIME analysis...")
    model = load_model('models/saved_models/EfficientNetB0_model.h5')
    
    # Select a sample test image (ensure this path exists in your dataset)
    sample_img_path = 'dataset/Testing/glioma/Te-gl_0010.jpg'
    
    if not os.path.exists(sample_img_path):
        print(f"Sample image not found at {sample_img_path}. Please update path.")
        return

    img = preprocess_image(sample_img_path)
    
    print("Generating LIME Explanation (This may take a minute)...")
    temp, mask = generate_lime_explanation(model, img)
    
    # Plot and save
    plt.figure(figsize=(8, 4))
    
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title('Original Preprocessed MRI')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(mark_boundaries(temp, mask))
    plt.title('LIME Explanation (Tumor Regions)')
    plt.axis('off')
    
    plt.savefig('results/xai/lime_explanation.png')
    print("Saved LIME explanation to results/xai/lime_explanation.png")

if __name__ == "__main__":
    main()