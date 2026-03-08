import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from tensorflow.keras.models import load_model
from sklearn.preprocessing import label_binarize

# Add root directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.preprocess import load_data

def evaluate_ensemble(models, weights, X_test):
    """
    Generates predictions using a weighted ensemble of multiple models.
    """
    predictions = np.zeros((X_test.shape[0], 4))
    
    for model, weight in zip(models, weights):
        pred = model.predict(X_test)
        predictions += weight * pred
        
    return predictions

def main():
    os.makedirs('results', exist_ok=True)
    
    print("Loading testing dataset...")
    X_test, y_test_true, labels = load_data('dataset/Testing')
    y_test_bin = label_binarize(y_test_true, classes=[0, 1, 2, 3])

    print("Loading trained models...")
    try:
        model_xcep = load_model('models/saved_models/Xception_model.h5')
        model_incep = load_model('models/saved_models/InceptionV3_model.h5')
        model_eff = load_model('models/saved_models/EfficientNetB0_model.h5')
    except Exception as e:
        print("Error loading models. Have you run train_models.py yet?")
        return

    # Ensemble weights (can be optimized based on validation acc)
    weights = [0.35, 0.30, 0.35]
    models = [model_xcep, model_incep, model_eff]
    
    print("Generating ensemble predictions...")
    y_pred_probs = evaluate_ensemble(models, weights, X_test)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)

    # 1. Classification Report
    print("\n--- Classification Report ---")
    report = classification_report(y_test_true, y_pred_classes, target_names=labels)
    print(report)
    
    with open('results/classification_report.txt', 'w') as f:
        f.write(report)

    # 2. Confusion Matrix
    cm = confusion_matrix(y_test_true, y_pred_classes)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title('Ensemble Model Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('results/confusion_matrix.png')
    print("Saved confusion matrix to results/confusion_matrix.png")

if __name__ == "__main__":
    main()