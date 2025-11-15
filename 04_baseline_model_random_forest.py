#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Baseline Model: Random Forest Classifier
Train and evaluate Random Forest model for customer churn prediction
All outputs will be in English
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, roc_curve, confusion_matrix,
                            classification_report)
import joblib
import os
import sys
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

# Fix Windows console encoding issue
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Create output directories
os.makedirs('output/figures', exist_ok=True)
os.makedirs('output/reports', exist_ok=True)
os.makedirs('models', exist_ok=True)

print("="*70)
print("BASELINE MODEL: RANDOM FOREST CLASSIFIER")
print("="*70)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================
print("\n[1] Loading Training and Test Data...")
print("-"*70)

X_train = pd.read_csv('data/processed/X_train.csv')
y_train = pd.read_csv('data/processed/y_train.csv')['Churn']
X_test = pd.read_csv('data/processed/X_test.csv')
y_test = pd.read_csv('data/processed/y_test.csv')['Churn']

print(f"✓ Training set: {X_train.shape[0]} samples × {X_train.shape[1]} features")
print(f"✓ Test set: {X_test.shape[0]} samples × {X_test.shape[1]} features")
print(f"\nTraining set distribution:")
print(f"  - Class 0 (Retained): {(y_train==0).sum()} ({(y_train==0).sum()/len(y_train)*100:.1f}%)")
print(f"  - Class 1 (Churned): {(y_train==1).sum()} ({(y_train==1).sum()/len(y_train)*100:.1f}%)")
print(f"\nTest set distribution (original):")
print(f"  - Class 0 (Retained): {(y_test==0).sum()} ({(y_test==0).sum()/len(y_test)*100:.1f}%)")
print(f"  - Class 1 (Churned): {(y_test==1).sum()} ({(y_test==1).sum()/len(y_test)*100:.1f}%)")

# ============================================================================
# STEP 2: TRAIN RANDOM FOREST MODEL
# ============================================================================
print("\n[2] Training Random Forest Model...")
print("-"*70)

# Model configuration
rf_params = {
    'n_estimators': 100,
    'max_depth': 15,
    'min_samples_split': 10,
    'min_samples_leaf': 4,
    'random_state': 42,
    'n_jobs': -1,
    'verbose': 1
}

print("Model Configuration:")
for key, value in rf_params.items():
    if key != 'verbose':
        print(f"  - {key}: {value}")

print("\nTraining in progress...")
start_time = datetime.now()

# Initialize and train model
rf_model = RandomForestClassifier(**rf_params)
rf_model.fit(X_train, y_train)

end_time = datetime.now()
training_time = (end_time - start_time).total_seconds()

print(f"\n✓ Model training completed in {training_time:.2f} seconds")

# ============================================================================
# STEP 3: MAKE PREDICTIONS
# ============================================================================
print("\n[3] Making Predictions...")
print("-"*70)

# Predictions on training set
y_train_pred = rf_model.predict(X_train)
y_train_pred_proba = rf_model.predict_proba(X_train)[:, 1]

# Predictions on test set
y_test_pred = rf_model.predict(X_test)
y_test_pred_proba = rf_model.predict_proba(X_test)[:, 1]

print("✓ Predictions generated for both training and test sets")

# ============================================================================
# STEP 4: EVALUATE MODEL PERFORMANCE
# ============================================================================
print("\n[4] Evaluating Model Performance...")
print("-"*70)

# Training set metrics
train_accuracy = accuracy_score(y_train, y_train_pred)
train_precision = precision_score(y_train, y_train_pred)
train_recall = recall_score(y_train, y_train_pred)
train_f1 = f1_score(y_train, y_train_pred)
train_auc = roc_auc_score(y_train, y_train_pred_proba)

print("\nTraining Set Performance:")
print(f"  - Accuracy:  {train_accuracy:.4f}")
print(f"  - Precision: {train_precision:.4f}")
print(f"  - Recall:    {train_recall:.4f}")
print(f"  - F1-Score:  {train_f1:.4f}")
print(f"  - AUC-ROC:   {train_auc:.4f}")

# Test set metrics
test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)
test_auc = roc_auc_score(y_test, y_test_pred_proba)

print("\nTest Set Performance:")
print(f"  - Accuracy:  {test_accuracy:.4f}")
print(f"  - Precision: {test_precision:.4f}")
print(f"  - Recall:    {test_recall:.4f} ⭐ (Most Important)")
print(f"  - F1-Score:  {test_f1:.4f}")
print(f"  - AUC-ROC:   {test_auc:.4f}")

# Classification report
print("\nDetailed Classification Report (Test Set):")
print(classification_report(y_test, y_test_pred, 
                          target_names=['Retained (0)', 'Churned (1)']))

# Confusion matrix
cm_test = confusion_matrix(y_test, y_test_pred)
print("\nConfusion Matrix (Test Set):")
print(f"                 Predicted")
print(f"                 Retained  Churned")
print(f"Actual Retained    {cm_test[0,0]:4d}    {cm_test[0,1]:4d}")
print(f"Actual Churned     {cm_test[1,0]:4d}    {cm_test[1,1]:4d}")

# ============================================================================
# STEP 5: FEATURE IMPORTANCE ANALYSIS
# ============================================================================
print("\n[5] Analyzing Feature Importance...")
print("-"*70)

feature_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# ============================================================================
# STEP 6: SAVE MODEL AND PREDICTIONS
# ============================================================================
print("\n[6] Saving Model and Predictions...")
print("-"*70)

# Save trained model
model_path = 'models/random_forest_model.pkl'
joblib.dump(rf_model, model_path)
print(f"✓ Saved model: {model_path}")

# Save predictions
predictions_df = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_test_pred,
    'Predicted_Probability': y_test_pred_proba
})
predictions_df.to_csv('output/reports/rf_predictions.csv', index=False)
print(f"✓ Saved predictions: output/reports/rf_predictions.csv")

# Save feature importance
feature_importance.to_csv('output/reports/rf_feature_importance.csv', index=False)
print(f"✓ Saved feature importance: output/reports/rf_feature_importance.csv")

# ============================================================================
# STEP 7: VISUALIZATIONS
# ============================================================================
print("\n[7] Creating Visualizations...")
print("-"*70)

# 1. Confusion Matrix Heatmap
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Training set confusion matrix
cm_train = confusion_matrix(y_train, y_train_pred)
sns.heatmap(cm_train, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Retained', 'Churned'],
            yticklabels=['Retained', 'Churned'])
axes[0].set_title('Confusion Matrix - Training Set', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Actual', fontsize=11)
axes[0].set_xlabel('Predicted', fontsize=11)

# Test set confusion matrix
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Greens', ax=axes[1],
            xticklabels=['Retained', 'Churned'],
            yticklabels=['Retained', 'Churned'])
axes[1].set_title('Confusion Matrix - Test Set', fontsize=13, fontweight='bold')
axes[1].set_ylabel('Actual', fontsize=11)
axes[1].set_xlabel('Predicted', fontsize=11)

plt.tight_layout()
plt.savefig('output/figures/10_rf_confusion_matrices.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 10_rf_confusion_matrices.png")
plt.close()

# 2. ROC Curve
fpr_train, tpr_train, _ = roc_curve(y_train, y_train_pred_proba)
fpr_test, tpr_test, _ = roc_curve(y_test, y_test_pred_proba)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr_train, tpr_train, label=f'Training (AUC = {train_auc:.3f})', 
        linewidth=2, color='blue')
ax.plot(fpr_test, tpr_test, label=f'Test (AUC = {test_auc:.3f})', 
        linewidth=2, color='red')
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('ROC Curve - Random Forest Model', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('output/figures/11_rf_roc_curve.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 11_rf_roc_curve.png")
plt.close()

# 3. Feature Importance
fig, ax = plt.subplots(figsize=(10, 8))
top_features = feature_importance.head(20)
ax.barh(range(len(top_features)), top_features['Importance'].values, color='steelblue')
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features['Feature'].values)
ax.set_xlabel('Importance Score', fontsize=11)
ax.set_title('Top 20 Feature Importance - Random Forest', fontsize=13, fontweight='bold')
ax.invert_yaxis()
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('output/figures/12_rf_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 12_rf_feature_importance.png")
plt.close()

# 4. Performance Metrics Comparison
metrics_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC'],
    'Training': [train_accuracy, train_precision, train_recall, train_f1, train_auc],
    'Test': [test_accuracy, test_precision, test_recall, test_f1, test_auc]
})

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(metrics_df))
width = 0.35

bars1 = ax.bar(x - width/2, metrics_df['Training'], width, label='Training', 
               color='skyblue', edgecolor='black')
bars2 = ax.bar(x + width/2, metrics_df['Test'], width, label='Test', 
               color='lightcoral', edgecolor='black')

ax.set_xlabel('Metrics', fontsize=11)
ax.set_ylabel('Score', fontsize=11)
ax.set_title('Random Forest Performance Metrics', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics_df['Metric'])
ax.legend()
ax.set_ylim(0, 1.1)
ax.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('output/figures/13_rf_metrics_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 13_rf_metrics_comparison.png")
plt.close()

# 5. Prediction Probability Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# For actual churned customers
churned_probs = y_test_pred_proba[y_test == 1]
axes[0].hist(churned_probs, bins=30, color='red', alpha=0.7, edgecolor='black')
axes[0].axvline(0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold')
axes[0].set_xlabel('Predicted Churn Probability', fontsize=11)
axes[0].set_ylabel('Frequency', fontsize=11)
axes[0].set_title('Probability Distribution for Actual Churned Customers', 
                  fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# For actual retained customers
retained_probs = y_test_pred_proba[y_test == 0]
axes[1].hist(retained_probs, bins=30, color='green', alpha=0.7, edgecolor='black')
axes[1].axvline(0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold')
axes[1].set_xlabel('Predicted Churn Probability', fontsize=11)
axes[1].set_ylabel('Frequency', fontsize=11)
axes[1].set_title('Probability Distribution for Actual Retained Customers', 
                  fontsize=12, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('output/figures/14_rf_probability_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 14_rf_probability_distribution.png")
plt.close()

# ============================================================================
# STEP 8: GENERATE DETAILED REPORT
# ============================================================================
print("\n[8] Generating Model Report...")
print("-"*70)

report_path = 'output/reports/04_random_forest_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("="*70 + "\n")
    f.write("RANDOM FOREST MODEL REPORT\n")
    f.write("E-commerce Customer Churn Prediction\n")
    f.write("="*70 + "\n")
    f.write(f"\nGenerated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("1. MODEL CONFIGURATION\n")
    f.write("="*70 + "\n")
    f.write("Algorithm: Random Forest Classifier\n\n")
    f.write("Hyperparameters:\n")
    for key, value in rf_params.items():
        if key != 'verbose':
            f.write(f"  - {key}: {value}\n")
    f.write(f"\nTraining time: {training_time:.2f} seconds\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("2. DATASET INFORMATION\n")
    f.write("="*70 + "\n")
    f.write(f"Training samples: {X_train.shape[0]} (SMOTE balanced)\n")
    f.write(f"Test samples: {X_test.shape[0]} (original distribution)\n")
    f.write(f"Number of features: {X_train.shape[1]}\n")
    f.write(f"\nTraining set distribution:\n")
    f.write(f"  - Retained: {(y_train==0).sum()} ({(y_train==0).sum()/len(y_train)*100:.1f}%)\n")
    f.write(f"  - Churned: {(y_train==1).sum()} ({(y_train==1).sum()/len(y_train)*100:.1f}%)\n")
    f.write(f"\nTest set distribution:\n")
    f.write(f"  - Retained: {(y_test==0).sum()} ({(y_test==0).sum()/len(y_test)*100:.1f}%)\n")
    f.write(f"  - Churned: {(y_test==1).sum()} ({(y_test==1).sum()/len(y_test)*100:.1f}%)\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("3. MODEL PERFORMANCE\n")
    f.write("="*70 + "\n")
    f.write("\nTraining Set:\n")
    f.write(f"  - Accuracy:  {train_accuracy:.4f}\n")
    f.write(f"  - Precision: {train_precision:.4f}\n")
    f.write(f"  - Recall:    {train_recall:.4f}\n")
    f.write(f"  - F1-Score:  {train_f1:.4f}\n")
    f.write(f"  - AUC-ROC:   {train_auc:.4f}\n")
    
    f.write("\nTest Set (Primary Evaluation):\n")
    f.write(f"  - Accuracy:  {test_accuracy:.4f}\n")
    f.write(f"  - Precision: {test_precision:.4f}\n")
    f.write(f"  - Recall:    {test_recall:.4f} ⭐ KEY METRIC\n")
    f.write(f"  - F1-Score:  {test_f1:.4f}\n")
    f.write(f"  - AUC-ROC:   {test_auc:.4f}\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("4. CONFUSION MATRIX (TEST SET)\n")
    f.write("="*70 + "\n")
    f.write(f"\n                Predicted\n")
    f.write(f"                Retained  Churned\n")
    f.write(f"Actual Retained   {cm_test[0,0]:4d}    {cm_test[0,1]:4d}\n")
    f.write(f"Actual Churned    {cm_test[1,0]:4d}    {cm_test[1,1]:4d}\n")
    f.write(f"\nInterpretation:\n")
    f.write(f"  - True Negatives (TN): {cm_test[0,0]} - Correctly predicted retained\n")
    f.write(f"  - False Positives (FP): {cm_test[0,1]} - Incorrectly predicted as churned\n")
    f.write(f"  - False Negatives (FN): {cm_test[1,0]} - Missed churned customers ⚠️\n")
    f.write(f"  - True Positives (TP): {cm_test[1,1]} - Correctly predicted churned ✓\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("5. FEATURE IMPORTANCE\n")
    f.write("="*70 + "\n")
    f.write("\nTop 15 features:\n")
    f.write(feature_importance.head(15).to_string(index=False) + "\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("6. KEY INSIGHTS\n")
    f.write("="*70 + "\n")
    
    # Calculate key business metrics
    churn_detection_rate = cm_test[1,1] / (cm_test[1,0] + cm_test[1,1])
    false_alarm_rate = cm_test[0,1] / (cm_test[0,0] + cm_test[0,1])
    
    f.write(f"\nBusiness Metrics:\n")
    f.write(f"  - Churn Detection Rate: {churn_detection_rate*100:.1f}%\n")
    f.write(f"    (Captured {cm_test[1,1]} out of {cm_test[1,0]+cm_test[1,1]} churning customers)\n")
    f.write(f"  - False Alarm Rate: {false_alarm_rate*100:.1f}%\n")
    f.write(f"    ({cm_test[0,1]} retained customers misclassified as churning)\n")
    f.write(f"  - Missed Opportunities: {cm_test[1,0]} customers\n")
    
    f.write(f"\nModel Strengths:\n")
    f.write(f"  - AUC-ROC of {test_auc:.3f} indicates good discrimination ability\n")
    f.write(f"  - Recall of {test_recall:.3f} shows {test_recall*100:.1f}% of churners detected\n")
    f.write(f"  - Top features align with business intuition (Tenure, Value, Loyalty)\n")
    
    f.write(f"\nAreas for Improvement:\n")
    if test_recall < 0.80:
        f.write(f"  - Recall could be improved to catch more churning customers\n")
    if train_accuracy - test_accuracy > 0.05:
        f.write(f"  - Slight overfitting detected (train-test gap: {(train_accuracy-test_accuracy)*100:.1f}%)\n")
    f.write(f"  - Consider advanced models (XGBoost, Deep Learning) for better performance\n")
    f.write(f"  - Explore threshold tuning to balance precision-recall trade-off\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("7. RECOMMENDATIONS\n")
    f.write("="*70 + "\n")
    f.write("\nFor Business Teams:\n")
    f.write("  1. Focus retention efforts on customers with churn probability > 0.5\n")
    f.write("  2. Pay special attention to: low tenure, high complaints, low engagement\n")
    f.write("  3. Implement early warning system for at-risk customers\n")
    f.write("  4. Design targeted campaigns based on top risk factors\n")
    
    f.write("\nFor Further Model Development:\n")
    f.write("  1. Experiment with XGBoost and LightGBM for better performance\n")
    f.write("  2. Implement deep learning models (MLP, TabNet)\n")
    f.write("  3. Conduct hyperparameter tuning (GridSearch/Bayesian)\n")
    f.write("  4. Add SHAP values for better model explainability\n")
    f.write("  5. Test different decision thresholds for business requirements\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("END OF REPORT\n")
    f.write("="*70 + "\n")

print(f"✓ Saved: {report_path}")

print("\n" + "="*70)
print("RANDOM FOREST MODEL TRAINING COMPLETED!")
print("="*70)
print(f"\nModel Summary:")
print(f"  - Training Time: {training_time:.2f} seconds")
print(f"  - Test Accuracy: {test_accuracy:.4f}")
print(f"  - Test Recall: {test_recall:.4f} ⭐")
print(f"  - Test AUC-ROC: {test_auc:.4f}")
print(f"  - Churned Customers Detected: {cm_test[1,1]}/{cm_test[1,0]+cm_test[1,1]} ({churn_detection_rate*100:.1f}%)")
print(f"\nOutput Files:")
print(f"  - Model: models/random_forest_model.pkl")
print(f"  - Report: output/reports/04_random_forest_report.txt")
print(f"  - Predictions: output/reports/rf_predictions.csv")
print(f"  - Feature Importance: output/reports/rf_feature_importance.csv")
print(f"  - Visualizations: 5 figures saved in output/figures/")
print(f"\nNext Steps:")
print(f"  → Develop advanced ML models (XGBoost, LightGBM)")
print(f"  → Implement deep learning models (MLP, TabNet)")
print(f"  → Compare all models and select the best performer")

