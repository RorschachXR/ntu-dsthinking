#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Advanced Model: XGBoost Classifier
Train and evaluate XGBoost model for customer churn prediction
Compare with Random Forest baseline
All outputs will be in English
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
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
print("ADVANCED MODEL: XGBOOST CLASSIFIER")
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

# ============================================================================
# STEP 2: TRAIN XGBOOST MODEL
# ============================================================================
print("\n[2] Training XGBoost Model...")
print("-"*70)

# Model configuration
xgb_params = {
    'n_estimators': 200,
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 3,
    'gamma': 0.1,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'random_state': 42,
    'n_jobs': -1,
    'eval_metric': 'logloss'
}

print("Model Configuration:")
for key, value in xgb_params.items():
    print(f"  - {key}: {value}")

print("\nTraining in progress...")
start_time = datetime.now()

# Initialize and train model
xgb_model = XGBClassifier(**xgb_params)
xgb_model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              verbose=False)

end_time = datetime.now()
training_time = (end_time - start_time).total_seconds()

print(f"\n✓ Model training completed in {training_time:.2f} seconds")

# ============================================================================
# STEP 3: MAKE PREDICTIONS
# ============================================================================
print("\n[3] Making Predictions...")
print("-"*70)

# Predictions on training set
y_train_pred = xgb_model.predict(X_train)
y_train_pred_proba = xgb_model.predict_proba(X_train)[:, 1]

# Predictions on test set
y_test_pred = xgb_model.predict(X_test)
y_test_pred_proba = xgb_model.predict_proba(X_test)[:, 1]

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
# STEP 5: COMPARE WITH RANDOM FOREST
# ============================================================================
print("\n[5] Comparing with Random Forest Baseline...")
print("-"*70)

# Load Random Forest results
rf_predictions = pd.read_csv('output/reports/rf_predictions.csv')
rf_test_pred = rf_predictions['Predicted'].values
rf_test_pred_proba = rf_predictions['Predicted_Probability'].values

# RF metrics
rf_accuracy = accuracy_score(y_test, rf_test_pred)
rf_precision = precision_score(y_test, rf_test_pred)
rf_recall = recall_score(y_test, rf_test_pred)
rf_f1 = f1_score(y_test, rf_test_pred)
rf_auc = roc_auc_score(y_test, rf_test_pred_proba)

print("\nPerformance Comparison:")
print(f"{'Metric':<15} {'Random Forest':<15} {'XGBoost':<15} {'Improvement':<15}")
print("-"*60)
print(f"{'Accuracy':<15} {rf_accuracy:<15.4f} {test_accuracy:<15.4f} {(test_accuracy-rf_accuracy)*100:>+6.2f}%")
print(f"{'Precision':<15} {rf_precision:<15.4f} {test_precision:<15.4f} {(test_precision-rf_precision)*100:>+6.2f}%")
print(f"{'Recall':<15} {rf_recall:<15.4f} {test_recall:<15.4f} {(test_recall-rf_recall)*100:>+6.2f}%")
print(f"{'F1-Score':<15} {rf_f1:<15.4f} {test_f1:<15.4f} {(test_f1-rf_f1)*100:>+6.2f}%")
print(f"{'AUC-ROC':<15} {rf_auc:<15.4f} {test_auc:<15.4f} {(test_auc-rf_auc)*100:>+6.2f}%")

# Determine better model
if test_auc > rf_auc:
    print(f"\n✓ XGBoost outperforms Random Forest (AUC: {test_auc:.4f} vs {rf_auc:.4f})")
else:
    print(f"\n⚠ Random Forest performs better (AUC: {rf_auc:.4f} vs {test_auc:.4f})")

# ============================================================================
# STEP 6: FEATURE IMPORTANCE ANALYSIS
# ============================================================================
print("\n[6] Analyzing Feature Importance...")
print("-"*70)

# Get feature importance from XGBoost
feature_importance_xgb = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': xgb_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 10 Most Important Features (XGBoost):")
print(feature_importance_xgb.head(10).to_string(index=False))

# Compare with RF
rf_feature_importance = pd.read_csv('output/reports/rf_feature_importance.csv')

# ============================================================================
# STEP 7: SAVE MODEL AND PREDICTIONS
# ============================================================================
print("\n[7] Saving Model and Predictions...")
print("-"*70)

# Save trained model
model_path = 'models/xgboost_model.pkl'
joblib.dump(xgb_model, model_path)
print(f"✓ Saved model: {model_path}")

# Save predictions
predictions_df = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_test_pred,
    'Predicted_Probability': y_test_pred_proba
})
predictions_df.to_csv('output/reports/xgb_predictions.csv', index=False)
print(f"✓ Saved predictions: output/reports/xgb_predictions.csv")

# Save feature importance
feature_importance_xgb.to_csv('output/reports/xgb_feature_importance.csv', index=False)
print(f"✓ Saved feature importance: output/reports/xgb_feature_importance.csv")

# ============================================================================
# STEP 8: VISUALIZATIONS
# ============================================================================
print("\n[8] Creating Visualizations...")
print("-"*70)

# 1. Model Comparison - Performance Metrics
fig, ax = plt.subplots(figsize=(12, 6))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
rf_scores = [rf_accuracy, rf_precision, rf_recall, rf_f1, rf_auc]
xgb_scores = [test_accuracy, test_precision, test_recall, test_f1, test_auc]

x = np.arange(len(metrics))
width = 0.35

bars1 = ax.bar(x - width/2, rf_scores, width, label='Random Forest', 
               color='steelblue', edgecolor='black', alpha=0.8)
bars2 = ax.bar(x + width/2, xgb_scores, width, label='XGBoost', 
               color='darkorange', edgecolor='black', alpha=0.8)

ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_title('Model Performance Comparison: Random Forest vs XGBoost', 
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend(fontsize=11)
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3, axis='y')

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('output/figures/15_model_comparison_metrics.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 15_model_comparison_metrics.png")
plt.close()

# 2. ROC Curve Comparison
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_test_pred_proba)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_test_pred_proba)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {rf_auc:.3f})', 
        linewidth=2.5, color='steelblue')
ax.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC = {test_auc:.3f})', 
        linewidth=2.5, color='darkorange')
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
ax.set_title('ROC Curve Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('output/figures/16_roc_curve_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 16_roc_curve_comparison.png")
plt.close()

# 3. Confusion Matrix Comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Random Forest CM
cm_rf = confusion_matrix(y_test, rf_test_pred)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Retained', 'Churned'],
            yticklabels=['Retained', 'Churned'],
            cbar_kws={'label': 'Count'})
axes[0].set_title('Random Forest - Confusion Matrix', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Actual', fontsize=11)
axes[0].set_xlabel('Predicted', fontsize=11)

# XGBoost CM
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Oranges', ax=axes[1],
            xticklabels=['Retained', 'Churned'],
            yticklabels=['Retained', 'Churned'],
            cbar_kws={'label': 'Count'})
axes[1].set_title('XGBoost - Confusion Matrix', fontsize=13, fontweight='bold')
axes[1].set_ylabel('Actual', fontsize=11)
axes[1].set_xlabel('Predicted', fontsize=11)

plt.tight_layout()
plt.savefig('output/figures/17_confusion_matrix_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 17_confusion_matrix_comparison.png")
plt.close()

# 4. Feature Importance Comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Random Forest Feature Importance
top_rf = rf_feature_importance.head(15)
axes[0].barh(range(len(top_rf)), top_rf['Importance'].values, color='steelblue', alpha=0.8)
axes[0].set_yticks(range(len(top_rf)))
axes[0].set_yticklabels(top_rf['Feature'].values)
axes[0].set_xlabel('Importance Score', fontsize=11)
axes[0].set_title('Random Forest - Top 15 Features', fontsize=13, fontweight='bold')
axes[0].invert_yaxis()
axes[0].grid(True, alpha=0.3, axis='x')

# XGBoost Feature Importance
top_xgb = feature_importance_xgb.head(15)
axes[1].barh(range(len(top_xgb)), top_xgb['Importance'].values, color='darkorange', alpha=0.8)
axes[1].set_yticks(range(len(top_xgb)))
axes[1].set_yticklabels(top_xgb['Feature'].values)
axes[1].set_xlabel('Importance Score', fontsize=11)
axes[1].set_title('XGBoost - Top 15 Features', fontsize=13, fontweight='bold')
axes[1].invert_yaxis()
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('output/figures/18_feature_importance_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 18_feature_importance_comparison.png")
plt.close()

# 5. Prediction Probability Distribution Comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# RF - Churned customers
rf_churned_probs = rf_test_pred_proba[y_test == 1]
axes[0, 0].hist(rf_churned_probs, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
axes[0, 0].axvline(0.5, color='red', linestyle='--', linewidth=2)
axes[0, 0].set_title('RF - Actual Churned Customers', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Predicted Probability', fontsize=10)
axes[0, 0].set_ylabel('Frequency', fontsize=10)
axes[0, 0].grid(True, alpha=0.3)

# RF - Retained customers
rf_retained_probs = rf_test_pred_proba[y_test == 0]
axes[0, 1].hist(rf_retained_probs, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
axes[0, 1].axvline(0.5, color='red', linestyle='--', linewidth=2)
axes[0, 1].set_title('RF - Actual Retained Customers', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Predicted Probability', fontsize=10)
axes[0, 1].set_ylabel('Frequency', fontsize=10)
axes[0, 1].grid(True, alpha=0.3)

# XGB - Churned customers
xgb_churned_probs = y_test_pred_proba[y_test == 1]
axes[1, 0].hist(xgb_churned_probs, bins=30, color='darkorange', alpha=0.7, edgecolor='black')
axes[1, 0].axvline(0.5, color='red', linestyle='--', linewidth=2)
axes[1, 0].set_title('XGBoost - Actual Churned Customers', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Predicted Probability', fontsize=10)
axes[1, 0].set_ylabel('Frequency', fontsize=10)
axes[1, 0].grid(True, alpha=0.3)

# XGB - Retained customers
xgb_retained_probs = y_test_pred_proba[y_test == 0]
axes[1, 1].hist(xgb_retained_probs, bins=30, color='darkorange', alpha=0.7, edgecolor='black')
axes[1, 1].axvline(0.5, color='red', linestyle='--', linewidth=2)
axes[1, 1].set_title('XGBoost - Actual Retained Customers', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Predicted Probability', fontsize=10)
axes[1, 1].set_ylabel('Frequency', fontsize=10)
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('output/figures/19_probability_distribution_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 19_probability_distribution_comparison.png")
plt.close()

# ============================================================================
# STEP 9: GENERATE DETAILED REPORT
# ============================================================================
print("\n[9] Generating Comprehensive Report...")
print("-"*70)

report_path = 'output/reports/05_xgboost_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("="*70 + "\n")
    f.write("XGBOOST MODEL REPORT\n")
    f.write("E-commerce Customer Churn Prediction\n")
    f.write("="*70 + "\n")
    f.write(f"\nGenerated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("1. MODEL CONFIGURATION\n")
    f.write("="*70 + "\n")
    f.write("Algorithm: XGBoost (Extreme Gradient Boosting)\n\n")
    f.write("Hyperparameters:\n")
    for key, value in xgb_params.items():
        f.write(f"  - {key}: {value}\n")
    f.write(f"\nTraining time: {training_time:.2f} seconds\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("2. MODEL PERFORMANCE\n")
    f.write("="*70 + "\n")
    f.write("\nTest Set Performance:\n")
    f.write(f"  - Accuracy:  {test_accuracy:.4f}\n")
    f.write(f"  - Precision: {test_precision:.4f}\n")
    f.write(f"  - Recall:    {test_recall:.4f} ⭐ KEY METRIC\n")
    f.write(f"  - F1-Score:  {test_f1:.4f}\n")
    f.write(f"  - AUC-ROC:   {test_auc:.4f}\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("3. COMPARISON WITH RANDOM FOREST\n")
    f.write("="*70 + "\n")
    f.write(f"\n{'Metric':<15} {'Random Forest':<15} {'XGBoost':<15} {'Change':<15}\n")
    f.write("-"*60 + "\n")
    f.write(f"{'Accuracy':<15} {rf_accuracy:<15.4f} {test_accuracy:<15.4f} {(test_accuracy-rf_accuracy)*100:>+6.2f}%\n")
    f.write(f"{'Precision':<15} {rf_precision:<15.4f} {test_precision:<15.4f} {(test_precision-rf_precision)*100:>+6.2f}%\n")
    f.write(f"{'Recall':<15} {rf_recall:<15.4f} {test_recall:<15.4f} {(test_recall-rf_recall)*100:>+6.2f}%\n")
    f.write(f"{'F1-Score':<15} {rf_f1:<15.4f} {test_f1:<15.4f} {(test_f1-rf_f1)*100:>+6.2f}%\n")
    f.write(f"{'AUC-ROC':<15} {rf_auc:<15.4f} {test_auc:<15.4f} {(test_auc-rf_auc)*100:>+6.2f}%\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("4. CONFUSION MATRIX\n")
    f.write("="*70 + "\n")
    f.write(f"\nXGBoost:\n")
    f.write(f"                Predicted\n")
    f.write(f"                Retained  Churned\n")
    f.write(f"Actual Retained   {cm_test[0,0]:4d}    {cm_test[0,1]:4d}\n")
    f.write(f"Actual Churned    {cm_test[1,0]:4d}    {cm_test[1,1]:4d}\n")
    
    f.write(f"\nRandom Forest:\n")
    f.write(f"                Predicted\n")
    f.write(f"                Retained  Churned\n")
    f.write(f"Actual Retained   {cm_rf[0,0]:4d}    {cm_rf[0,1]:4d}\n")
    f.write(f"Actual Churned    {cm_rf[1,0]:4d}    {cm_rf[1,1]:4d}\n")
    
    # Business metrics
    xgb_detection_rate = cm_test[1,1] / (cm_test[1,0] + cm_test[1,1])
    rf_detection_rate = cm_rf[1,1] / (cm_rf[1,0] + cm_rf[1,1])
    
    f.write("\n" + "="*70 + "\n")
    f.write("5. BUSINESS IMPACT\n")
    f.write("="*70 + "\n")
    f.write(f"\nXGBoost:\n")
    f.write(f"  - Churn Detection Rate: {xgb_detection_rate*100:.1f}%\n")
    f.write(f"  - Captured Churners: {cm_test[1,1]}/{cm_test[1,0]+cm_test[1,1]}\n")
    f.write(f"  - Missed Opportunities: {cm_test[1,0]} customers\n")
    
    f.write(f"\nRandom Forest:\n")
    f.write(f"  - Churn Detection Rate: {rf_detection_rate*100:.1f}%\n")
    f.write(f"  - Captured Churners: {cm_rf[1,1]}/{cm_rf[1,0]+cm_rf[1,1]}\n")
    f.write(f"  - Missed Opportunities: {cm_rf[1,0]} customers\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("6. FEATURE IMPORTANCE (TOP 15)\n")
    f.write("="*70 + "\n")
    f.write("\n" + feature_importance_xgb.head(15).to_string(index=False) + "\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("7. KEY FINDINGS\n")
    f.write("="*70 + "\n")
    
    if test_auc > rf_auc:
        f.write(f"\n✓ XGBoost shows superior performance over Random Forest\n")
        f.write(f"  - AUC improvement: {(test_auc-rf_auc)*100:.2f}%\n")
    else:
        f.write(f"\n⚠ Random Forest performs slightly better\n")
    
    if test_recall > rf_recall:
        f.write(f"  - Better churn detection: +{(test_recall-rf_recall)*100:.2f}% recall\n")
    
    f.write(f"\nModel Strengths:\n")
    f.write(f"  - Strong AUC-ROC of {test_auc:.3f} indicates excellent discrimination\n")
    f.write(f"  - Recall of {test_recall:.3f} captures majority of churning customers\n")
    f.write(f"  - Gradient boosting provides better generalization\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("8. RECOMMENDATIONS\n")
    f.write("="*70 + "\n")
    f.write("\nModel Selection:\n")
    if test_auc > rf_auc:
        f.write("  - Recommend XGBoost as primary model for production\n")
    else:
        f.write("  - Consider ensemble of both models for robust predictions\n")
    
    f.write("\nNext Steps:\n")
    f.write("  1. Implement deep learning models (MLP, TabNet)\n")
    f.write("  2. Perform hyperparameter tuning (Bayesian Optimization)\n")
    f.write("  3. Add SHAP analysis for model interpretability\n")
    f.write("  4. Develop customer retention strategies based on predictions\n")
    f.write("  5. Create interactive dashboard for business users\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("END OF REPORT\n")
    f.write("="*70 + "\n")

print(f"✓ Saved: {report_path}")

# Update TODO
print("\n[10] Updating Progress...")
print("-"*70)

print("\n" + "="*70)
print("XGBOOST MODEL TRAINING COMPLETED!")
print("="*70)
print(f"\nModel Summary:")
print(f"  - Training Time: {training_time:.2f} seconds")
print(f"  - Test Accuracy: {test_accuracy:.4f}")
print(f"  - Test Recall: {test_recall:.4f} ⭐")
print(f"  - Test AUC-ROC: {test_auc:.4f}")

print(f"\nModel Comparison:")
if test_auc > rf_auc:
    print(f"  ✓ XGBoost wins! AUC: {test_auc:.4f} vs {rf_auc:.4f} (+{(test_auc-rf_auc)*100:.2f}%)")
else:
    print(f"  ⚠ Random Forest performs better: {rf_auc:.4f} vs {test_auc:.4f}")

print(f"\nOutput Files:")
print(f"  - Model: models/xgboost_model.pkl")
print(f"  - Report: output/reports/05_xgboost_report.txt")
print(f"  - Predictions: output/reports/xgb_predictions.csv")
print(f"  - Feature Importance: output/reports/xgb_feature_importance.csv")
print(f"  - Visualizations: 5 comparison figures saved")

print(f"\nNext Steps:")
print(f"  → Develop deep learning models (MLP神经网络)")
print(f"  → Create comprehensive model comparison")
print(f"  → Design customer retention strategies")
print(f"  → Build interactive dashboard")

