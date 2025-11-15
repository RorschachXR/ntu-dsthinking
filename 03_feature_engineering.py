#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Feature Engineering for E-commerce Customer Churn
- Create new features
- Feature selection
- Handle class imbalance
All outputs will be in English
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Fix Windows console encoding issue
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Create output directories
os.makedirs('output/figures', exist_ok=True)
os.makedirs('output/reports', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

print("="*70)
print("FEATURE ENGINEERING PIPELINE")
print("="*70)

# Load processed data
print("\n[1] Loading processed data...")
df = pd.read_csv('data/processed/ecommerce_churn_processed.csv')
print(f"✓ Loaded {df.shape[0]} rows × {df.shape[1]} columns")

# Separate features and target
X = df.drop(['CustomerID', 'Churn'], axis=1)
y = df['Churn']

print(f"\nOriginal dataset:")
print(f"  - Features shape: {X.shape}")
print(f"  - Target shape: {y.shape}")
print(f"  - Churn rate: {y.mean()*100:.2f}%")
print(f"  - Class distribution: {dict(y.value_counts())}")

# ============================================================================
# STEP 1: CREATE NEW FEATURES (FEATURE ENGINEERING)
# ============================================================================
print("\n[2] Creating New Features...")
print("-"*70)

# Load original data for feature engineering
df_original = pd.read_csv('data/ecommerce_churn.csv')

# 1. Customer Value Score (based on tenure and cashback)
# Higher tenure + higher cashback = more valuable customer
df['CustomerValueScore'] = (df_original['Tenure'].fillna(df_original['Tenure'].median()) / 
                            df_original['Tenure'].fillna(df_original['Tenure'].median()).max()) * 0.5 + \
                           (df_original['CashbackAmount'].fillna(df_original['CashbackAmount'].median()) / 
                            df_original['CashbackAmount'].fillna(df_original['CashbackAmount'].median()).max()) * 0.5
print("✓ Created: CustomerValueScore (normalized composite of Tenure and Cashback)")

# 2. Engagement Score (based on app usage and device registered)
df['EngagementScore'] = (df_original['HourSpendOnApp'].fillna(df_original['HourSpendOnApp'].median()) / 
                         df_original['HourSpendOnApp'].fillna(df_original['HourSpendOnApp'].median()).max()) * 0.6 + \
                        (df_original['NumberOfDeviceRegistered'].fillna(df_original['NumberOfDeviceRegistered'].median()) / 
                         df_original['NumberOfDeviceRegistered'].fillna(df_original['NumberOfDeviceRegistered'].median()).max()) * 0.4
print("✓ Created: EngagementScore (composite of HourSpendOnApp and NumberOfDeviceRegistered)")

# 3. Purchase Activity Score (based on order count and coupon usage)
df['PurchaseActivityScore'] = (df_original['OrderCount'].fillna(df_original['OrderCount'].median()) / 
                               df_original['OrderCount'].fillna(df_original['OrderCount'].median()).max()) * 0.7 + \
                              (df_original['CouponUsed'].fillna(df_original['CouponUsed'].median()) / 
                               df_original['CouponUsed'].fillna(df_original['CouponUsed'].median()).max()) * 0.3
print("✓ Created: PurchaseActivityScore (composite of OrderCount and CouponUsed)")

# 4. Recency Risk (high value = long time since last order = higher risk)
df['RecencyRisk'] = df_original['DaySinceLastOrder'].fillna(df_original['DaySinceLastOrder'].median()) / \
                    df_original['DaySinceLastOrder'].fillna(df_original['DaySinceLastOrder'].median()).max()
print("✓ Created: RecencyRisk (normalized DaySinceLastOrder)")

# 5. Average Order Value (cashback / order count)
avg_order_value = df_original['CashbackAmount'].fillna(df_original['CashbackAmount'].median()) / \
                 (df_original['OrderCount'].fillna(df_original['OrderCount'].median()) + 1)  # +1 to avoid division by zero
df['AvgOrderValue'] = avg_order_value / avg_order_value.max()
print("✓ Created: AvgOrderValue (CashbackAmount per OrderCount)")

# 6. Customer Loyalty Index (tenure relative to order frequency)
loyalty_index = (df_original['Tenure'].fillna(df_original['Tenure'].median()) + 1) / \
               (df_original['DaySinceLastOrder'].fillna(df_original['DaySinceLastOrder'].median()) + 1)
df['LoyaltyIndex'] = loyalty_index / loyalty_index.max()
print("✓ Created: LoyaltyIndex (Tenure relative to DaySinceLastOrder)")

# 7. Satisfaction Risk (inverted satisfaction score - higher = more risk)
df['SatisfactionRisk'] = 1 - (df_original['SatisfactionScore'] / df_original['SatisfactionScore'].max())
print("✓ Created: SatisfactionRisk (inverted SatisfactionScore)")

# 8. Address Stability (fewer addresses = more stable)
df['AddressStability'] = 1 - (df_original['NumberOfAddress'] / df_original['NumberOfAddress'].max())
print("✓ Created: AddressStability (inverted NumberOfAddress)")

# 9. Warehouse Distance Risk (normalized)
df['WarehouseDistanceRisk'] = df_original['WarehouseToHome'].fillna(df_original['WarehouseToHome'].median()) / \
                              df_original['WarehouseToHome'].fillna(df_original['WarehouseToHome'].median()).max()
print("✓ Created: WarehouseDistanceRisk (normalized WarehouseToHome)")

# 10. Growth Momentum (order amount hike as growth indicator)
df['GrowthMomentum'] = df_original['OrderAmountHikeFromlastYear'].fillna(df_original['OrderAmountHikeFromlastYear'].median()) / \
                      df_original['OrderAmountHikeFromlastYear'].fillna(df_original['OrderAmountHikeFromlastYear'].median()).max()
print("✓ Created: GrowthMomentum (normalized OrderAmountHikeFromlastYear)")

print(f"\n✓ Total new features created: 10")
print(f"✓ Total features now: {df.shape[1] - 2} (excluding CustomerID and Churn)")

# ============================================================================
# STEP 2: FEATURE IMPORTANCE ANALYSIS
# ============================================================================
print("\n[3] Analyzing Feature Importance...")
print("-"*70)

# Prepare data for feature importance
X_all = df.drop(['CustomerID', 'Churn'], axis=1)
y_all = df['Churn']

# Train a Random Forest to get feature importance
rf_temp = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_temp.fit(X_all, y_all)

# Get feature importance
feature_importance = pd.DataFrame({
    'Feature': X_all.columns,
    'Importance': rf_temp.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 15 Most Important Features:")
print(feature_importance.head(15).to_string(index=False))

# Visualize feature importance
fig, ax = plt.subplots(figsize=(10, 8))
top_features = feature_importance.head(20)
ax.barh(range(len(top_features)), top_features['Importance'].values, color='steelblue')
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features['Feature'].values)
ax.set_xlabel('Importance Score', fontsize=11)
ax.set_title('Top 20 Feature Importance (Random Forest)', fontsize=13, fontweight='bold')
ax.invert_yaxis()
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('output/figures/08_feature_importance.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: 08_feature_importance.png")
plt.close()

# ============================================================================
# STEP 3: FEATURE SELECTION
# ============================================================================
print("\n[4] Feature Selection...")
print("-"*70)

# Select features with importance > threshold
importance_threshold = 0.01
selected_features = feature_importance[feature_importance['Importance'] > importance_threshold]['Feature'].tolist()

print(f"Selected {len(selected_features)} features with importance > {importance_threshold}")
print(f"Features removed: {X_all.shape[1] - len(selected_features)}")

# Create dataset with selected features
X_selected = X_all[selected_features].copy()
print(f"\n✓ Selected features shape: {X_selected.shape}")

# ============================================================================
# STEP 4: TRAIN-TEST SPLIT
# ============================================================================
print("\n[5] Splitting Data into Train and Test Sets...")
print("-"*70)

X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y_all, test_size=0.2, random_state=42, stratify=y_all
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
print(f"Train churn rate: {y_train.mean()*100:.2f}%")
print(f"Test churn rate: {y_test.mean()*100:.2f}%")

# ============================================================================
# STEP 5: HANDLE CLASS IMBALANCE
# ============================================================================
print("\n[6] Handling Class Imbalance...")
print("-"*70)

print(f"\nOriginal training set distribution:")
print(f"  Class 0 (Retained): {(y_train==0).sum()} ({(y_train==0).sum()/len(y_train)*100:.1f}%)")
print(f"  Class 1 (Churned): {(y_train==1).sum()} ({(y_train==1).sum()/len(y_train)*100:.1f}%)")
print(f"  Imbalance ratio: {(y_train==0).sum() / (y_train==1).sum():.2f}:1")

# Apply SMOTE (Synthetic Minority Over-sampling Technique)
print("\nApplying SMOTE (Synthetic Minority Over-sampling Technique)...")
print("Reason: Best balance between preserving information and achieving class balance")
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print(f"\nAfter SMOTE:")
print(f"  Class 0 (Retained): {(y_train_balanced==0).sum()} ({(y_train_balanced==0).sum()/len(y_train_balanced)*100:.1f}%)")
print(f"  Class 1 (Churned): {(y_train_balanced==1).sum()} ({(y_train_balanced==1).sum()/len(y_train_balanced)*100:.1f}%)")
print(f"  New ratio: {(y_train_balanced==0).sum() / (y_train_balanced==1).sum():.2f}:1")
print(f"  Total samples increased: {len(y_train)} → {len(y_train_balanced)} (+{len(y_train_balanced)-len(y_train)})")

# Visualize class distribution comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

datasets = [
    ('Original Training Set', y_train),
    ('After SMOTE Balancing', y_train_balanced)
]

for idx, (name, y_data) in enumerate(datasets):
    ax = axes[idx]
    counts = y_data.value_counts().sort_index()
    ax.bar(['Retained (0)', 'Churned (1)'], counts.values, color=['#2ecc71', '#e74c3c'], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Number of Samples', fontsize=11)
    ax.set_title(f'{name}\nTotal: {len(y_data):,} samples', fontsize=12, fontweight='bold')
    
    for i, v in enumerate(counts.values):
        ax.text(i, v + max(counts.values)*0.02, f'{v:,}\n({v/len(y_data)*100:.1f}%)', ha='center', fontsize=10, fontweight='bold')
    
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, max(counts.values) * 1.15)

plt.tight_layout()
plt.savefig('output/figures/09_smote_class_balance.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: 09_smote_class_balance.png")
plt.close()

# ============================================================================
# STEP 6: SAVE PROCESSED DATASETS
# ============================================================================
print("\n[7] Saving Feature-Engineered Datasets...")
print("-"*70)

# Save original split (no resampling)
pd.DataFrame(X_train).to_csv('data/processed/X_train_original.csv', index=False)
pd.DataFrame(y_train).to_csv('data/processed/y_train_original.csv', index=False)
print("✓ Saved: Original imbalanced training set")

# Save SMOTE balanced version (primary dataset for training)
pd.DataFrame(X_train_balanced, columns=X_train.columns).to_csv('data/processed/X_train.csv', index=False)
pd.DataFrame(y_train_balanced, columns=['Churn']).to_csv('data/processed/y_train.csv', index=False)
print("✓ Saved: SMOTE balanced training set (primary)")

# Save test set (always keep original distribution)
pd.DataFrame(X_test).to_csv('data/processed/X_test.csv', index=False)
pd.DataFrame(y_test).to_csv('data/processed/y_test.csv', index=False)
print("✓ Saved: Test set (original distribution)")

# Save feature list
selected_features_df = pd.DataFrame({
    'Feature': selected_features,
    'Importance': [feature_importance[feature_importance['Feature']==f]['Importance'].values[0] for f in selected_features]
}).sort_values('Importance', ascending=False)
selected_features_df.to_csv('data/processed/selected_features.csv', index=False)
print("✓ Saved: Selected features list")

# ============================================================================
# STEP 7: GENERATE FEATURE ENGINEERING REPORT
# ============================================================================
print("\n[8] Generating Feature Engineering Report...")
print("-"*70)

report_path = 'output/reports/03_feature_engineering_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("="*70 + "\n")
    f.write("FEATURE ENGINEERING REPORT\n")
    f.write("E-commerce Customer Churn Prediction\n")
    f.write("="*70 + "\n\n")
    
    f.write("1. NEW FEATURES CREATED\n")
    f.write("-"*70 + "\n")
    f.write("Total new features: 10\n\n")
    f.write("  1. CustomerValueScore - Composite of tenure and cashback\n")
    f.write("  2. EngagementScore - Based on app usage and devices\n")
    f.write("  3. PurchaseActivityScore - Order count and coupon usage\n")
    f.write("  4. RecencyRisk - Time since last order\n")
    f.write("  5. AvgOrderValue - Cashback per order\n")
    f.write("  6. LoyaltyIndex - Tenure vs recency ratio\n")
    f.write("  7. SatisfactionRisk - Inverted satisfaction\n")
    f.write("  8. AddressStability - Address change indicator\n")
    f.write("  9. WarehouseDistanceRisk - Distance from warehouse\n")
    f.write(" 10. GrowthMomentum - Order amount growth\n")
    
    f.write("\n2. FEATURE IMPORTANCE ANALYSIS\n")
    f.write("-"*70 + "\n")
    f.write(f"Total features analyzed: {len(feature_importance)}\n")
    f.write(f"Features selected: {len(selected_features)}\n")
    f.write(f"Features removed: {len(feature_importance) - len(selected_features)}\n\n")
    f.write("Top 15 features:\n")
    f.write(feature_importance.head(15).to_string(index=False) + "\n")
    
    f.write("\n3. TRAIN-TEST SPLIT\n")
    f.write("-"*70 + "\n")
    f.write(f"Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X_selected)*100:.0f}%)\n")
    f.write(f"Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(X_selected)*100:.0f}%)\n")
    f.write(f"Features: {X_train.shape[1]}\n")
    
    f.write("\n4. CLASS IMBALANCE HANDLING\n")
    f.write("-"*70 + "\n")
    f.write(f"Original imbalance ratio: {(y_train==0).sum() / (y_train==1).sum():.2f}:1\n\n")
    
    f.write("Method: SMOTE (Synthetic Minority Over-sampling Technique)\n")
    f.write("Rationale: Best balance between preserving information and achieving class balance\n\n")
    f.write(f"Before SMOTE:\n")
    f.write(f"  Training samples: {len(y_train)}\n")
    f.write(f"  Class 0 (Retained): {(y_train==0).sum()} ({(y_train==0).sum()/len(y_train)*100:.1f}%)\n")
    f.write(f"  Class 1 (Churned): {(y_train==1).sum()} ({(y_train==1).sum()/len(y_train)*100:.1f}%)\n\n")
    
    f.write(f"After SMOTE:\n")
    f.write(f"  Training samples: {len(y_train_balanced)}\n")
    f.write(f"  Class 0 (Retained): {(y_train_balanced==0).sum()} ({(y_train_balanced==0).sum()/len(y_train_balanced)*100:.1f}%)\n")
    f.write(f"  Class 1 (Churned): {(y_train_balanced==1).sum()} ({(y_train_balanced==1).sum()/len(y_train_balanced)*100:.1f}%)\n")
    f.write(f"  New ratio: {(y_train_balanced==0).sum() / (y_train_balanced==1).sum():.2f}:1\n")
    
    f.write("\n5. OUTPUT FILES\n")
    f.write("-"*70 + "\n")
    f.write("Generated datasets:\n")
    f.write("  - X_train.csv, y_train.csv (SMOTE balanced - primary for training)\n")
    f.write("  - X_train_original.csv, y_train_original.csv (original imbalanced)\n")
    f.write("  - X_test.csv, y_test.csv (test set, original distribution)\n")
    f.write("  - selected_features.csv (feature importance ranking)\n")
    
    f.write("\n6. RECOMMENDATIONS FOR MODEL TRAINING\n")
    f.write("-"*70 + "\n")
    f.write("- Use X_train.csv (SMOTE balanced) for training all models\n")
    f.write("- Always evaluate on X_test.csv (original distribution) for realistic performance\n")
    f.write("- Monitor precision-recall trade-off due to original imbalance\n")
    f.write("- Consider business cost of false negatives vs false positives\n")
    f.write("- Focus on recall for churn class (minimize missing churners)\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("FEATURE ENGINEERING COMPLETED\n")
    f.write("="*70 + "\n")

print(f"✓ Saved: {report_path}")

print("\n" + "="*70)
print("FEATURE ENGINEERING COMPLETED!")
print("="*70)
print(f"\nSummary:")
print(f"  - Original features: {X.shape[1]}")
print(f"  - New features created: 10")
print(f"  - Total features: {X_all.shape[1]}")
print(f"  - Selected features: {len(selected_features)}")
print(f"  - Training samples (original): {X_train.shape[0]}")
print(f"  - Training samples (SMOTE balanced): {X_train_balanced.shape[0]}")
print(f"  - Test samples: {X_test.shape[0]}")
print(f"\nClass Balance Achieved:")
print(f"  - Method: SMOTE")
print(f"  - Before: {(y_train==0).sum()}/{(y_train==1).sum()} (ratio {(y_train==0).sum()/(y_train==1).sum():.1f}:1)")
print(f"  - After: {(y_train_balanced==0).sum()}/{(y_train_balanced==1).sum()} (ratio {(y_train_balanced==0).sum()/(y_train_balanced==1).sum():.1f}:1)")
print(f"\nReady for model development!")
print(f"  → Proceed to baseline models (Logistic Regression, Decision Tree, Random Forest)")
print(f"  → Then advanced ML (XGBoost, LightGBM)")
print(f"  → Finally deep learning (MLP, TabNet)")

