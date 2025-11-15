#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data Preprocessing for E-commerce Customer Churn
- Handle missing values
- Detect and handle outliers
- Feature encoding
- Feature scaling
All outputs will be in English
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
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
print("DATA PREPROCESSING PIPELINE")
print("="*70)

# Load data
print("\n[1] Loading raw data...")
df = pd.read_csv('data/ecommerce_churn.csv')
print(f"✓ Loaded {df.shape[0]} rows × {df.shape[1]} columns")

# Make a copy for processing
df_processed = df.copy()

# ============================================================================
# STEP 1: HANDLE MISSING VALUES
# ============================================================================
print("\n[2] Handling Missing Values...")
print("-"*70)

# Identify numerical and categorical features
numerical_features = df_processed.select_dtypes(include=['int64', 'float64']).columns.tolist()
numerical_features.remove('CustomerID')
if 'Churn' in numerical_features:
    numerical_features.remove('Churn')

categorical_features = df_processed.select_dtypes(include=['object']).columns.tolist()

print(f"Numerical features: {len(numerical_features)}")
print(f"Categorical features: {len(categorical_features)}")

# Check missing values
missing_before = df_processed.isnull().sum()
features_with_missing = missing_before[missing_before > 0]

if len(features_with_missing) > 0:
    print(f"\nFeatures with missing values: {len(features_with_missing)}")
    for feat, count in features_with_missing.items():
        print(f"  - {feat}: {count} ({count/len(df_processed)*100:.2f}%)")
    
    # Strategy for handling missing values
    print("\nImputation Strategy:")
    print("  - Numerical features: Median imputation")
    print("  - Categorical features: Mode imputation")
    
    # Impute numerical features with median
    for feat in numerical_features:
        if df_processed[feat].isnull().sum() > 0:
            median_val = df_processed[feat].median()
            df_processed[feat].fillna(median_val, inplace=True)
            print(f"  ✓ Imputed {feat} with median = {median_val:.2f}")
    
    # Impute categorical features with mode
    for feat in categorical_features:
        if df_processed[feat].isnull().sum() > 0:
            mode_val = df_processed[feat].mode()[0]
            df_processed[feat].fillna(mode_val, inplace=True)
            print(f"  ✓ Imputed {feat} with mode = {mode_val}")
    
    # Verify no missing values remain
    missing_after = df_processed.isnull().sum().sum()
    print(f"\n✓ Missing values after imputation: {missing_after}")
else:
    print("No missing values detected!")

# ============================================================================
# STEP 2: OUTLIER DETECTION AND HANDLING
# ============================================================================
print("\n[3] Detecting Outliers (IQR Method)...")
print("-"*70)

outlier_info = []

for feat in numerical_features:
    Q1 = df_processed[feat].quantile(0.25)
    Q3 = df_processed[feat].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df_processed[(df_processed[feat] < lower_bound) | (df_processed[feat] > upper_bound)]
    n_outliers = len(outliers)
    
    if n_outliers > 0:
        outlier_info.append({
            'Feature': feat,
            'N_Outliers': n_outliers,
            'Percentage': n_outliers/len(df_processed)*100,
            'Lower_Bound': lower_bound,
            'Upper_Bound': upper_bound
        })

if outlier_info:
    outlier_df = pd.DataFrame(outlier_info)
    print("\nOutliers detected:")
    print(outlier_df.to_string(index=False))
    
    print("\nOutlier Handling Strategy: Cap at IQR boundaries (Winsorization)")
    
    for info in outlier_info:
        feat = info['Feature']
        lower = info['Lower_Bound']
        upper = info['Upper_Bound']
        
        # Cap outliers
        df_processed[feat] = df_processed[feat].clip(lower=lower, upper=upper)
        print(f"  ✓ Capped {feat} outliers")
    
    print("\n✓ Outliers handled successfully")
else:
    print("No significant outliers detected!")

# ============================================================================
# STEP 3: FEATURE ENCODING
# ============================================================================
print("\n[4] Encoding Categorical Features...")
print("-"*70)

# Store original categorical columns for reference
cat_encoding_map = {}

print("Encoding Strategy: Label Encoding for all categorical features")

for feat in categorical_features:
    le = LabelEncoder()
    df_processed[feat + '_Encoded'] = le.fit_transform(df_processed[feat])
    
    # Store mapping
    cat_encoding_map[feat] = dict(zip(le.classes_, le.transform(le.classes_)))
    
    print(f"  ✓ Encoded {feat}")
    print(f"    Categories: {list(cat_encoding_map[feat].keys())}")

# ============================================================================
# STEP 4: FEATURE SCALING
# ============================================================================
print("\n[5] Scaling Numerical Features...")
print("-"*70)

# Prepare features for scaling (exclude ID and target)
features_to_scale = [f for f in numerical_features if f not in ['CustomerID', 'Churn']]

print(f"Scaling {len(features_to_scale)} numerical features using StandardScaler")

scaler = StandardScaler()
df_processed[features_to_scale] = scaler.fit_transform(df_processed[features_to_scale])

print("✓ Scaling completed")
print(f"\nScaled features statistics:")
print(df_processed[features_to_scale].describe().round(2))

# ============================================================================
# STEP 5: CREATE FINAL PROCESSED DATASET
# ============================================================================
print("\n[6] Creating Final Processed Dataset...")
print("-"*70)

# Select final features
final_features = ['CustomerID', 'Churn'] + features_to_scale

# Add encoded categorical features
encoded_cat_features = [f + '_Encoded' for f in categorical_features]
final_features += encoded_cat_features

df_final = df_processed[final_features].copy()

# Rename encoded features (remove _Encoded suffix for cleaner names)
rename_map = {f + '_Encoded': f for f in categorical_features}
df_final.rename(columns=rename_map, inplace=True)

print(f"✓ Final dataset shape: {df_final.shape}")
print(f"✓ Features: {df_final.shape[1] - 2} (excluding CustomerID and Churn)")

# ============================================================================
# STEP 6: SAVE PROCESSED DATA
# ============================================================================
print("\n[7] Saving Processed Data...")
print("-"*70)

# Save main processed dataset
output_path = 'data/processed/ecommerce_churn_processed.csv'
df_final.to_csv(output_path, index=False)
print(f"✓ Saved processed data: {output_path}")

# Save feature names
feature_names = [col for col in df_final.columns if col not in ['CustomerID', 'Churn']]
feature_df = pd.DataFrame({'Feature_Name': feature_names})
feature_df.to_csv('data/processed/feature_names.csv', index=False)
print(f"✓ Saved feature names: data/processed/feature_names.csv")

# Save encoding mappings
import json

# Convert numpy int64 to Python int for JSON serialization
cat_encoding_map_serializable = {}
for key, value in cat_encoding_map.items():
    cat_encoding_map_serializable[key] = {k: int(v) for k, v in value.items()}

with open('data/processed/encoding_mappings.json', 'w') as f:
    json.dump(cat_encoding_map_serializable, f, indent=2)
print(f"✓ Saved encoding mappings: data/processed/encoding_mappings.json")

# ============================================================================
# STEP 7: GENERATE PREPROCESSING REPORT
# ============================================================================
print("\n[8] Generating Preprocessing Report...")
print("-"*70)

report_path = 'output/reports/02_preprocessing_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("="*70 + "\n")
    f.write("DATA PREPROCESSING REPORT\n")
    f.write("E-commerce Customer Churn Prediction\n")
    f.write("="*70 + "\n\n")
    
    f.write("1. DATASET INFORMATION\n")
    f.write("-"*70 + "\n")
    f.write(f"Original dataset: {df.shape[0]} rows × {df.shape[1]} columns\n")
    f.write(f"Processed dataset: {df_final.shape[0]} rows × {df_final.shape[1]} columns\n")
    f.write(f"No rows removed during preprocessing\n\n")
    
    f.write("2. MISSING VALUE HANDLING\n")
    f.write("-"*70 + "\n")
    if len(features_with_missing) > 0:
        f.write("Features with missing values:\n")
        for feat, count in features_with_missing.items():
            f.write(f"  - {feat}: {count} ({count/len(df)*100:.2f}%)\n")
        f.write("\nImputation Method:\n")
        f.write("  - Numerical: Median imputation\n")
        f.write("  - Categorical: Mode imputation\n")
    else:
        f.write("No missing values detected\n")
    
    f.write("\n3. OUTLIER HANDLING\n")
    f.write("-"*70 + "\n")
    if outlier_info:
        f.write("Outliers detected and handled:\n")
        for info in outlier_info:
            f.write(f"  - {info['Feature']}: {info['N_Outliers']} outliers ({info['Percentage']:.2f}%)\n")
        f.write("\nMethod: Winsorization (capped at IQR boundaries)\n")
    else:
        f.write("No significant outliers detected\n")
    
    f.write("\n4. FEATURE ENCODING\n")
    f.write("-"*70 + "\n")
    f.write(f"Encoded {len(categorical_features)} categorical features:\n")
    for feat, mapping in cat_encoding_map.items():
        f.write(f"\n{feat}:\n")
        for cat, code in mapping.items():
            f.write(f"  {cat} -> {code}\n")
    
    f.write("\n5. FEATURE SCALING\n")
    f.write("-"*70 + "\n")
    f.write(f"Scaled {len(features_to_scale)} numerical features\n")
    f.write("Method: StandardScaler (mean=0, std=1)\n")
    f.write("\nScaled features:\n")
    for feat in features_to_scale:
        f.write(f"  - {feat}\n")
    
    f.write("\n6. FINAL FEATURE SET\n")
    f.write("-"*70 + "\n")
    f.write(f"Total features: {len(feature_names)}\n")
    f.write("Feature list:\n")
    for i, feat in enumerate(feature_names, 1):
        f.write(f"  {i:2d}. {feat}\n")
    
    f.write("\n7. OUTPUT FILES\n")
    f.write("-"*70 + "\n")
    f.write("Generated files:\n")
    f.write(f"  - {output_path}\n")
    f.write(f"  - data/processed/feature_names.csv\n")
    f.write(f"  - data/processed/encoding_mappings.json\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("PREPROCESSING COMPLETED SUCCESSFULLY\n")
    f.write("="*70 + "\n")

print(f"✓ Saved: {report_path}")

# ============================================================================
# STEP 8: VISUALIZE PREPROCESSING RESULTS
# ============================================================================
print("\n[9] Creating Preprocessing Visualizations...")
print("-"*70)

# Comparison: Before and After Scaling
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

sample_features = features_to_scale[:6] if len(features_to_scale) >= 6 else features_to_scale

for idx, feat in enumerate(sample_features):
    # Original data
    df[feat].hist(bins=30, ax=axes[idx], alpha=0.6, color='red', label='Before Scaling')
    # Scaled data
    df_final[feat].hist(bins=30, ax=axes[idx], alpha=0.6, color='blue', label='After Scaling')
    axes[idx].set_title(f'{feat}', fontweight='bold')
    axes[idx].set_xlabel('Value')
    axes[idx].set_ylabel('Frequency')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.suptitle('Feature Distribution: Before vs After Scaling', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('output/figures/07_scaling_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 07_scaling_comparison.png")
plt.close()

print("\n" + "="*70)
print("DATA PREPROCESSING COMPLETED!")
print("="*70)
print(f"\nProcessed Dataset Summary:")
print(f"  - Shape: {df_final.shape[0]} rows × {df_final.shape[1]} columns")
print(f"  - Features: {len(feature_names)}")
print(f"  - Missing values: 0")
print(f"  - Outliers: Handled")
print(f"  - Categorical features: Encoded")
print(f"  - Numerical features: Scaled")
print(f"\nOutput Files:")
print(f"  - Processed data: {output_path}")
print(f"  - Feature names: data/processed/feature_names.csv")
print(f"  - Encoding mappings: data/processed/encoding_mappings.json")
print(f"  - Report: {report_path}")
print(f"  - Visualization: output/figures/07_scaling_comparison.png")
print("\nNext Steps:")
print("  1. Feature engineering")
print("  2. Handle class imbalance")
print("  3. Feature selection")
print("  4. Model development")

