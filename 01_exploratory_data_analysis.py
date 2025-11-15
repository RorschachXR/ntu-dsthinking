#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Exploratory Data Analysis (EDA) for E-commerce Customer Churn
All outputs and visualizations will be in English
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
import sys

# Fix Windows console encoding issue
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Create output directories
os.makedirs('output/figures', exist_ok=True)
os.makedirs('output/reports', exist_ok=True)

print("="*70)
print("E-COMMERCE CUSTOMER CHURN - EXPLORATORY DATA ANALYSIS")
print("="*70)

# Load data
print("\n[1] Loading data...")
df = pd.read_csv('data/ecommerce_churn.csv')
print(f"✓ Data loaded successfully: {df.shape[0]} rows × {df.shape[1]} columns")

# Basic information
print("\n[2] Basic Dataset Information")
print("-"*70)
print(f"Total Customers: {df.shape[0]:,}")
print(f"Total Features: {df.shape[1]-1} (excluding CustomerID)")
print(f"Churn Rate: {df['Churn'].mean()*100:.2f}%")
print(f"Churned Customers: {df['Churn'].sum():,}")
print(f"Retained Customers: {(df['Churn']==0).sum():,}")

# Missing values analysis
print("\n[3] Missing Values Analysis")
print("-"*70)
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    'Feature': missing.index,
    'Missing_Count': missing.values,
    'Missing_Percentage': missing_pct.values
})
missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)

if len(missing_df) > 0:
    print("\nFeatures with missing values:")
    print(missing_df.to_string(index=False))
else:
    print("No missing values found!")

# Data types
print("\n[4] Feature Types")
print("-"*70)
numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
numerical_features.remove('CustomerID')
if 'Churn' in numerical_features:
    numerical_features.remove('Churn')

categorical_features = df.select_dtypes(include=['object']).columns.tolist()

print(f"\nNumerical Features ({len(numerical_features)}):")
for i, feat in enumerate(numerical_features, 1):
    print(f"  {i:2d}. {feat}")

print(f"\nCategorical Features ({len(categorical_features)}):")
for i, feat in enumerate(categorical_features, 1):
    print(f"  {i:2d}. {feat}")

# Statistical summary
print("\n[5] Statistical Summary of Numerical Features")
print("-"*70)
print(df[numerical_features].describe().to_string())

# ============================================================================
# VISUALIZATIONS
# ============================================================================
print("\n[6] Generating Visualizations...")
print("-"*70)

# 1. Target Variable Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Count plot
churn_counts = df['Churn'].value_counts()
axes[0].bar(['Retained (0)', 'Churned (1)'], churn_counts.values, color=['#2ecc71', '#e74c3c'])
axes[0].set_ylabel('Number of Customers', fontsize=11)
axes[0].set_title('Customer Churn Distribution', fontsize=13, fontweight='bold')
for i, v in enumerate(churn_counts.values):
    axes[0].text(i, v + 50, f'{v:,}\n({v/len(df)*100:.1f}%)', ha='center', fontsize=10)

# Pie chart
axes[1].pie(churn_counts.values, labels=['Retained', 'Churned'], autopct='%1.1f%%',
            colors=['#2ecc71', '#e74c3c'], startangle=90)
axes[1].set_title('Churn Rate Distribution', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('output/figures/01_churn_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 01_churn_distribution.png")
plt.close()

# 2. Numerical Features Distribution
n_features = len(numerical_features)
n_cols = 3
n_rows = (n_features + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows*3.5))
axes = axes.flatten() if n_features > 1 else [axes]

for idx, feature in enumerate(numerical_features):
    data = df[feature].dropna()
    axes[idx].hist(data, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    axes[idx].set_xlabel(feature, fontsize=10)
    axes[idx].set_ylabel('Frequency', fontsize=10)
    axes[idx].set_title(f'Distribution of {feature}', fontsize=11, fontweight='bold')
    axes[idx].axvline(data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {data.mean():.2f}')
    axes[idx].legend()

# Hide empty subplots
for idx in range(n_features, len(axes)):
    axes[idx].axis('off')

plt.tight_layout()
plt.savefig('output/figures/02_numerical_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 02_numerical_distributions.png")
plt.close()

# 3. Numerical Features by Churn Status (Box plots)
fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows*3.5))
axes = axes.flatten() if n_features > 1 else [axes]

for idx, feature in enumerate(numerical_features):
    data_to_plot = [df[df['Churn']==0][feature].dropna(), df[df['Churn']==1][feature].dropna()]
    bp = axes[idx].boxplot(data_to_plot, tick_labels=['Retained', 'Churned'], patch_artist=True)
    
    # Color the boxes
    colors = ['#2ecc71', '#e74c3c']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    axes[idx].set_ylabel(feature, fontsize=10)
    axes[idx].set_title(f'{feature} by Churn Status', fontsize=11, fontweight='bold')
    axes[idx].grid(True, alpha=0.3)

# Hide empty subplots
for idx in range(n_features, len(axes)):
    axes[idx].axis('off')

plt.tight_layout()
plt.savefig('output/figures/03_numerical_boxplots_by_churn.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 03_numerical_boxplots_by_churn.png")
plt.close()

# 4. Categorical Features by Churn
n_cat_features = len(categorical_features)
n_cols_cat = 2
n_rows_cat = (n_cat_features + n_cols_cat - 1) // n_cols_cat

fig, axes = plt.subplots(n_rows_cat, n_cols_cat, figsize=(14, n_rows_cat*4))
axes = axes.flatten() if n_cat_features > 1 else [axes]

for idx, feature in enumerate(categorical_features):
    # Create crosstab
    ct = pd.crosstab(df[feature], df['Churn'], normalize='index') * 100
    ct.plot(kind='bar', ax=axes[idx], color=['#2ecc71', '#e74c3c'], alpha=0.7)
    axes[idx].set_xlabel(feature, fontsize=10)
    axes[idx].set_ylabel('Percentage (%)', fontsize=10)
    axes[idx].set_title(f'Churn Rate by {feature}', fontsize=11, fontweight='bold')
    axes[idx].legend(['Retained', 'Churned'], loc='upper right')
    axes[idx].tick_params(axis='x', rotation=45)
    axes[idx].grid(True, alpha=0.3, axis='y')

# Hide empty subplots
for idx in range(n_cat_features, len(axes)):
    axes[idx].axis('off')

plt.tight_layout()
plt.savefig('output/figures/04_categorical_churn_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 04_categorical_churn_analysis.png")
plt.close()

# 5. Correlation Matrix
print("\n[7] Computing Correlation Matrix...")
# Select only numerical features for correlation
numerical_cols = df[numerical_features + ['Churn']].copy()

# Calculate correlation
correlation_matrix = numerical_cols.corr()

# Plot
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title('Correlation Matrix - Numerical Features', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('output/figures/05_correlation_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 05_correlation_matrix.png")
plt.close()

# 6. Feature Importance with Churn (Correlation with target)
print("\n[8] Analyzing Feature Correlation with Churn...")
churn_corr = correlation_matrix['Churn'].drop('Churn').sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#e74c3c' if x > 0 else '#2ecc71' for x in churn_corr.values]
churn_corr.plot(kind='barh', color=colors, ax=ax, alpha=0.7)
ax.set_xlabel('Correlation with Churn', fontsize=11)
ax.set_ylabel('Features', fontsize=11)
ax.set_title('Feature Correlation with Customer Churn', fontsize=13, fontweight='bold')
ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('output/figures/06_feature_correlation_with_churn.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 06_feature_correlation_with_churn.png")
plt.close()

# ============================================================================
# GENERATE DETAILED REPORT
# ============================================================================
print("\n[9] Generating Detailed EDA Report...")
print("-"*70)

report_path = 'output/reports/01_eda_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("="*70 + "\n")
    f.write("EXPLORATORY DATA ANALYSIS REPORT\n")
    f.write("E-commerce Customer Churn Prediction\n")
    f.write("="*70 + "\n")
    f.write(f"\nGenerated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("1. DATASET OVERVIEW\n")
    f.write("="*70 + "\n")
    f.write(f"Total Samples: {df.shape[0]:,}\n")
    f.write(f"Total Features: {df.shape[1]-1}\n")
    f.write(f"Churn Rate: {df['Churn'].mean()*100:.2f}%\n")
    f.write(f"Churned Customers: {df['Churn'].sum():,} ({df['Churn'].mean()*100:.1f}%)\n")
    f.write(f"Retained Customers: {(df['Churn']==0).sum():,} ({(1-df['Churn'].mean())*100:.1f}%)\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("2. MISSING VALUES ANALYSIS\n")
    f.write("="*70 + "\n")
    if len(missing_df) > 0:
        f.write(missing_df.to_string(index=False) + "\n")
    else:
        f.write("No missing values detected.\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("3. NUMERICAL FEATURES STATISTICS\n")
    f.write("="*70 + "\n")
    f.write(df[numerical_features].describe().to_string() + "\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("4. CATEGORICAL FEATURES SUMMARY\n")
    f.write("="*70 + "\n")
    for feat in categorical_features:
        f.write(f"\n{feat}:\n")
        f.write(df[feat].value_counts().to_string() + "\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("5. CORRELATION WITH CHURN (Top Features)\n")
    f.write("="*70 + "\n")
    f.write("\nPositive Correlation (Higher value = More likely to churn):\n")
    f.write(churn_corr[churn_corr > 0].to_string() + "\n")
    f.write("\nNegative Correlation (Higher value = Less likely to churn):\n")
    f.write(churn_corr[churn_corr < 0].to_string() + "\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("6. KEY INSIGHTS\n")
    f.write("="*70 + "\n")
    
    # Identify top positive and negative correlations
    top_positive = churn_corr[churn_corr > 0].head(3)
    top_negative = churn_corr[churn_corr < 0].head(3)
    
    f.write("\nTop 3 Features Positively Correlated with Churn:\n")
    for feat, corr in top_positive.items():
        f.write(f"  - {feat}: {corr:.3f}\n")
    
    f.write("\nTop 3 Features Negatively Correlated with Churn:\n")
    for feat, corr in top_negative.items():
        f.write(f"  - {feat}: {corr:.3f}\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("7. DATA QUALITY NOTES\n")
    f.write("="*70 + "\n")
    f.write(f"- Class Imbalance: The dataset shows class imbalance with {(1-df['Churn'].mean())*100:.1f}% retained vs {df['Churn'].mean()*100:.1f}% churned\n")
    f.write(f"- Missing Data: {len(missing_df)} features have missing values\n")
    f.write("- Data types: Mix of numerical and categorical features\n")
    f.write("- Recommendation: Consider SMOTE or class weights for handling imbalance\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("END OF REPORT\n")
    f.write("="*70 + "\n")

print(f"✓ Saved: {report_path}")

print("\n" + "="*70)
print("EXPLORATORY DATA ANALYSIS COMPLETED!")
print("="*70)
print(f"\nGenerated Files:")
print(f"  - 6 visualization figures in: output/figures/")
print(f"  - 1 detailed report in: output/reports/")
print("\nKey Findings:")
print(f"  - Dataset: {df.shape[0]:,} customers, {df.shape[1]-1} features")
print(f"  - Churn Rate: {df['Churn'].mean()*100:.2f}%")
print(f"  - Class Imbalance: Yes (consider handling strategies)")
print(f"  - Missing Values: {len(missing_df)} features affected")
print("\nNext Steps:")
print("  1. Data preprocessing (handle missing values)")
print("  2. Feature engineering")
print("  3. Address class imbalance")
print("  4. Model development")

