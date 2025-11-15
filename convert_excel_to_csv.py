#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将Excel文件转换为CSV文件
"""
import pandas as pd
import os

# 读取Excel文件
print("正在读取Excel文件...")
xl = pd.ExcelFile('E Commerce Dataset.xlsx')
print(f"工作表: {xl.sheet_names}")

# 创建data目录（如果不存在）
os.makedirs('data', exist_ok=True)

# 读取并保存数据字典
print("\n处理数据字典...")
df_dict = pd.read_excel('E Commerce Dataset.xlsx', sheet_name='Data Dict')
df_dict.to_csv('data/data_dictionary.csv', index=False, encoding='utf-8-sig')
print(f"数据字典已保存: data/data_dictionary.csv")
print(f"数据字典形状: {df_dict.shape}")

# 读取并保存主数据集
print("\n处理主数据集...")
df_data = pd.read_excel('E Commerce Dataset.xlsx', sheet_name='E Comm')
df_data.to_csv('data/ecommerce_churn.csv', index=False, encoding='utf-8-sig')
print(f"主数据集已保存: data/ecommerce_churn.csv")
print(f"主数据集形状: {df_data.shape}")

# 显示数据集基本信息
print("\n" + "="*60)
print("数据集基本信息")
print("="*60)
print(f"\n数据集维度: {df_data.shape[0]} 行 × {df_data.shape[1]} 列")
print(f"\n列名:")
for i, col in enumerate(df_data.columns, 1):
    print(f"  {i:2d}. {col}")

print(f"\n数据类型:")
print(df_data.dtypes)

print(f"\n缺失值统计:")
missing = df_data.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
else:
    print("  无缺失值")

print(f"\n前5行数据:")
print(df_data.head())

print(f"\n目标变量(Churn)分布:")
if 'Churn' in df_data.columns:
    print(df_data['Churn'].value_counts())
    print(f"\n流失率: {df_data['Churn'].mean()*100:.2f}%")

print("\n" + "="*60)
print("转换完成!")
print("="*60)

