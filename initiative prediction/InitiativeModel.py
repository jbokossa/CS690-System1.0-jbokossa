#!/usr/bin/env python
# coding: utf-8

# In[1]:


import itertools
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from copy import deepcopy
from joblib import Parallel, delayed
from statsmodels.stats.outliers_influence import variance_inflation_factor

from scikeras.wrappers import KerasRegressor
from sklearn.feature_selection import RFE, mutual_info_regression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, make_scorer, mean_squared_error, r2_score


import tensorflow as tf
from tensorflow.keras import Sequential, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

#ChatGPT start
import json
import openai
import faiss
from tqdm import tqdm
import ollama
import re
#ChatGPT end


# In[2]:


abortion_initiative = pd.read_csv('merged_abortion_data.csv')
data = pd.read_csv('merged_data.csv')


# In[3]:


#clean both dataframes to numerics
def toNumeric():
    #removes unnecessary columns for cleaning
    excluded = ['State', 'County']
    selected = [col for col in abortion_initiative if col not in excluded]
    selected2 = [col for col in data if col not in excluded]

    #conversion of abortion dataframe to numerics
    for col in selected:
        abortion_initiative[col] = (
        abortion_initiative[col]
        .astype(str)  # Ensure all values are strings for cleaning
        .str.strip()  # Remove leading/trailing whitespace
        .str.replace(r'[^0-9.\-]', '', regex=True)  # Keep only numbers, decimal points, and negatives
        )
        abortion_initiative[col] = pd.to_numeric(abortion_initiative[col], errors='coerce')

    #conversion of non-abortion dataframe to numerics
    for col in selected2:
        data[col] = (
        data[col]
        .astype(str)  # Ensure all values are strings for cleaning
        .str.strip()  # Remove leading/trailing whitespace
        .str.replace(r'[^0-9.\-]', '', regex=True)  # Keep only numbers, decimal points, and negatives
        )
        data[col] = pd.to_numeric(data[col], errors='coerce')


# In[4]:


toNumeric()


# In[5]:


# Compute correlation matrix
corr_df = abortion_initiative.drop(columns=['County','State'])
correlation_matrix = corr_df.corr()

# Focus on correlations with the target variable
target_correlation = correlation_matrix['%abortion-margin'].sort_values(ascending=False)
print(target_correlation)

# Plot heatmap for visualization
plt.figure(figsize=(14, 8))
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation Heatmap")
plt.show()


# In[6]:


# -------------------------------
# 1. CONFIG-AI
# -------------------------------
MODEL_NAME = "tinydolphin"   # any Ollama model you have, e.g., "phi3", "llama3", etc.
TRAIN_FILE = "merged_abortion_data.csv"
ALL_COUNTIES_FILE = "merged_data.csv"
OUTPUT_FILE = "abortion_predictions.csv"


# In[7]:


# -------------------------------
# 2. LOAD DATA-AI
# -------------------------------
train_df = pd.read_csv(TRAIN_FILE)
demo_df = pd.read_csv(ALL_COUNTIES_FILE)

# required columns in both files
demo_cols = ["median-income", "median_age(years)", "%white alone", "%black alone",
             "%hispanic", "density", "%bachelor-degree", "male-female-ratio",
             "%adherents"]
target_col = "%abortion-margin"  # your % Yes - % No column


# In[8]:


# -------------------------------
# 3. BUILD FEW-SHOT TRAINING EXAMPLES-AI
# -------------------------------
examples = []
for _, row in train_df.dropna(subset=[target_col]).sample(min(5, len(train_df))).iterrows():
    demo = ", ".join([f"{col}:{row[col]}" for col in demo_cols if col in row])
    ex = f"Example:\nCounty: {row['County']}, {row['State']}\nDemographics: {demo}\nOutcomeMargin: {row[target_col]}\n"
    examples.append(ex)
FEW_SHOT_CONTEXT = "\n".join(examples)


# In[9]:


# -------------------------------
# 4. PREDICT FUNCTION
# -------------------------------
def predict_county(d):
    demo = ", ".join([f"{col}:{d.get(col, '')}" for col in demo_cols])
    prompt = f"""
You are a model predicting the percent margin of support for abortion ballot initiatives
(based on demographics of each county).

{FEW_SHOT_CONTEXT}

Now predict the likely outcome margin for this county (positive = more Yes votes):
County: {d.get('county')}, {d.get('state')}
Demographics: {demo}
Answer with only a number, no text.
"""
    try:
        response = ollama.generate(model=MODEL_NAME, prompt=prompt)
        text = response['response'].strip()
        # Try to parse numeric
        import re
        match = re.search(r'-?\d+(\.\d+)?', text)
        return float(match.group()) if match else None
    except Exception as e:
        print("Error:", e)
        return None


# In[ ]:


# -------------------------------
# 5. RUN PREDICTIONS
# -------------------------------
demo_df["predicted_margin"] = [
    predict_county(row) for _, row in tqdm(demo_df.iterrows(), total=len(demo_df))
]

demo_df.to_csv(OUTPUT_FILE, index=False)
print(f"✅ Predictions saved to {OUTPUT_FILE}")


# In[ ]:




