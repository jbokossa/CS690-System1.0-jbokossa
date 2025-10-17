#!/usr/bin/env python
# coding: utf-8

# In[2]:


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

#ChatGPT
import json
import openai
import faiss


# In[3]:


data_initiative = pd.read_csv('merged_abortion_data.csv')
data = pd.read_csv('merged_data.csv')


# In[4]:


#clean both dataframes to numerics
def toNumeric():
    #removes unnecessary columns for cleaning
    excluded = ['State', 'County']
    selected = [col for col in data_initiative if col not in excluded]
    selected2 = [col for col in data if col not in excluded]

    #conversion of abortion dataframe to numerics
    for col in selected:
        data_initiative[col] = (
        data_initiative[col]
        .astype(str)  # Ensure all values are strings for cleaning
        .str.strip()  # Remove leading/trailing whitespace
        .str.replace(r'[^0-9.\-]', '', regex=True)  # Keep only numbers, decimal points, and negatives
        )
        data_initiative[col] = pd.to_numeric(data_initiative[col], errors='coerce')

    #conversion of non-abortion dataframe to numerics
    for col in selected2:
        data[col] = (
        data[col]
        .astype(str)  # Ensure all values are strings for cleaning
        .str.strip()  # Remove leading/trailing whitespace
        .str.replace(r'[^0-9.\-]', '', regex=True)  # Keep only numbers, decimal points, and negatives
        )
        data[col] = pd.to_numeric(data[col], errors='coerce')


# In[5]:


toNumeric()


# In[6]:


# Compute correlation matrix
corr_df = data_initiative.drop(columns=['County','State'])
correlation_matrix = corr_df.corr()

# Focus on correlations with the target variable
target_correlation = correlation_matrix['%abortion-margin'].sort_values(ascending=False)
print(target_correlation)

# Plot heatmap for visualization
plt.figure(figsize=(14, 8))
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation Heatmap")
plt.show()


# In[ ]:




