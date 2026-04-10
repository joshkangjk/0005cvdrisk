import pandas as pd
import numpy as np

def load_and_clean_data(filepath):
    """Loads dataset, removes outliers using IQR, and engineers new features."""
    # Load dataset
    df = pd.read_csv(filepath, sep=';')
    df = df.drop('id', axis=1)

    # IQR Outlier Removal
    combined_filter = pd.Series(True, index=df.index)
    for var in ['height', 'weight', 'ap_hi', 'ap_lo']:
        Q1 = df[var].quantile(0.25)
        Q3 = df[var].quantile(0.75)
        IQR = Q3 - Q1
        var_filter = (df[var] >= (Q1 - 1.5 * IQR)) & (df[var] <= (Q3 + 1.5 * IQR))
        combined_filter &= var_filter
    
    df_clean = df.loc[combined_filter].copy()

    # Feature Engineering
    df_clean['age'] = df_clean['age'] / 365
    df_clean['gender'] = df_clean['gender'].apply(lambda x: 'F' if x == 1 else 'M')
    
    chol_map = {1: 'Normal', 2: 'Above Normal', 3: 'Well Above Normal'}
    df_clean['cholesterol'] = df_clean['cholesterol'].map(chol_map)
    df_clean['gluc'] = df_clean['gluc'].map(chol_map)

    # Calculate BMI and MAP
    df_clean['bmi'] = (df_clean['weight'] / ((df_clean['height'] / 100) ** 2)).round(3)
    df_clean['map'] = ((df_clean['ap_hi'] + 2 * df_clean['ap_lo']) / 3).round(3)

    return df_clean