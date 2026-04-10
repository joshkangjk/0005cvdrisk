import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Import your cleaning function
from src.data_cleaning import load_and_clean_data

def create_categorical_features(df):
    """Recreates the categorical features needed specifically for visualizations."""
    df_vis = df.copy()
    
    # Age Category
    def categorize_age(age):
        if age <= 30: return '26-30'
        elif age <= 35: return '31-35'
        elif age <= 40: return '36-40'
        elif age <= 45: return '41-45'
        elif age <= 50: return '46-50'
        elif age <= 55: return '51-55'
        elif age <= 60: return '56-60'
        else: return '61-65'
    df_vis['age_cat'] = df_vis['age'].apply(categorize_age)

    # BMI Category
    def categorize_bmi(bmi):
        if bmi < 18.5: return 'Underweight'
        elif bmi < 25: return 'Healthy'
        elif bmi < 30: return 'Overweight'
        elif bmi < 40: return 'Obesity'
        else: return 'Severe Obesity'
    df_vis['bmi_cat'] = df_vis['bmi'].apply(categorize_bmi)

    # MAP Category
    def categorize_map(map_val):
        if map_val < 93.33: return 'Optimal'
        elif map_val < 99.01: return 'Normal'
        elif map_val < 105.68: return 'High Normal'
        elif map_val < 119.01: return 'Hypertension I'
        elif map_val < 132.34: return 'Hypertension II'
        else: return 'Hypertension III'
    df_vis['map_cat'] = df_vis['map'].apply(categorize_map)
    
    return df_vis

def generate_eda_plots(df, output_dir="plots"):
    """Generates and saves exploratory data analysis plots."""
    print(f"\n--- Generating EDA Plots into '{output_dir}/' ---")
    
    # Create the output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Set seaborn style
    sns.set_theme(style="whitegrid")
    
    # 1. Correlation Heatmap
    print("Generating Correlation Heatmap...")
    plt.figure(figsize=(10, 8))
    numeric_vars = ['age', 'height', 'weight', 'bmi', 'ap_hi', 'ap_lo', 'map']
    sns.heatmap(df[numeric_vars].corr(), vmin=-1, vmax=1, annot=True, fmt='.2f', cmap="coolwarm")
    plt.title("Correlation Matrix of Numeric Variables")
    plt.savefig(f"{output_dir}/01_correlation_heatmap.png", bbox_inches='tight')
    plt.close()

    # Create visualization categories
    df_vis = create_categorical_features(df)

    # 2. CVD Risk by Age Range
    print("Generating Age Risk Barplot...")
    age_cardiac_count = df_vis.groupby(['age_cat', 'cardio']).size().reset_index(name='count')
    plt.figure(figsize=(10, 6))
    sns.barplot(x='age_cat', y='count', hue='cardio', data=age_cardiac_count)
    plt.title("The Risk of CVD by Age Range")
    plt.xlabel("Age Range")
    plt.ylabel("CVD Count")
    plt.legend(title='CVD (0 - NO, 1 - YES)', loc='upper left')
    plt.savefig(f"{output_dir}/02_cvd_by_age.png", bbox_inches='tight')
    plt.close()

    # 3. Probability of CVD by BMI
    print("Generating BMI Probability Plot...")
    prob_bmi = df_vis.groupby('bmi_cat')['cardio'].agg(['count', 'sum']).reset_index()
    prob_bmi['prob'] = prob_bmi['sum'] / prob_bmi['count']
    plt.figure(figsize=(10, 6))
    sns.barplot(x='bmi_cat', y='prob', data=prob_bmi, order=prob_bmi.sort_values('prob').bmi_cat)
    plt.title('Probability of CVD by BMI Category')
    plt.xlabel('BMI Category')
    plt.ylabel('Probability of CVD')
    plt.ylim(0, 0.8)
    plt.savefig(f"{output_dir}/03_prob_by_bmi.png", bbox_inches='tight')
    plt.close()

    # 4. Probability of CVD by MAP
    print("Generating MAP Probability Plot...")
    prob_map = df_vis.groupby('map_cat')['cardio'].agg(['count', 'sum']).reset_index()
    prob_map['prob'] = prob_map['sum'] / prob_map['count']
    plt.figure(figsize=(10, 6))
    sns.barplot(x='map_cat', y='prob', data=prob_map, order=['Optimal','Normal','High Normal','Hypertension I','Hypertension II', 'Hypertension III'])
    plt.title('Probability of CVD by MAP Category')
    plt.xlabel('MAP Category')
    plt.ylabel('Probability of CVD')
    plt.ylim(0, 1)
    plt.savefig(f"{output_dir}/04_prob_by_map.png", bbox_inches='tight')
    plt.close()

    print("EDA plots generated successfully!")

if __name__ == "__main__":
    # If you run this script directly, it will execute the following:
    dataset_path = '../data/cardio_train.csv' # Assuming you run this from the 'src' folder
    
    # Check if data exists before running
    if os.path.exists(dataset_path):
        cleaned_data = load_and_clean_data(dataset_path)
        generate_eda_plots(cleaned_data, output_dir="../plots")
    else:
        print(f"Error: Could not find dataset at {dataset_path}. Please check your path.")