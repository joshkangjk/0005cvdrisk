from src.data_cleaning import load_and_clean_data
from src.models import train_random_forest, train_neural_network
from src.eda import generate_eda_plots  # <-- Import it here

if __name__ == "__main__":
    dataset_path = 'data/cardio_train.csv'
    
    print("Loading and cleaning data...")
    cleaned_df = load_and_clean_data(dataset_path)
    
    # Generate the plots
    generate_eda_plots(cleaned_df, output_dir="plots")
    
    # Train the models
    rf_model = train_random_forest(cleaned_df)
    nn_model = train_neural_network(cleaned_df)