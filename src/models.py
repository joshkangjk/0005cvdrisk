import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

def train_random_forest(df):
    """Trains and evaluates a Random Forest classifier."""
    print("\n--- Training Random Forest ---")
    X = df[['age', 'bmi', 'map', 'cholesterol', 'gluc', 'active', 'gender', 'smoke', 'alco']]
    y = df['cardio']

    # Encode categorical features
    encoder = OrdinalEncoder(categories=[
        ['Normal', 'Above Normal', 'Well Above Normal'],
        ['Normal', 'Above Normal', 'Well Above Normal'],
        ['F', 'M']
    ])
    
    # Avoid SettingWithCopyWarning by explicitly acting on a copy if necessary
    X_encoded = X.copy()
    X_encoded[['cholesterol', 'gluc', 'gender']] = encoder.fit_transform(X[['cholesterol', 'gluc', 'gender']])

    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    print(f'Random Forest Test Accuracy: {accuracy_score(y_test, y_pred):.5f}')
    print(classification_report(y_test, y_pred))
    
    return rf

def train_neural_network(df):
    """Trains and evaluates an Artificial Neural Network."""
    print("\n--- Training Neural Network ---")
    # Using your best ANN feature set
    X = df[['age', 'cholesterol', 'gluc', 'smoke', 'active', 'gender', 'alco', 'ap_hi', 'ap_lo', 'height', 'weight']]
    y = df['cardio']

    # Encode categorical features
    encoder = OrdinalEncoder(categories=[
        ['Normal', 'Above Normal', 'Well Above Normal'],
        ['Normal', 'Above Normal', 'Well Above Normal'],
        ['F', 'M']
    ])
    
    X_encoded = X.copy()
    X_encoded[['cholesterol', 'gluc', 'gender']] = encoder.fit_transform(X[['cholesterol', 'gluc', 'gender']])

    # Standardize numerical features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Build model
    model = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    # Train model (suppressing verbose output for cleaner terminal)
    model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test), callbacks=[early_stopping], verbose=0)

    # Evaluate
    _, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f'Neural Network Test Accuracy: {test_accuracy:.5f}')
    
    return model