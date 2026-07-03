import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder

def preprocess_data(input_path, output_path):
    # Ensure output folder exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # --- LOAD DATA ---
    print("Loading data...")
    df = pd.read_csv(input_path)
    
    # 1. Menghapus Data Kosong (Missing Values)
    initial_shape = df.shape
    df = df.dropna()
    print(f"Missing values handled. Dropped {initial_shape[0] - df.shape[0]} rows.")

    # 2. Menghapus Data Duplikat
    initial_shape = df.shape
    df = df.drop_duplicates()
    print(f"Duplicates handled. Dropped {initial_shape[0] - df.shape[0]} rows.")

    # 3. Encoding Data Kategorikal
    le = LabelEncoder()
    df['Gender'] = le.fit_transform(df['Gender']) # Female=0, Male=1
    print("Categorical encoding applied to 'Gender'.")

    # 4. Binning (Pengelompokan Data)
    # Grouping Age into 3 categories: 0=Young, 1=Middle, 2=Senior
    bins = [0, 30, 50, 100]
    labels = [0, 1, 2] 
    df['Age_Group'] = pd.cut(df['Age'], bins=bins, labels=labels)
    # Drop original Age column as we now have Age_Group
    df = df.drop('Age', axis=1) 
    print("Binning applied to 'Age' column.")

    # 5. Deteksi dan Penanganan Outlier (Using IQR on Annual Income)
    Q1 = df['Annual Income (k$)'].quantile(0.25)
    Q3 = df['Annual Income (k$)'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Filter out outliers
    df = df[(df['Annual Income (k$)'] >= lower_bound) & (df['Annual Income (k$)'] <= upper_bound)]
    print("Outliers handled for 'Annual Income (k$)'.")

    # 6. Normalisasi atau Standarisasi Fitur
    scaler = StandardScaler()
    # Drop CustomerID as it is not useful for Machine Learning
    df = df.drop('CustomerID', axis=1)
    
    cols_to_scale = ['Annual Income (k$)', 'Spending Score (1-100)']
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
    print("Standardization applied to numerical features.")

    # --- SAVE RESULT ---
    df.to_csv(output_path, index=False)
    print(f"\n Preprocessing Complete! Cleaned data saved to: {output_path}")

if __name__ == "__main__":
    # Define paths based on the required repository structure
    raw_file = 'Eksperimen_SML_Steven-Yap\Mall_Customers_Raw.csv'
    processed_file = 'preprocessing/mall_customers_preprocessing/cleaned_data.csv'
    
    # Execute the preprocessing function
    preprocess_data(raw_file, processed_file)