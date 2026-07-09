# ==========================================
# TITANIC DATA PREPROCESSING
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from datetime import datetime

# ------------------------------------------
# Step 1 : Load Dataset
# ------------------------------------------

df = pd.read_csv("titanic_data.csv")

print("\n========== ORIGINAL DATASET ==========\n")
print(df.head())

# ------------------------------------------
# Step 2 : Dataset Information
# ------------------------------------------

print("\n========== DATASET INFORMATION ==========\n")
print(df.info())

print("\nShape of Dataset :", df.shape)

print("\nColumns :")
print(df.columns)

# ------------------------------------------
# Step 3 : Check Missing Values
# ------------------------------------------

print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

# ------------------------------------------
# Step 4 : Handle Missing Values
# ------------------------------------------

df["age"] = df["age"].fillna(df["age"].median())

df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

df["embark_town"] = df["embark_town"].fillna(df["embark_town"].mode()[0])

print("\n========== AFTER HANDLING MISSING VALUES ==========\n")
print(df.isnull().sum())

# ------------------------------------------
# Step 5 : Age Binning
# ------------------------------------------

bins = [0, 18, 35, 60, 100]

labels = [
    "Child",
    "Young Adult",
    "Adult",
    "Senior Citizen"
]

df["Age_Group"] = pd.cut(
    df["age"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

print("\n========== AGE BINNING ==========\n")
print(df[["age", "Age_Group"]].head(20))

# ------------------------------------------
# Step 6 : Remove Unnecessary Column
# ------------------------------------------

df.drop("deck", axis=1, inplace=True)

print("\n'deck' column removed.")

# ------------------------------------------
# Step 7 : Remove Duplicate Rows
# ------------------------------------------

print("\nDuplicate Rows :", df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("Shape After Removing Duplicates :", df.shape)

# ------------------------------------------
# Step 8 : Convert Boolean Columns
# ------------------------------------------

df["adult_male"] = df["adult_male"].astype(int)

df["alone"] = df["alone"].astype(int)

# ------------------------------------------
# Step 9 : Encode Categorical Variables
# ------------------------------------------
# NOTE:
# Age_Group is NOT included because we want
# Child / Adult / Senior Citizen to remain
# as words.

categorical_columns = [
    "sex",
    "embarked",
    "class",
    "who",
    "embark_town",
    "alive"
]

df = pd.get_dummies(
    df,
    columns=[
        "sex",
        "embarked",
        "class",
        "who",
        "embark_town",
        "alive"
    ],
    drop_first=True,
    dtype=int
)

print("\n========== AFTER ENCODING ==========\n")
print(df.head())

# ------------------------------------------
# Step 10 : Detect Outliers
# ------------------------------------------

plt.figure(figsize=(6,4))

plt.boxplot(df["fare"])

plt.title("Fare Boxplot")

plt.ylabel("Fare")

plt.savefig("fare_boxplot.png")

plt.close()

print("\nBoxplot saved as fare_boxplot.png")

# ------------------------------------------
# Step 11 : Feature Scaling
# ------------------------------------------

scaler = StandardScaler()

numerical_columns = [
    "age",
    "fare",
    "sibsp",
    "parch"
]

df[numerical_columns] = scaler.fit_transform(
    df[numerical_columns]
)

print("\n========== AFTER FEATURE SCALING ==========\n")
print(df.head())

# ------------------------------------------
# Step 12 : Train-Test Split
# ------------------------------------------

X = df.drop("survived", axis=1)

y = df["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n========== TRAIN TEST SPLIT ==========\n")

print("X_train Shape :", X_train.shape)

print("X_test Shape  :", X_test.shape)

print("y_train Shape :", y_train.shape)

print("y_test Shape  :", y_test.shape)

# ------------------------------------------
# Step 13 : Save Dataset
# ------------------------------------------

filename = f"preprocessed_titanic.csv"

df.to_csv(filename, index=False)

print("\n===================================")
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("===================================")

print("\nDataset saved as :", filename)

print("\n========== FINAL DATASET ==========\n")
print(df.head())

print("\nFinal Dataset Shape :", df.shape)