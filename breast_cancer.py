#benjamin laughton CIS2541 project 2 - 7/20/2025

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

#setting plot style
plt.style.use('default')
sns.set_palette("husl")

print ("-=" * 22)
print ("¡!" * 22 )
print ("Breast Cancer Classification using SVM")
print ("¡!" * 22 )
print ("-=" * 22)

#step 1: load dataset

print("Dataset Loading...")
print ("-=" * 22)

#load dataset from sklearn
data = datasets.load_breast_cancer()

#split into features (X) and target (Y)
X = data.data  # Features (30 numerical features)
y = data.target  # Target (0 = malignant, 1 = benign)

print(f"Dataset Loaded.")
print(f"features shape: {X.shape}")
print(f"target shape: {y.shape}")
print(f"feature names: {len(data.feature_names)} features")
print(f"target names: {data.target_names}")

#step 2: convert data to a dataframe
print ("-=" * 22)
print("Converting to DataFrame...")
print ("-=" * 22)

df = pd.DataFrame(X, columns=data.feature_names)
df['target'] = y
print("DataFrame created!")
print(f"DataFrame shape: {df.shape}")

#step 3: do some EDA(exploratory data analysis)
print ("-=" * 22)
print("Exploring Data...")
print ("-=" * 22)

print("First 5 rows of the dataset:")
print(df.head())

print("\nSummary Statistics:")
print(df.describe())

print("Checking for Missing Values...")
missing_values = df.isnull().sum()
print(f"Total missing values: {missing_values.sum()}")
if missing_values.sum() == 0:
    print("No missing values found!")



#step 4: visualize the distribution of the target variable
print ("-=" * 22)
print("Creating Data Visualizations...")
print ("-=" * 22)

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

target_counts = df['target'].value_counts()
axes[0, 0].pie(target_counts.values, labels=['Malignant', 'Benign'], autopct='%1.1f%%', startangle=90)
axes[0, 0].set_title('Distribution of Target Variable')

important_features = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 
                     'mean smoothness', 'mean compactness', 'mean concavity', 'target']
corr_subset = df[important_features].corr()

sns.heatmap(corr_subset, annot=False, cmap="coolwarm", ax=axes[0, 1])
axes[0, 1].set_title('Correlation Matrix (Selected Features)')

axes[1, 0].hist(df['mean radius'], bins=30, alpha=0.7, color='skyblue')
axes[1, 0].set_title('Distribution of Mean Radius')
axes[1, 0].set_xlabel('Mean Radius')
axes[1, 0].set_ylabel('Frequency')

malignant = df[df['target'] == 0]
benign = df[df['target'] == 1]

axes[1, 1].scatter(malignant['mean radius'], malignant['mean texture'], 
                  alpha=0.6, label='Malignant', color='red')
axes[1, 1].scatter(benign['mean radius'], benign['mean texture'], 
                  alpha=0.6, label='Benign', color='blue')
axes[1, 1].set_xlabel('Mean Radius')
axes[1, 1].set_ylabel('Mean Texture')
axes[1, 1].set_title('Scatter Plot: Mean Radius vs Mean Texture')
axes[1, 1].legend()

plt.tight_layout()
plt.show()

print("Visualizations created!")

#step 5: create a standard scaler to standardize the features
print ("-=" * 22)
print("Standardizing Features...")
print ("-=" * 22)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Features standardized successfully!")
print(f"Original feature mean (first feature): {X[:, 0].mean():.4f}")
print(f"Scaled feature mean (first feature): {X_scaled[:, 0].mean():.4f}")
print(f"Original feature std (first feature): {X[:, 0].std():.4f}")
print(f"Scaled feature std (first feature): {X_scaled[:, 0].std():.4f}")

#step 6: split data into training and testing sets
print ("-=" * 22)
print("Splitting data into training and testing sets...")
print ("-=" * 22)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, 
    test_size=0.2, 
    random_state=42
)

print(f"Training features shape: {X_train.shape}")
print(f"Testing features shape: {X_test.shape}")
print(f"Training target shape: {y_train.shape}")
print(f"Testing target shape: {y_test.shape}")


#step 7: build and evaluate SVM model
print ("-=" * 22)
print("Building and evalutating SVM model...")
print ("-=" * 22)
svm_linear = SVC(kernel='linear', random_state=42)
svm_rbf = SVC(kernel='rbf', random_state=42)
svm_poly = SVC(kernel='poly', random_state=42)

models = {
    'Linear': svm_linear,
    'RBF': svm_rbf,
    'Polynomial': svm_poly
}

results = {}

for name, model in models.items():
    print(f"\n{name} Kernel SVM:")
  
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
  
    results[name] = {
        'accuracy': accuracy,
        'f1_score': f1,
        'predictions': y_pred
    }
    
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  F1 Score: {f1:.4f}")

#step 8: confusion matrix
print ("-=" * 22)
print("Creating Confusion Matrix Visualization...")
print ("-=" * 22)

# Create confusion matrix plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, (name, model) in enumerate(models.items()):
    # Get predictions
    y_pred = results[name]['predictions']
    
    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
    axes[i].set_title(f'Confusion Matrix - {name} Kernel')
    axes[i].set_xlabel('Predicted')
    axes[i].set_ylabel('Actual')
    axes[i].set_xticklabels(['Malignant', 'Benign'])
    axes[i].set_yticklabels(['Malignant', 'Benign'])

plt.tight_layout()
plt.show()

print("\n9. DETAILED CLASSIFICATION REPORTS")
print ("-=" * 22)

for name, model in models.items():
    y_pred = results[name]['predictions']
    print(f"\n{name} Kernel Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))

# SUMMARY OF RESULTS
print("\n10. SUMMARY OF RESULTS")
print ("-=" * 22)
print(f"{'Model':<12} {'Accuracy':<10} {'F1 Score':<10}")
print ("--" * 22)

for name, result in results.items():
    print(f"{name:<12} {result['accuracy']:<10.4f} {result['f1_score']:<10.4f}")

print ("-=" * 22)

# Find best performing model
best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
print(f"\n Best performing model: {best_model[0]} Kernel")
print(f"   Best accuracy: {best_model[1]['accuracy']:.4f}")
print(f"   Best F1 score: {best_model[1]['f1_score']:.4f}")

print ("-=" * 22)



    #sns.heatmap(confusion_matrix(y_test, y_pred_linear), annot=True,
#fmt='d', cmap='Blues')
#plt.title('Confusion Matrix for Linear Kernel')
#plt.xlabel('Predicted')
#plt.ylabel('Actual')
#plt.show()
