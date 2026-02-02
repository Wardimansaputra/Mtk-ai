import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --- BAGIAN 1: LOAD & PERSIAPAN DATA ---
df = pd.read_csv(url, sep=';')

# Intip data
print("5 Baris Pertama Data:")
print(df.head())

# Preprocessing: Ubah 'quality' menjadi Binary Classification
# Misal: Quality >= 7 adalah '1' (Good), sisanya '0' (Not Good)
df['target'] = df['quality'].apply(lambda x: 1 if x >= 7 else 0)

# Hapus kolom quality asli agar tidak bocor ke training
X = df.drop(['quality', 'target'], axis=1)
y = df['target']

# Split Data (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- BAGIAN 2: ADABOOST MODEL ---
# Kita gunakan Decision Stump (Tree dengan kedalaman 1) sebagai base learner
base_estimator = DecisionTreeClassifier(max_depth=1)

# Inisialisasi AdaBoost
ada_model = AdaBoostClassifier(
    estimator=base_estimator,
    n_estimators=50,       # Jumlah iterasi (stumps)
    learning_rate=1.0,
    algorithm='SAMME',     # Gunakan algoritma standar boosting
    random_state=42
)

# Training
ada_model.fit(X_train, y_train)

# --- BAGIAN 3: EVALUASI ---
y_pred = ada_model.predict(X_test)

print("\n=== HASIL ADABOOST (RED WINE) ===")
print(f"Akurasi: {accuracy_score(y_test, y_pred):.2f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Fitur Paling Berpengaruh
import matplotlib.pyplot as plt
feature_importance = ada_model.feature_importances_
sorted_idx = np.argsort(feature_importance)
plt.barh(range(len(sorted_idx)), feature_importance[sorted_idx], align='center')
plt.yticks(range(len(sorted_idx)), np.array(X.columns)[sorted_idx])
plt.title('Feature Importance - Red Wine')
plt.show()