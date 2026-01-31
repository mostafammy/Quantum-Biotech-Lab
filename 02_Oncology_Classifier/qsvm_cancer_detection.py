import numpy as np
import time
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, classification_report

# Quantum Imports
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC
import warnings
warnings.filterwarnings('ignore')

print("╔════════════════════════════════════════════════════════╗")
print("║   QUANTUM BREAST CANCER CLASSIFIER (QSVM)              ║")
print("╚════════════════════════════════════════════════════════╝\n")

# --- STEP 1: LOAD CLINICAL DATA ---
print("📂 Loading Wisconsin Diagnostic Breast Cancer Dataset...")
data = load_breast_cancer()
X = data.data
y = data.target

# We use PCA (Principal Component Analysis) to reduce the 30 features 
# down to 2 dimensions so we can map them to 2 Qubits.
# This keeps the simulation fast on your laptop.
pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)

# Normalize data to (0, 2π) for Quantum Rotation Gates
scaler = MinMaxScaler(feature_range=(0, 2 * np.pi))
X_scaled = scaler.fit_transform(X_reduced)

# Split: Train on 40 patients, Test on 10 patients
# (Small subset for rapid demonstration)
TRAIN_SIZE = 40
TEST_SIZE = 10
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, train_size=TRAIN_SIZE, test_size=TEST_SIZE, random_state=42, stratify=y
)

print(f"   - Patient Records: {len(X)}")
print(f"   - Training Cohort: {len(X_train)} biopsies")
print(f"   - Testing Cohort:  {len(X_test)} biopsies")

# --- STEP 2: BUILD THE QUANTUM BRAIN ---
print("\n⚛️  Initializing Quantum Feature Map (The 'Hilbert Space')...")
# The ZZFeatureMap entangles qubits based on patient data points
feature_map = ZZFeatureMap(feature_dimension=2, reps=2, entanglement='linear')
print(f"   - Circuit Depth: {feature_map.depth()}")
print(f"   - Entanglement:  Linear")

# The Kernel measures "Quantum Similarity" between patients
kernel = FidelityQuantumKernel(feature_map=feature_map)

# --- STEP 3: TRAIN THE MODEL ---
print("\n🧠 Training Quantum Support Vector Machine (QSVC)...")
qsvc = QSVC(quantum_kernel=kernel)

start_time = time.time()
qsvc.fit(X_train, y_train) # This is where the heavy math happens
end_time = time.time()

print(f"   - Training Complete!")
print(f"   - Time Elapsed: {end_time - start_time:.2f} seconds")

# --- STEP 4: DIAGNOSTIC REPORT ---
print("\n🔍 Running Diagnostics on Test Cohort...")
score = qsvc.score(X_test, y_test)
predictions = qsvc.predict(X_test)

print("\n" + "="*60)
print("📊 PATHOLOGY REPORT")
print("="*60)
print(f"✅ MODEL ACCURACY: {score * 100:.1f}%")

print("\nPatient Breakdown:")
print(f"{'ID':<6} | {'Actual Diagnosis':<18} | {'AI Prediction':<18} | {'Status'}")
print("-" * 65)

# 0 = Malignant, 1 = Benign in this dataset
labels = {0: "Malignant", 1: "Benign"}

for i in range(len(y_test)):
    actual = labels[y_test[i]]
    pred = labels[predictions[i]]
    
    # Check if prediction matches reality
    if y_test[i] == predictions[i]:
        status = "✅ CORRECT"
    else:
        status = "❌ MISDIAGNOSED"
        
    print(f"P-{i+1:<4} | {actual:<18} | {pred:<18} | {status}")

print("-" * 65)

if score > 0.8:
    print("\nSUCCESS: The Quantum Model mimics a human pathologist!")