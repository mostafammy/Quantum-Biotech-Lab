# Quantum-Biotech Lab

**Author:** Mostafa Yaser
**Focus:** Hybrid Quantum-Classical Algorithms for Medicine
**Stack:** Qiskit, PySCF, Scikit-Learn

## 📂 Repository Structure

### 01_Molecular_Dynamics (Computational Chemistry)
* **Experiment:** `H2_dissociation_curve.py`
* **Goal:** Simulate the Potential Energy Surface (PES) of Hydrogen using the VQE algorithm.
* **Result:** Achieved 98.2% accuracy against Full Configuration Interaction (FCI) benchmarks.
* **Visual:** See `bond_plot.png` for the binding curve.

### 02_Oncology_Classifier (Medical AI)
* **Experiment:** `qsvm_cancer_detection.py`
* **Goal:** Classify breast cancer biopsies (WDBC dataset) using a Quantum Support Vector Machine.
* **Method:** Projected patient data into a high-dimensional Hilbert space using a `ZZFeatureMap` to separate non-linear malignant patterns.
* **Result:** 80.0% Diagnostic Accuracy on the testing cohort.

## 🚀 Quick Start
1. Install dependencies: `pip install -r requirements.txt`
2. Run chemistry sim: `python 01_Molecular_Dynamics/H2_dissociation_curve.py`
3. Run cancer AI: `python 02_Oncology_Classifier/qsvm_cancer_detection.py`