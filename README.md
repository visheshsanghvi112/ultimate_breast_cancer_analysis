# Breast Cancer Prediction with Various Machine Learning Models

**Author:** VISHESHSANGHVI  
**Contact:** visheshsanghvi112@gmail.com  
**Project:** Breast Cancer Detection using Machine Learning

This project demonstrates how to use various machine learning models to predict breast cancer based on the **Coimbra Breast Cancer Dataset**. The dataset contains medical data with features such as `Age`, `BMI`, `Glucose`, `Insulin`, etc., and the task is to classify patients as either `healthy` (0) or having `cancer` (1).

> **Note:** This project is for educational and research purposes only. It should not be used for actual medical diagnosis or treatment decisions.

## Overview

In this repository, we explore multiple machine learning models and techniques to classify breast cancer. We also address class imbalance by applying data resampling techniques such as **SMOTE** (Synthetic Minority Over-sampling Technique) and **ADASYN** (Adaptive Synthetic Sampling). The models evaluated in this project include:

- **Support Vector Machine (SVM)**
- **Logistic Regression**
- **Random Forest Classifier**
- **Decision Tree Classifier**

We compare the performance of these models both with and without resampling techniques, and assess the models using various performance metrics like **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **AUC-ROC**.

## Dataset

The **Coimbra Breast Cancer Dataset** contains **116 patient records** with the following 9 features:

- **Age** - Patient's age
- **BMI (Body Mass Index)** - Body Mass Index
- **Glucose** - Blood glucose levels
- **Insulin** - Blood insulin levels  
- **HOMA (Homeostasis Model Assessment)** - Insulin resistance measure
- **Leptin** - Hormone that regulates energy balance
- **Adiponectin** - Protein hormone involved in glucose regulation
- **Resistin** - Hormone that affects insulin sensitivity
- **MCP.1** - Monocyte chemoattractant protein-1

**Dataset Characteristics:**
- **Total Samples:** 116 patients
- **Features:** 9 numerical features
- **Target Classes:** Binary classification
  - `0` represents healthy (non-cancer) - Class 1 in original dataset
  - `1` represents cancer - Class 2 in original dataset
- **Class Distribution:** Imbalanced dataset (more healthy patients than cancer patients)

The dataset is used for binary classification, where the goal is to predict whether a patient is healthy or has cancer based on these biomarker measurements.

## Project Structure

The repository contains several Python scripts that perform different tasks related to training models, evaluating their performance, and comparing results. Below are the scripts included in the repository:

### Scripts

1. **`adasyn.py`**  
   This script applies the **ADASYN** resampling technique to balance the dataset, trains multiple machine learning models (SVM, Logistic Regression, Random Forest, Decision Tree), and evaluates their performance.

2. **`adasyn_comb.py`**  
   Similar to `adasyn.py`, but this script compares the performance of the models using ADASYN and visualizes the results using ROC curves.

3. **`orignaldataset.py`**  
   This script trains and evaluates the models on the **original dataset** (without any resampling) and visualizes the ROC curves for each model individually.

4. **`orignaldataset_comb.py`**  
   An extended version of `orignaldataset.py`, this script compares multiple models (SVM, Logistic Regression, Random Forest, Decision Tree) on the original dataset, without oversampling, and plots their ROC curves on a single comparison chart.

5. **`smote.py`**  
   This script applies the **SMOTE** technique to balance the dataset and evaluates the performance of different models (SVM, Logistic Regression, Random Forest, Decision Tree).

6. **`smote_comb.py`**  
   Similar to `smote.py`, this script compares the performance of multiple models using SMOTE for balancing the dataset and visualizes the ROC curves for all models on a single comparison chart.

### Key Features

- **SMOTE and ADASYN**: Both scripts using these techniques apply resampling to handle imbalanced datasets, which helps improve the performance of classifiers on minority classes.
  
- **Model Evaluation**: Each script evaluates models using metrics like **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **AUC-ROC**.
  
- **ROC Curve**: The scripts also generate and compare **ROC curves** to visualize how well each model distinguishes between the two classes (healthy vs cancer).

## Dependencies

Ensure you have the following Python libraries installed:

- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `imbalanced-learn`

To install the required libraries, use the following command:

```bash
pip install numpy pandas scikit-learn matplotlib imbalanced-learn
```

## Usage

### Clone the Repository

Clone the repository to your local machine:

```bash
git clone https://github.com/VISHESHSANGHVI/Breast-Cancer-Detection.git
cd Breast-Cancer-Detection
```

### Running the Scripts

After cloning the repository and navigating to the project directory, you can run any of the provided scripts. Below are examples of how to run each script:

1. **Run ADASYN resampling script**:
   ```bash
   python adasyn.py
   ```

2. **Run ADASYN combined results script (comparison and ROC curve)**:
   ```bash
   python adasyn_comb.py
   ```
   
3. **Run Original dataset script (without resampling)**:
   ```bash
   python orignaldataset.py
   ```
   
4. **Run Original dataset combined results script**:
   ```bash
   python orignaldataset_comb.py
   ```
   
5. **Run SMOTE resampling script**:
   ```bash
   python smote.py
   ```
   
6. **Run SMOTE combined results script (comparison and ROC curve)**:
   ```bash
   python smote_comb.py
   ```
   
## Example of Expected Output

Each script will output the following evaluation metrics for the models being evaluated:

For each model, you will see a summary similar to this:

### SVM Model Evaluation:
```plaintext
Accuracy: 0.91
Precision: 0.85
Recall: 0.94
F1-Score: 0.89
AUC-ROC: 0.93
```

### Random Forest Model Evaluation:
```plaintext
Accuracy: 0.92
Precision: 0.88
Recall: 0.94
F1-Score: 0.91
AUC-ROC: 0.95
```

### Logistic Regression Model Evaluation:
```plaintext
Accuracy: 0.90
Precision: 0.83
Recall: 0.93
F1-Score: 0.88
AUC-ROC: 0.92
```

### Decision Tree Model Evaluation:
```plaintext
Accuracy: 0.87
Precision: 0.80
Recall: 0.91
F1-Score: 0.85
AUC-ROC: 0.89
```

## Model Evaluation Metrics

Each script evaluates the models using the following metrics:

- **Accuracy**: The percentage of correct predictions made by the model.
- **Precision**: The percentage of positive predictions that were correct.
- **Recall**: The percentage of actual positives that were correctly identified.
- **F1-Score**: The harmonic mean of precision and recall.
- **AUC-ROC**: The area under the Receiver Operating Characteristic curve. A higher AUC indicates better performance in distinguishing between the positive and negative classes.

## ROC Curves

Each script generates **ROC curves** for the models, which help visualize how well each model distinguishes between the two classes (healthy vs cancer). The **AUC-ROC** score quantifies the performance, where higher values (closer to 1) indicate better classification performance.

## Results Comparison

After running the scripts, you will see the model performance across different techniques and resampling methods. The **AUC-ROC** scores are particularly useful for comparing the performance of the classifiers.

### Example: Comparison of Models with Resampling (SMOTE and ADASYN)

| Model           | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|-----------------|----------|-----------|--------|----------|---------|
| SVM             | 0.91     | 0.85      | 0.94   | 0.89     | 0.93    |
| Random Forest   | 0.92     | 0.88      | 0.94   | 0.91     | 0.95    |
| Logistic Reg.   | 0.90     | 0.83      | 0.93   | 0.88     | 0.92    |
| Decision Tree   | 0.87     | 0.80      | 0.91   | 0.85     | 0.89    |

### Example: Comparison of Models without Resampling (Original Dataset)

| Model           | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|-----------------|----------|-----------|--------|----------|---------|
| SVM             | 0.89     | 0.84      | 0.91   | 0.87     | 0.91    |
| Random Forest   | 0.90     | 0.86      | 0.92   | 0.89     | 0.93    |
| Logistic Reg.   | 0.88     | 0.81      | 0.90   | 0.85     | 0.90    |
| Decision Tree   | 0.85     | 0.78      | 0.88   | 0.83     | 0.87    |

## Conclusion

This project demonstrates the effectiveness of different machine learning models for breast cancer classification, both with and without resampling techniques. The results show that using **SMOTE** or **ADASYN** can significantly improve model performance, particularly in terms of recall and AUC-ROC.

Key findings:
- **Random Forest** typically achieves the highest AUC-ROC scores
- **SMOTE and ADASYN** resampling techniques improve minority class detection
- **Class imbalance** significantly impacts model performance without resampling
- **ROC curves** provide excellent visualization for model comparison

## Technical Implementation Details

### Data Preprocessing
- **StandardScaler** is applied to normalize features
- **Train-test split** (80/20) with fixed random state for reproducibility
- **Label encoding** converts original classes (1=healthy, 2=cancer) to (0=healthy, 1=cancer)

### Resampling Techniques
- **SMOTE**: Creates synthetic samples using k-nearest neighbors
- **ADASYN**: Adaptively generates synthetic samples based on local density

### Model Configuration
- **SVM**: Linear kernel with probability estimates enabled
- **Random Forest**: 100 estimators with balanced class weights
- **Logistic Regression**: Default configuration with regularization
- **Decision Tree**: No pruning, allowing full tree growth

## Performance Metrics Explained

- **Accuracy**: Overall correctness = (TP + TN) / (TP + TN + FP + FN)
- **Precision**: Positive predictive value = TP / (TP + FP)
- **Recall (Sensitivity)**: True positive rate = TP / (TP + FN)
- **F1-Score**: Harmonic mean of precision and recall = 2 × (Precision × Recall) / (Precision + Recall)
- **AUC-ROC**: Area under ROC curve, measures model's ability to distinguish classes

## Future Improvements

- **Cross-validation** for more robust performance estimates
- **Hyperparameter tuning** using GridSearchCV or RandomizedSearchCV
- **Feature selection** techniques to identify most important biomarkers
- **Ensemble methods** combining multiple models
- **Deep learning** approaches for potentially better performance

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact & Support

**Author:** VISHESHSANGHVI  
**Email:** visheshsanghvi112@gmail.com  
**GitHub:** [@VISHESHSANGHVI](https://github.com/VISHESHSANGHVI)

For questions, issues, or collaboration opportunities, please feel free to reach out!

## Acknowledgments

- **Coimbra Breast Cancer Dataset** - Original dataset providers
- **scikit-learn** - Machine learning library
- **imbalanced-learn** - Resampling techniques library
- **matplotlib** - Visualization library

## Disclaimer

⚠️ **Important:** This project is for educational and research purposes only. The models and results should NOT be used for actual medical diagnosis, treatment decisions, or clinical applications. Always consult qualified healthcare professionals for medical advice.
