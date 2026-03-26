# Parkinson’s Disease Severity Prediction from Voice Telemonitoring Using Deep Neural Networks

This project implements and compares two dense deep neural network models to predict **Parkinson’s disease severity** from **voice telemonitoring biomarkers**.

The study uses the **Parkinson’s Telemonitoring dataset**, which contains biomedical voice measurements collected from patients with Parkinson’s disease over time. The target variable is a binary severity label derived from the **total_UPDRS** score.

## Project overview

The goal of this project is to evaluate whether voice-based biomedical features can be used to classify patients into:

- **0 = non-severe**
- **1 = severe**

Severity was defined from the `total_UPDRS` variable:

- `severity = 1` if `total_UPDRS > 25`
- `severity = 0` if `total_UPDRS <= 25`

Two feedforward neural network architectures were trained and compared using classification metrics such as accuracy, recall, specificity, Cohen’s kappa, ROC curve, and AUC.

## Dataset

The dataset used in this project is:

- **Parkinson’s Telemonitoring dataset**
- **5,875 observations**
- **42 patients**
- Repeated measurements taken at different time points
- **16 voice biomarkers** used as input features

### Variables used

The model uses the following 16 voice-related features:

- `Jitter(%)`
- `Jitter(Abs)`
- `Jitter:RAP`
- `Jitter:PPQ5`
- `Jitter:DDP`
- `Shimmer`
- `Shimmer(dB)`
- `Shimmer:APQ3`
- `Shimmer:APQ5`
- `Shimmer:APQ11`
- `Shimmer:DDA`
- `NHR`
- `HNR`
- `RPDE`
- `DFA`
- `PPE`

The variable `total_UPDRS` was used only to generate the binary target variable `severity`.

## Workflow

The project followed these main steps:

1. **Data loading and inspection**
2. **Exploratory data analysis**
3. **Feature selection**
4. **Feature normalization** using `MinMaxScaler`
5. **Creation of binary target variable (`severity`)**
6. **Train-test split** with stratification
7. **Model design and training**
8. **Performance evaluation**
9. **Comparison of both neural network architectures**

## Data preprocessing

The 16 input variables were normalized to the range **[0, 1]** using `MinMaxScaler` from scikit-learn.

The target variable showed class imbalance:

- **Class 1 (severe): 62.8%**
- **Class 0 (non-severe): 37.2%**

## Models

Two dense neural network architectures were implemented using TensorFlow / Keras.

### Model 1
- Input layer: 16 features
- Hidden layer 1: 10 neurons, ReLU
- Hidden layer 2: 10 neurons, ReLU
- Output layer: 1 neuron, sigmoid

**Total trainable parameters:** 291

### Model 2
- Input layer: 16 features
- Hidden layer 1: 10 neurons, ReLU
- Hidden layer 2: 20 neurons, ReLU
- Hidden layer 3: 10 neurons, ReLU
- Output layer: 1 neuron, sigmoid

**Total trainable parameters:** 611

## Training settings

Both models were compiled with:

- **Optimizer:** Adam
- **Loss:** Binary Crossentropy
- **Metric:** Accuracy

Training configuration:

- **Epochs:** 20
- **Batch size:** 32
- **Validation split:** 20%

## Results

### Model 1
- **Test Accuracy:** 0.6993
- **Test Loss:** 0.5880
- **Sensitivity (Recall for class 1):** 0.8718
- **Specificity:** 0.4086
- **Cohen’s Kappa:** 0.3036
- **AUC:** 0.7013

### Model 2
- **Test Accuracy:** 0.7091
- **Test Loss:** 0.5660
- **Sensitivity (Recall for class 1):** 0.8858
- **Specificity:** 0.4114
- **Cohen’s Kappa:** 0.3232
- **AUC:** 0.7285

## Interpretation of results

Model 2 achieved slightly better overall performance than Model 1 across most evaluation metrics, including:

- higher accuracy
- lower loss
- higher sensitivity
- higher Cohen’s kappa
- higher AUC

However, both models showed a clear imbalance in predictive performance:

- good detection of **severe cases**
- poor detection of **non-severe cases**

This is reflected in the **low specificity (~0.41)**, meaning the models struggled to correctly identify patients in the non-severe class.

## Key findings

- Class imbalance limited the model’s ability to detect the negative class.
- Accuracy alone was not sufficient to evaluate the models properly.
- AUC and Cohen’s kappa provided a more informative assessment of model quality.

## Limitations

This project has several important limitations:

### 1. Class imbalance
The dataset contains more severe than non-severe cases, which biases training toward the positive class.

### 2. Repeated measurements per patient
The dataset includes multiple observations from the same 42 patients over time.

## Tech stack

- **Python**
- **NumPy**
- **Pandas**
- **TensorFlow / Keras**
- **scikit-learn**
- **Matplotlib**
