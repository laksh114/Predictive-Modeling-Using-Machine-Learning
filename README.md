# Predictive Modeling Using Machine Learning

An interactive, professional-grade Machine Learning pipeline and dashboard. This application is designed to demonstrate supervised machine learning steps—including Data Loading, Exploratory Data Analysis (EDA), missing value imputation, scaling, training, evaluation (using Confusion Matrices, ROC Curves, Residual plots), and real-time custom predictions.

Developed as a **Machine Learning Internship Project**.

---

## 🚀 Key Features

- **Multi-task Machine Learning**: Support for both **Classification** (predicting labels) and **Regression** (predicting numerical values).
- **Interactive EDA**: Detailed dataset overview, summary statistics, correlation heatmaps, and distribution plots.
- **Robust Preprocessing Pipeline**: Automatic handling of missing values, Standard Scaling for numerical data, and One-Hot Encoding for categorical features.
- **Model Selection & Hyperparameter Tuning**:
  - **Classification**: Logistic Regression, Decision Tree Classifier, and Random Forest Classifier.
  - **Regression**: Linear Regression, Decision Tree Regressor, and Random Forest Regressor.
  - Direct hyperparameter controls via sidebar widgets.
- **Advanced Performance Analytics**:
  - **Classification metrics**: Confusion Matrix, Receiver Operating Characteristic (ROC) curve, Precision-Recall Curve, Accuracy, Precision, Recall, and F1-Score.
  - **Regression metrics**: Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), Mean Squared Error (MSE), R-squared ($R^2$), Actual vs. Predicted plots, and Residual Analysis.
- **Feature Analysis**: Real-time Gini Feature Importance (trees) or Coefficient Analysis (linear models).
- **Interactive Inference (Predictions)**: Input custom value parameters to get real-time model predictions.

---

## 🛠️ Installation & Setup

Follow these steps to run the application on your local machine:

### 1. Prerequisites
Make sure you have **Python 3.8+** installed on your system. You can check your version by running:
```bash
python --version
```

### 2. Create a Virtual Environment (Recommended)
Create an isolated Python virtual environment inside the project directory:
```bash
python -m venv .venv
```

Activate the virtual environment:
- **Windows Command Prompt**:
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **Windows PowerShell**:
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  ```

### 3. Install Dependencies
Install all required libraries specified in the `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 4. Run the Web App
Start the Streamlit application:
```bash
streamlit run app.py
```
The application will open automatically in your default web browser (usually at `http://localhost:8501`).

---

## 📂 Project Structure

```text
├── .gitignore               # Configured git exclusions
├── requirements.txt         # Project package dependencies
├── app.py                   # Streamlit Frontend UI
├── README.md                # Documentation guide
├── data/
│   ├── diabetes.csv         # Built-in classification dataset
│   └── housing.csv          # Built-in regression dataset
└── src/
    ├── __init__.py          # Source directory package declaration
    ├── data_loader.py       # Data parsing, column mapping & cleaning
    ├── model_utils.py       # Preprocessing pipelines, scaling, training
    └── visualization.py     # Evaluation & correlation charts
```

---

## 📦 Setting Up Git & Submitting to GitHub

To submit this project for your internship, you will need a GitHub repository link. Here is how to upload this project to GitHub.

### Step 1: Install Git (If not installed)
If Git is not installed on your computer, open a terminal (PowerShell or Command Prompt) and run:
```powershell
winget install --id Git.Git -e
```
*Note: Restart your terminal after installation so the `git` command is recognized.*

### Step 2: Initialize Git & Commit Code
In your project directory, run the following commands:
```bash
# Initialize a local repository
git init

# Set default branch name to main
git branch -M main

# Add all project files (will ignore venv due to .gitignore)
git add .

# Make the initial commit
git commit -m "feat: initial commit - Predictive Modeling ML Project"
```

### Step 3: Create a GitHub Repository
1. Log in to [GitHub](https://github.com).
2. Click the **"+"** sign in the top-right corner and select **"New repository"**.
3. Name your repository (e.g., `predictive-modeling-ml-project`).
4. Keep the repository **Public** (so your reviewers can view it).
5. **Do NOT** check any checkboxes (like "Add a README", "Add .gitignore", or "Choose a license") as we already have these files.
6. Click **Create repository**.

### Step 4: Link Local Project to GitHub and Push
Copy the commands shown on your GitHub page under *"…or push an existing repository from the command line"*. They will look like this:
```bash
# Link the local repository to your remote GitHub repository
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git

# Push the code to GitHub
git push -u origin main
```
*Replace `YOUR_USERNAME` and `YOUR_REPOSITORY_NAME` with your actual details.*

Once pushed, refresh the GitHub page, and your project files will be visible! Copy the browser link (e.g., `https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME`) to submit your internship project.
