import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Import custom modules
from src.data_loader import load_dataset, get_column_types, handle_missing_values
from src.model_utils import preprocess_and_split, get_model
from src.visualization import (
    plot_correlation_heatmap,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_regression_predictions,
    plot_regression_residuals,
    plot_feature_importances
)

# Import metrics
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score
)

# Set page configuration
st.set_page_config(
    page_title="Predictive Modeling ML Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling for a premium look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1f4068, #162447, #e43f5a);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555555;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1.2rem;
        border-radius: 10px;
        border-left: 5px solid #1f4068;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
        color: #1f4068;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #6c757d;
        text-transform: uppercase;
    }
</style>
""", unsafe_allow_html=True)

# App Title
st.markdown("<div class='main-header'>Predictive Modeling Using Machine Learning</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>An interactive end-to-end Supervised Learning dashboard for model training, evaluation, and predictions. Built for Internship Project Submission.</div>", unsafe_allow_html=True)

# ----------------- SIDEBAR -----------------
st.sidebar.header("📁 1. Dataset & Task")

# Choose Task
task_type = st.sidebar.radio("Select ML Task Type", ["Classification", "Regression"])

# Choose Dataset Source
data_source = st.sidebar.selectbox(
    "Choose Dataset Source",
    ["Default Dataset", "Upload custom CSV"]
)

uploaded_file = None
if data_source == "Upload custom CSV":
    uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])
    
# Load Data
@st.cache_data
def get_data(source, task, file_upload):
    if source == "Default Dataset":
        if task == "Classification":
            path = os.path.join("data", "diabetes.csv")
        else:
            path = os.path.join("data", "housing.csv")
            
        if os.path.exists(path):
            return load_dataset(path)
        else:
            # Fallback if datasets don't exist
            st.error(f"Default dataset not found at {path}. Please upload a custom CSV.")
            return None
    else:
        if file_upload is not None:
            return load_dataset(file_upload)
        return None

df_raw = get_data(data_source, task_type, uploaded_file)

if df_raw is not None:
    # Get columns
    num_cols, cat_cols = get_column_types(df_raw)
    all_cols = df_raw.columns.tolist()
    
    st.sidebar.markdown("---")
    st.sidebar.header("⚙️ 2. Target & Preprocessing")
    
    # Target selection
    default_target = all_cols[-1]
    if task_type == "Classification" and "Outcome" in all_cols:
        default_target = "Outcome"
    elif task_type == "Regression" and "MedianHouseValue" in all_cols:
        default_target = "MedianHouseValue"
        
    target_col = st.sidebar.selectbox(
        "Select Target Variable (Y)",
        all_cols,
        index=all_cols.index(default_target) if default_target in all_cols else len(all_cols)-1
    )
    
    # Imputation strategy
    impute_strategy = st.sidebar.selectbox(
        "Imputation Strategy for Missing Values",
        ["median", "mean", "drop"]
    )
    
    # Train test split size
    test_size_pct = st.sidebar.slider("Test Set Split Size (%)", 10, 50, 20, 5)
    test_size = test_size_pct / 100.0
    
    st.sidebar.markdown("---")
    st.sidebar.header("🤖 3. Model & Hyperparameters")
    
    # Model Selection
    if task_type == "Classification":
        model_options = ["Logistic Regression", "Decision Tree", "Random Forest"]
    else:
        model_options = ["Linear Regression", "Decision Tree", "Random Forest"]
        
    algorithm_name = st.sidebar.selectbox("Choose ML Algorithm", model_options)
    
    # Define hyperparameters based on selection
    hyperparameters = {}
    
    if algorithm_name == "Logistic Regression":
        hyperparameters["C"] = st.sidebar.logspace_slider = st.sidebar.select_slider(
            "Inverse Regularization Strength (C)",
            options=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
            value=1.0
        )
        hyperparameters["max_iter"] = st.sidebar.slider("Max Iterations", 50, 1000, 200, 50)
        
    elif algorithm_name == "Linear Regression":
        hyperparameters["fit_intercept"] = st.sidebar.checkbox("Fit Intercept", value=True)
        
    elif algorithm_name == "Decision Tree":
        depth_option = st.sidebar.selectbox("Max Tree Depth", ["Unlimited", "Custom"])
        if depth_option == "Custom":
            hyperparameters["max_depth"] = st.sidebar.slider("Max Depth", 1, 30, 5)
        else:
            hyperparameters["max_depth"] = None
            
        hyperparameters["min_samples_split"] = st.sidebar.slider("Min Samples Split", 2, 20, 2)
        
    elif algorithm_name == "Random Forest":
        hyperparameters["n_estimators"] = st.sidebar.slider("Number of Trees", 10, 300, 100, 10)
        depth_option = st.sidebar.selectbox("Max Tree Depth", ["Unlimited", "Custom"])
        if depth_option == "Custom":
            hyperparameters["max_depth"] = st.sidebar.slider("Max Depth", 1, 30, 8)
        else:
            hyperparameters["max_depth"] = None
            
        hyperparameters["min_samples_split"] = st.sidebar.slider("Min Samples Split", 2, 20, 2)
        
    # Trigger model training
    train_clicked = st.sidebar.button("🚀 Train Model", use_container_width=True)

# ----------------- TABS SETUP -----------------
tab_overview, tab_eda, tab_training, tab_predict = st.tabs([
    "ℹ️ Project Overview",
    "📊 Exploratory Data Analysis",
    "🎯 Model Training & Evaluation",
    "🔮 Real-Time Predictions"
])

# ----------------- TAB 1: OVERVIEW -----------------
with tab_overview:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### About the Project
        This Predictive Modeling Dashboard demonstrates the implementation of a full machine learning pipeline. 
        It covers data exploration, automated preprocessing (handling missing values, scaling, one-hot encoding), 
        supervised model training, hyperparameter tuning, performance evaluation, and custom inference.
        
        #### Key Learning Objectives Demonstrated:
        * **Supervised Learning**: Implementing Regression (estimating numeric values) and Classification (predicting discrete classes).
        * **Feature Engineering & Preprocessing**: Automating Standard Scaling for numerical features and One-Hot Encoding for categorical features.
        * **Model Evaluation**: Computing and visualizing evaluation metrics like Confusion Matrices, ROC Curves (AUC), Precision-Recall Curves, Residuals, and Feature Importance.
        * **Model Deployment**: Creating an interactive custom prediction tool utilizing the trained pipeline in real-time.
        
        #### How to use this Dashboard:
        1. **Select Task & Dataset**: Choose Classification or Regression task in the sidebar, and choose either the built-in default dataset or upload your own CSV.
        2. **Configure Preprocessing**: Set target column ($Y$), train-test split ratio, and how to handle missing data.
        3. **Tune & Train**: Select your machine learning algorithm, adjust hyperparameters in the sidebar, and click **Train Model**.
        4. **Analyze Performance**: Check the metrics and plots under the **Model Training & Evaluation** tab.
        5. **Make Predictions**: Go to the **Real-Time Predictions** tab to try custom test cases.
        """)
    with col2:
        st.info("""
        **Internship Project Details**
        * **Topic**: Predictive Modeling Using Machine Learning
        * **Project Type**: Supervised Learning Pipeline
        * **Frameworks**: Python, Streamlit, Scikit-learn, Pandas, Matplotlib, Seaborn
        * **Prepared By**: Laksh (Intern)
        """)
        
        # Display summary of loaded dataset
        if df_raw is not None:
            st.success(f"✅ Dataset Loaded successfully!\n\n**Shape**: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")
            st.markdown(f"**Task**: {task_type}")
            st.markdown(f"**Target Column**: `{target_col}`")
        else:
            st.warning("⚠️ Waiting for dataset... Select 'Default Dataset' or upload a CSV in the sidebar.")

# ----------------- TAB 2: EXPLORATORY DATA ANALYSIS (EDA) -----------------
with tab_eda:
    if df_raw is not None:
        st.subheader("Data Preview & Summary Statistics")
        st.dataframe(df_raw.head(10), use_container_width=True)
        
        col_shape1, col_shape2 = st.columns(2)
        with col_shape1:
            st.markdown("**Dataset Information**")
            info_df = pd.DataFrame({
                "Data Type": df_raw.dtypes.astype(str),
                "Missing Values": df_raw.isnull().sum(),
                "Unique Values": df_raw.nunique()
            })
            st.dataframe(info_df, use_container_width=True)
            
        with col_shape2:
            st.markdown("**Summary Statistics**")
            st.dataframe(df_raw.describe().T, use_container_width=True)
            
        st.markdown("---")
        st.subheader("Visual Data Analysis")
        
        # Heatmap of correlation
        clean_df = handle_missing_values(df_raw, strategy=impute_strategy if 'impute_strategy' in locals() else 'median')
        numerical_cols_clean, _ = get_column_types(clean_df)
        
        fig_heat = plot_correlation_heatmap(clean_df, numerical_cols_clean)
        if fig_heat is not None:
            col_h, col_desc = st.columns([3, 2])
            with col_h:
                st.pyplot(fig_heat)
            with col_desc:
                st.markdown("""
                #### Understanding the Heatmap
                The correlation matrix shows the linear relationship between variables:
                * **Values close to +1** indicate a strong positive relationship (as one feature increases, the other increases).
                * **Values close to -1** indicate a strong negative relationship (as one feature increases, the other decreases).
                * **Values close to 0** suggest no linear relationship.
                
                This matrix is helpful for identifying multicollinearity and finding which features correlate most strongly with the target variable.
                """)
        else:
            st.info("Not enough numerical columns to display a correlation heatmap.")
            
        st.markdown("---")
        st.subheader("Feature Distributions")
        selected_dist_col = st.selectbox("Select variable to view distribution", numerical_cols_clean)
        if selected_dist_col:
            fig_dist, ax_dist = plt.subplots(figsize=(8, 4))
            sns.histplot(clean_df[selected_dist_col], kde=True, color='teal', ax=ax_dist)
            ax_dist.set_title(f"Distribution of {selected_dist_col}", fontsize=12, pad=10)
            st.pyplot(fig_dist)
    else:
        st.warning("Please load a dataset to view EDA.")

# ----------------- TAB 3: MODEL TRAINING & EVALUATION -----------------
with tab_training:
    if df_raw is not None:
        # Check if we should initialize or re-train
        # We run the training if train_clicked OR if there is no model in session state yet.
        # But we must ensure it only auto-trains once to prevent slow reloading.
        should_train = train_clicked or ("model_results" not in st.session_state)
        
        if should_train:
            with st.spinner("Processing data, training model, and generating metrics..."):
                try:
                    # Clean missing values first
                    clean_df = handle_missing_values(df_raw, strategy=impute_strategy)
                    
                    # Split and Preprocess
                    X_train, X_test, y_train, y_test, preprocessor, feature_names, y_inv_mapping = preprocess_and_split(
                        clean_df, target_col, test_size=test_size, random_state=42
                    )
                    
                    # Get model
                    model = get_model(task_type, algorithm_name, hyperparameters)
                    
                    # Fit model
                    model.fit(X_train, y_train)
                    
                    # Predict
                    y_pred = model.predict(X_test)
                    
                    # Build feature info dictionary to decouple prediction tab from df_raw changes
                    feature_info = {}
                    X_raw = clean_df.drop(columns=[target_col])
                    for col in X_raw.columns:
                        series = X_raw[col]
                        info = {"dtype_str": str(series.dtype)}
                        if np.issubdtype(series.dtype, np.number):
                            info["is_numeric"] = True
                            info["is_integer"] = np.issubdtype(series.dtype, np.integer)
                            info["min"] = float(series.min())
                            info["max"] = float(series.max())
                            info["mean"] = float(series.mean())
                            info["median"] = float(series.median())
                        else:
                            info["is_numeric"] = False
                            info["unique_values"] = series.unique().tolist()
                        feature_info[col] = info
                    
                    # Store variables in session state
                    st.session_state["model_results"] = {
                        "model": model,
                        "preprocessor": preprocessor,
                        "feature_names": feature_names,
                        "y_inv_mapping": y_inv_mapping,
                        "X_train": X_train,
                        "X_test": X_test,
                        "y_train": y_train,
                        "y_test": y_test,
                        "y_pred": y_pred,
                        "task_type": task_type,
                        "algorithm_name": algorithm_name,
                        "hyperparameters": hyperparameters,
                        "target_col": target_col,
                        "feature_cols": X_raw.columns.tolist(),
                        "feature_info": feature_info
                    }
                    
                    # Add probabilities for classification (if supported)
                    if task_type == "Classification":
                        if hasattr(model, "predict_proba"):
                            st.session_state["model_results"]["y_probs"] = model.predict_proba(X_test)[:, 1]
                        else:
                            st.session_state["model_results"]["y_probs"] = None
                            
                except Exception as e:
                    st.error(f"An error occurred during training: {str(e)}")
                    st.exception(e)
                    
        # Render Results from Session State
        if "model_results" in st.session_state:
            res = st.session_state["model_results"]
            
            # Verify target matches task, in case they toggled sidebar but haven't clicked Train yet
            if res["task_type"] != task_type or res["target_col"] != target_col:
                st.warning("⚠️ Selected parameters in sidebar differ from current trained model. Click 'Train Model' to update.")
                
            st.subheader(f"Results for: {res['algorithm_name']} ({res['task_type']})")
            
            # Metric Columns
            if res["task_type"] == "Classification":
                acc = accuracy_score(res["y_test"], res["y_pred"])
                # Handle binary vs multiclass average
                unique_classes = np.unique(res["y_test"])
                is_binary = len(unique_classes) == 2
                avg_method = 'binary' if is_binary else 'weighted'
                
                prec = precision_score(res["y_test"], res["y_pred"], average=avg_method, zero_division=0)
                rec = recall_score(res["y_test"], res["y_pred"], average=avg_method, zero_division=0)
                f1 = f1_score(res["y_test"], res["y_pred"], average=avg_method, zero_division=0)
                
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                with col_m1:
                    st.markdown(f"<div class='metric-card'><div class='metric-value'>{acc:.4f}</div><div class='metric-label'>Accuracy</div></div>", unsafe_allow_html=True)
                with col_m2:
                    st.markdown(f"<div class='metric-card'><div class='metric-value'>{prec:.4f}</div><div class='metric-label'>Precision ({avg_method})</div></div>", unsafe_allow_html=True)
                with col_m3:
                    st.markdown(f"<div class='metric-card'><div class='metric-value'>{rec:.4f}</div><div class='metric-label'>Recall ({avg_method})</div></div>", unsafe_allow_html=True)
                with col_m4:
                    st.markdown(f"<div class='metric-card'><div class='metric-value'>{f1:.4f}</div><div class='metric-label'>F1-Score ({avg_method})</div></div>", unsafe_allow_html=True)
                    
                st.markdown("---")
                st.subheader("Performance Plots")
                
                col_plot1, col_plot2 = st.columns(2)
                with col_plot1:
                    labels = list(res["y_inv_mapping"].values()) if res["y_inv_mapping"] else None
                    fig_cm = plot_confusion_matrix(res["y_test"], res["y_pred"], labels=labels)
                    st.pyplot(fig_cm)
                    st.markdown("""
                    **Confusion Matrix Interpretation:**
                    * **Diagonal elements** represent correct predictions (True Negatives, True Positives).
                    * **Off-diagonal elements** represent misclassifications (False Negatives, False Positives).
                    """)
                    
                with col_plot2:
                    if is_binary and res["y_probs"] is not None:
                        fig_roc = plot_roc_curve(res["y_test"], res["y_probs"])
                        st.pyplot(fig_roc)
                        st.markdown("""
                        **ROC Curve Interpretation:**
                        * The **Receiver Operating Characteristic (ROC)** curve plots the True Positive Rate against the False Positive Rate at various threshold settings.
                        * **Area Under Curve (AUC)** measures discrimination. AUC of 1.0 represents perfect model; AUC of 0.5 represents a random classifier.
                        """)
                    else:
                        st.info("ROC Curves are generated for binary classification problems with probability predictions.")
                        
            elif res["task_type"] == "Regression":
                mae = mean_absolute_error(res["y_test"], res["y_pred"])
                mse = mean_squared_error(res["y_test"], res["y_pred"])
                rmse = np.sqrt(mse)
                r2 = r2_score(res["y_test"], res["y_pred"])
                
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                with col_m1:
                    st.markdown(f"<div class='metric-card'><div class='metric-value'>{r2:.4f}</div><div class='metric-label'>R-Squared (R²)</div></div>", unsafe_allow_html=True)
                with col_m2:
                    st.markdown(f"<div class='metric-card'><div class='metric-value'>{mae:.4f}</div><div class='metric-label'>Mean Absolute Error</div></div>", unsafe_allow_html=True)
                with col_m3:
                    st.markdown(f"<div class='metric-card'><div class='metric-value'>{rmse:.4f}</div><div class='metric-label'>Root Mean Squared Error</div></div>", unsafe_allow_html=True)
                with col_m4:
                    st.markdown(f"<div class='metric-card'><div class='metric-value'>{mse:.4f}</div><div class='metric-label'>Mean Squared Error</div></div>", unsafe_allow_html=True)
                    
                st.markdown("---")
                st.subheader("Performance Plots")
                
                col_plot1, col_plot2 = st.columns(2)
                with col_plot1:
                    fig_pred = plot_regression_predictions(res["y_test"], res["y_pred"])
                    st.pyplot(fig_pred)
                    st.markdown("""
                    **Predicted vs. Actual Plot:**
                    * Compares predicted values directly against ground-truth actual values.
                    * The **red dashed line** is the line of perfect agreement. Points closer to this line indicate better predictions.
                    """)
                with col_plot2:
                    fig_res = plot_regression_residuals(res["y_test"], res["y_pred"])
                    st.pyplot(fig_res)
                    st.markdown("""
                    **Residual Plot:**
                    * Plots residuals (Actual - Predicted) against predicted values.
                    * An ideal residual plot shows data points **randomly distributed around the zero line**, suggesting constant variance (homoscedasticity) and no underlying non-linear patterns.
                    """)
                    
            # Feature Importance
            st.markdown("---")
            st.subheader("Feature Analysis")
            model_obj = res["model"]
            
            # Extract feature importance/weights
            importances = None
            title = "Feature Analysis"
            
            if hasattr(model_obj, "feature_importances_"):
                importances = model_obj.feature_importances_
                title = "Feature Importance (Tree Gini/Variance reduction)"
            elif hasattr(model_obj, "coef_"):
                # Logistic / Linear Regression
                coef = model_obj.coef_
                # If multi-class coefficient, take absolute average
                if len(coef.shape) > 1:
                    importances = np.mean(np.abs(coef), axis=0)
                    title = "Average Mean Absolute Coefficients"
                else:
                    importances = coef
                    title = "Model Coefficients"
                    
            if importances is not None:
                col_fi, col_fi_desc = st.columns([3, 2])
                with col_fi:
                    fig_fi = plot_feature_importances(res["feature_names"], importances, title=title)
                    st.pyplot(fig_fi)
                with col_fi_desc:
                    st.markdown("""
                    #### Feature Importance Analysis
                    This chart shows which features had the highest influence on model decisions:
                    * **Tree Models (Decision Tree, Random Forest)**: Importance shows how much a feature's split node decreases impurity. All importances are positive and sum to 1.
                    * **Linear Models (Linear/Logistic Regression)**: Shows model coefficients. Larger absolute values have stronger effects. Positive values increase the predicted output/log-odds; negative values decrease it.
                    """)
            else:
                st.info("Feature importances/coefficients are not directly accessible for this model structure.")
                
    else:
        st.warning("Please load a dataset to train models.")

# ----------------- TAB 4: REAL-TIME PREDICTIONS -----------------
with tab_predict:
    if "model_results" in st.session_state:
        res = st.session_state["model_results"]
        
        st.subheader("Input custom values to get an instant prediction")
        
        # Load the feature columns (excluding the target column)
        feature_cols = res["feature_cols"]
        
        # Get raw types to build user interface inputs
        # We inspect df_raw to construct matching input widgets.
        inputs = {}
        
        # Create columns to organize form widgets
        cols = st.columns(3)
        
        for idx, col_name in enumerate(feature_cols):
            col_widget = cols[idx % 3]
            
            with col_widget:
                if "feature_info" in res and col_name in res["feature_info"]:
                    # Robust path: use stored metadata from model training
                    info = res["feature_info"][col_name]
                    if info["is_numeric"]:
                        if not info["is_integer"]:
                            min_val = info["min"]
                            max_val = info["max"]
                            mean_val = info["mean"]
                            inputs[col_name] = st.number_input(
                                f"{col_name}",
                                min_value=min_val - (max_val - min_val)*0.1,
                                max_value=max_val + (max_val - min_val)*0.1,
                                value=mean_val,
                                format="%.4f"
                            )
                        else:
                            min_val = int(info["min"])
                            max_val = int(info["max"])
                            mean_val = int(info["median"])
                            inputs[col_name] = st.number_input(
                                f"{col_name} (Integer)",
                                min_value=min_val - int((max_val-min_val)*0.1 + 1),
                                max_value=max_val + int((max_val-min_val)*0.1 + 1),
                                value=mean_val,
                                step=1
                            )
                    else:
                        unique_vals = info["unique_values"]
                        inputs[col_name] = st.selectbox(
                            f"{col_name}",
                            unique_vals,
                            index=0
                        )
                else:
                    # Fallback to df_raw if feature_info is not in session state yet (e.g. legacy run)
                    if col_name in df_raw.columns:
                        raw_series = df_raw[col_name]
                        if raw_series.dtype in [np.float64, np.float32]:
                            min_val = float(raw_series.min())
                            max_val = float(raw_series.max())
                            mean_val = float(raw_series.mean())
                            inputs[col_name] = st.number_input(
                                f"{col_name}",
                                min_value=min_val - (max_val - min_val)*0.1,
                                max_value=max_val + (max_val - min_val)*0.1,
                                value=mean_val,
                                format="%.4f"
                            )
                        elif raw_series.dtype in [np.int64, np.int32]:
                            min_val = int(raw_series.min())
                            max_val = int(raw_series.max())
                            mean_val = int(raw_series.median())
                            inputs[col_name] = st.number_input(
                                f"{col_name} (Integer)",
                                min_value=min_val - int((max_val-min_val)*0.1 + 1),
                                max_value=max_val + int((max_val-min_val)*0.1 + 1),
                                value=mean_val,
                                step=1
                            )
                        else:
                            unique_vals = raw_series.unique().tolist()
                            inputs[col_name] = st.selectbox(
                                f"{col_name}",
                                unique_vals,
                                index=0
                            )
                    else:
                        inputs[col_name] = st.number_input(f"{col_name}", value=0.0)
                    
        st.markdown("---")
        
        # Run prediction
        if st.button("🔮 Calculate Prediction", use_container_width=True):
            # Create a dataframe for single observation
            input_df = pd.DataFrame([inputs])
            
            try:
                # Preprocess input using fitted preprocessor
                input_processed = res["preprocessor"].transform(input_df)
                
                # Make prediction
                pred = res["model"].predict(input_processed)[0]
                
                # Format prediction outputs
                st.subheader("Result Summary")
                
                pred_col1, pred_col2 = st.columns(2)
                
                with pred_col1:
                    if res["task_type"] == "Classification":
                        # Decode class if inverted mapping exists
                        if res["y_inv_mapping"] is not None and pred in res["y_inv_mapping"]:
                            final_pred_val = res["y_inv_mapping"][pred]
                        else:
                            final_pred_val = pred
                            
                        st.markdown(f"**Predicted Class Label:**")
                        st.markdown(f"<div style='font-size: 2.2rem; font-weight: bold; color: #e43f5a;'>{final_pred_val}</div>", unsafe_allow_html=True)
                        
                        # Probabilities
                        if hasattr(res["model"], "predict_proba"):
                            probs = res["model"].predict_proba(input_processed)[0]
                            st.write("")
                            st.markdown("**Confidence Probabilities:**")
                            class_labels = list(res["y_inv_mapping"].values()) if res["y_inv_mapping"] else np.unique(res["y_train"])
                            for label_i, prob_i in zip(class_labels, probs):
                                st.write(f"- Class `{label_i}`: **{prob_i*100:.2f}%**")
                                st.progress(float(prob_i))
                                
                    elif res["task_type"] == "Regression":
                        st.markdown(f"**Predicted Target Value (`{res['target_col']}`):**")
                        st.markdown(f"<div style='font-size: 2.2rem; font-weight: bold; color: #e43f5a;'>{pred:.4f}</div>", unsafe_allow_html=True)
                        
                with pred_col2:
                    st.info("""
                    **Inference Mechanism:**
                    1. Feeds raw values entered above into the preprocessor pipeline.
                    2. Categorical features are automatically one-hot encoded.
                    3. Numerical features are normalized via fitted standard scaling.
                    4. Preprocessed arrays are evaluated by the trained model.
                    """)
                    
            except Exception as e:
                st.error(f"Prediction failed: {str(e)}")
                st.exception(e)
    else:
        st.warning("Please train a model under the 'Model Training & Evaluation' tab to enable the predictions tool.")
