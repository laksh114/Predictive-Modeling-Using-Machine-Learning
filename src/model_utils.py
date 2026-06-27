import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Regressors
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

def preprocess_and_split(df, target_col, test_size=0.2, random_state=42):
    """
    Separates target, handles categorical features with one-hot encoding,
    scales numerical features, and splits into train/test sets.
    Returns X_train, X_test, y_train, y_test, and the preprocessing pipeline.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Identify numerical and categorical columns in X
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    
    # Define transformers
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_cols),
            ('cat', cat_transformer, cat_cols)
        ]
    )
    
    # Fit and transform features
    X_processed = preprocessor.fit_transform(X)
    
    # Get feature names after transformation
    feature_names = []
    if num_cols:
        feature_names.extend(num_cols)
    if cat_cols:
        # Get one-hot encoded categories
        onehot_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
        if hasattr(onehot_encoder, 'get_feature_names_out'):
            cat_names = onehot_encoder.get_feature_names_out(cat_cols)
            feature_names.extend(cat_names)
        else:
            feature_names.extend(cat_cols) # fallback
            
    # Convert y to numerical if classification and categorical
    if y.dtype == 'object' or isinstance(y.dtype, pd.CategoricalDtype):
        y_mapping = {val: i for i, val in enumerate(y.unique())}
        y = y.map(y_mapping)
        # Store inverse mapping for predictions
        y_inv_mapping = {i: val for val, i in y_mapping.items()}
    else:
        y_inv_mapping = None
        
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=test_size, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test, preprocessor, feature_names, y_inv_mapping

def get_model(task_type, algorithm_name, hyperparameters):
    """
    Instantiates a model based on task type (classification/regression),
    algorithm name, and passed hyperparameters.
    """
    if task_type == "Classification":
        if algorithm_name == "Logistic Regression":
            C = hyperparameters.get("C", 1.0)
            max_iter = hyperparameters.get("max_iter", 100)
            return LogisticRegression(C=C, max_iter=max_iter, random_state=42)
            
        elif algorithm_name == "Decision Tree":
            max_depth = hyperparameters.get("max_depth", None)
            min_samples_split = hyperparameters.get("min_samples_split", 2)
            return DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, random_state=42)
            
        elif algorithm_name == "Random Forest":
            n_estimators = hyperparameters.get("n_estimators", 100)
            max_depth = hyperparameters.get("max_depth", None)
            min_samples_split = hyperparameters.get("min_samples_split", 2)
            return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=min_samples_split, random_state=42)
            
    elif task_type == "Regression":
        if algorithm_name == "Linear Regression":
            fit_intercept = hyperparameters.get("fit_intercept", True)
            return LinearRegression(fit_intercept=fit_intercept)
            
        elif algorithm_name == "Decision Tree":
            max_depth = hyperparameters.get("max_depth", None)
            min_samples_split = hyperparameters.get("min_samples_split", 2)
            return DecisionTreeRegressor(max_depth=max_depth, min_samples_split=min_samples_split, random_state=42)
            
        elif algorithm_name == "Random Forest":
            n_estimators = hyperparameters.get("n_estimators", 100)
            max_depth = hyperparameters.get("max_depth", None)
            min_samples_split = hyperparameters.get("min_samples_split", 2)
            return RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=min_samples_split, random_state=42)
            
    raise ValueError(f"Unknown model configurations: Task={task_type}, Algo={algorithm_name}")
