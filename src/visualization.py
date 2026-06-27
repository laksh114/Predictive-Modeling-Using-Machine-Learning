import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve

# Set style for high-quality graphs
sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'sans-serif'

def plot_correlation_heatmap(df, numerical_cols):
    """
    Plots a correlation heatmap for numerical columns.
    """
    if len(numerical_cols) < 2:
        return None
        
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = df[numerical_cols].corr()
    
    # Generate mask for upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    # Draw heatmap
    sns.heatmap(
        corr, 
        mask=mask, 
        cmap="coolwarm", 
        vmax=1.0, 
        vmin=-1.0, 
        center=0,
        square=True, 
        linewidths=.5, 
        cbar_kws={"shrink": .8},
        annot=True,
        fmt=".2f",
        ax=ax
    )
    ax.set_title("Correlation Heatmap (Numerical Features)", fontsize=12, pad=15)
    plt.tight_layout()
    return fig

def plot_confusion_matrix(y_true, y_pred, labels=None):
    """
    Plots a confusion matrix heatmap.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues", 
        cbar=False,
        xticklabels=labels if labels else np.unique(y_true),
        yticklabels=labels if labels else np.unique(y_true),
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"}
    )
    
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=10)
    ax.set_ylabel("True Label", fontsize=11, labelpad=10)
    ax.set_title("Confusion Matrix", fontsize=13, pad=15, weight="bold")
    plt.tight_layout()
    return fig

def plot_roc_curve(y_true, y_probs, labels=None):
    """
    Plots the Receiver Operating Characteristic (ROC) curve.
    Works for binary classification. If multi-class, we plot binary approximations.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    
    # Binary Classification ROC
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    ax.plot(fpr, tpr, color='darkorange', lw=2.5, label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('False Positive Rate', fontsize=11, labelpad=10)
    ax.set_ylabel('True Positive Rate', fontsize=11, labelpad=10)
    ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=13, pad=15, weight="bold")
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    return fig

def plot_precision_recall_curve(y_true, y_probs):
    """
    Plots the Precision-Recall curve.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    pr_auc = auc(recall, precision)
    
    ax.plot(recall, precision, color='purple', lw=2.5, label=f'PR curve (AUC = {pr_auc:.3f})')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('Recall', fontsize=11, labelpad=10)
    ax.set_ylabel('Precision', fontsize=11, labelpad=10)
    ax.set_title('Precision-Recall Curve', fontsize=13, pad=15, weight="bold")
    ax.legend(loc="lower left", fontsize=10)
    plt.tight_layout()
    return fig

def plot_regression_predictions(y_true, y_pred):
    """
    Plots Predicted vs. Actual values for a regression task.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    
    # Scatter plot
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.6, color='teal', edgecolor='w', s=50, ax=ax)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    ax.set_xlabel("Actual Values", fontsize=11, labelpad=10)
    ax.set_ylabel("Predicted Values", fontsize=11, labelpad=10)
    ax.set_title("Actual vs. Predicted", fontsize=13, pad=15, weight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    return fig

def plot_regression_residuals(y_true, y_pred):
    """
    Plots residuals (errors) vs predicted values.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    residuals = y_true - y_pred
    
    sns.scatterplot(x=y_pred, y=residuals, alpha=0.6, color='crimson', edgecolor='w', s=50, ax=ax)
    ax.axhline(y=0, color='black', linestyle='--', lw=2)
    
    ax.set_xlabel("Predicted Values", fontsize=11, labelpad=10)
    ax.set_ylabel("Residuals (Actual - Predicted)", fontsize=11, labelpad=10)
    ax.set_title("Residual Plot", fontsize=13, pad=15, weight="bold")
    plt.tight_layout()
    return fig

def plot_feature_importances(feature_names, importances, title="Feature Importance"):
    """
    Plots a horizontal bar chart of feature importances or coefficients.
    """
    # Keep top 15 features if there are too many
    indices = np.argsort(np.abs(importances))
    if len(indices) > 15:
        indices = indices[-15:]
        
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = [importances[i] for i in indices]
    
    fig, ax = plt.subplots(figsize=(8, min(6, len(indices) * 0.4 + 1.5)))
    
    # Colors: positive coefficients in blue, negative in red, random forest in single color
    if np.any(np.array(sorted_importances) < 0):
        colors = ['crimson' if x < 0 else 'teal' for x in sorted_importances]
    else:
        colors = 'teal'
        
    bars = ax.barh(sorted_features, sorted_importances, color=colors, edgecolor='none', height=0.6)
    
    # Add values on top of bars
    for bar in bars:
        width = bar.get_width()
        label_x = width + (0.01 * max(np.abs(sorted_importances))) if width >= 0 else width - (0.05 * max(np.abs(sorted_importances)))
        ax.text(label_x, bar.get_y() + bar.get_height()/2, f'{width:.3f}', 
                va='center', ha='left' if width >= 0 else 'right', fontsize=9, weight='bold')
                
    ax.set_title(title, fontsize=12, pad=15, weight="bold")
    ax.set_xlabel("Importance / Coefficient Weight", fontsize=10, labelpad=8)
    plt.tight_layout()
    return fig
