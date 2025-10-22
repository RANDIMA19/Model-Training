# Model Implementation for Diabetes Prediction
# Following the 5-step process: Data Loading, Model Implementation, Hyperparameter Tuning, Training, and Evaluation

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, learning_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.cluster import DBSCAN
from xgboost import XGBClassifier, plot_importance
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('ggplot')  # Use a built-in style that's always available
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['figure.dpi'] = 100
plt.ion()  # Enable interactive mode

# Visualization functions
def plot_class_distribution(y):
    """Plot the distribution of target classes."""
    plt.figure(figsize=(8, 5))
    sns.countplot(x=y)
    plt.title('Class Distribution')
    plt.xlabel('Diabetes (0: No, 1: Yes)')
    plt.ylabel('Count')
    plt.show()

def plot_feature_distributions(X, y, feature_names, n_cols=3):
    """Plot distributions of features by class."""
    n_features = len(feature_names)
    n_rows = (n_features + n_cols - 1) // n_cols
    
    plt.figure(figsize=(18, 4 * n_rows))
    for i, feature in enumerate(feature_names, 1):
        plt.subplot(n_rows, n_cols, i)
        for label in [0, 1]:
            sns.kdeplot(X[y == label][feature], label=f'Class {label}')
        plt.title(f'Distribution of {feature}')
        plt.legend()
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.1)

def plot_confusion_matrix(y_true, y_pred, title='Confusion Matrix'):
    """Plot a confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'])
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

def plot_roc_curve(y_true, y_pred_prob, title='ROC Curve'):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.show()

def plot_learning_curve(estimator, X, y, title="Learning Curve"):
    """Plot learning curves."""
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=5, n_jobs=-1, 
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='accuracy'
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, 'o-', color='r', label='Training score')
    plt.plot(train_sizes, test_mean, 'o-', color='g', label='Cross-validation score')
    
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='r')
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='g')
    
    plt.xlabel('Training Examples')
    plt.ylabel('Score')
    plt.title(title)
    plt.legend(loc='best')
    plt.grid(True)
    plt.show()

# Step 1: Load and preprocess the dataset
def load_and_preprocess_data():
    print("Step 1: Loading and preprocessing data...")
    # Load the dataset
    df = pd.read_csv('diabetes_binary_5050split_health_indicators_BRFSS2015.csv')
    
    # Basic data info
    print("\nDataset shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())
    
    # Check for missing values
    print("\nMissing values per column:")
    print(df.isnull().sum())
    
    # Plot class distribution
    plot_class_distribution(df['Diabetes_binary'])
    
    # Separate features and target
    X = df.drop('Diabetes_binary', axis=1)
    y = df['Diabetes_binary']
    
    # Plot feature distributions (first 9 features for visualization)
    plot_feature_distributions(X, y, X.columns[:min(9, len(X.columns))])
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardize the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save feature names for later use
    feature_names = X.columns.tolist()
    
    return X_train_scaled, X_test_scaled, X_train, X_test, y_train, y_test, feature_names, scaler

# Step 2 & 3: Model Implementation with Hyperparameter Tuning
def train_decision_tree(X_train, y_train, X_test, y_test, feature_names):
    print("\n" + "="*50)
    print("Training Decision Tree Classifier")
    print("="*50)
    
    # Define hyperparameters
    params = {
        'max_depth': [3, 5, 7, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'criterion': ['gini', 'entropy']
    }
    
    # Initialize and train the model
    dt = DecisionTreeClassifier(random_state=42)
    grid_search = GridSearchCV(dt, params, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)
    
    # Get the best model
    best_dt = grid_search.best_estimator_
    
    # Make predictions
    y_pred = best_dt.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\nBest Parameters:", grid_search.best_params_)
    print("Accuracy:", accuracy)
    # Get predicted probabilities for ROC curve
    y_pred_prob = best_dt.predict_proba(X_test)[:, 1]
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, 'Decision Tree Confusion Matrix')
    
    # Plot ROC curve
    plot_roc_curve(y_test, y_pred_prob, 'Decision Tree ROC Curve')
    
    # Plot feature importance
    plt.figure(figsize=(12, 6))
    importances = best_dt.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Ensure we don't exceed the number of available features
    n_features = min(20, len(importances))
    
    # Get the top n features
    top_indices = indices[:n_features]
    top_importances = importances[top_indices]
    top_feature_names = [feature_names[i] for i in top_indices]
    
    # Create the bar plot
    plt.bar(range(n_features), top_importances)
    plt.xticks(range(n_features), top_feature_names, rotation=90)
    plt.title('Decision Tree - Top {} Feature Importances'.format(n_features))
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.1)
    
    # Plot learning curve
    plot_learning_curve(best_dt, X_train, y_train, 'Decision Tree Learning Curve')
    
    return best_dt, accuracy

def train_xgboost(X_train, y_train, X_test, y_test):
    print("\n" + "="*50)
    print("Training XGBoost Classifier")
    print("="*50)
    
    # Define hyperparameters
    params = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }
    
    # Initialize and train the model
    xgb = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    grid_search = GridSearchCV(xgb, params, cv=3, scoring='accuracy', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)
    
    # Get the best model
    best_xgb = grid_search.best_estimator_
    
    # Make predictions
    y_pred = best_xgb.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\nBest Parameters:", grid_search.best_params_)
    print("Accuracy:", accuracy)
    # Get predicted probabilities for ROC curve
    y_pred_prob = best_xgb.predict_proba(X_test)[:, 1]
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, 'XGBoost Confusion Matrix')
    
    # Plot ROC curve
    plot_roc_curve(y_test, y_pred_prob, 'XGBoost ROC Curve')
    
    # Plot feature importance
    plt.figure(figsize=(12, 6))
    plot_importance(best_xgb, max_num_features=20)
    plt.title('XGBoost - Feature Importances')
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.1)
    
    # Plot learning curve
    plot_learning_curve(best_xgb, X_train, y_train, 'XGBoost Learning Curve')
    
    return best_xgb, accuracy

def apply_dbscan(X_train, X_test, y_train, y_test):
    print("\n" + "="*50)
    print("Applying DBSCAN Clustering")
    print("="*50)
    
    # Find optimal eps using k-distance graph
    def find_optimal_eps(X, k=5):
        neigh = NearestNeighbors(n_neighbors=k)
        nbrs = neigh.fit(X)
        distances, _ = nbrs.kneighbors(X)
        distances = np.sort(distances, axis=0)
        distances = distances[:,1]
        return distances
    
    # Get distances for k=5
    distances = find_optimal_eps(X_train, k=5)
    
    # Find the 'elbow point' in the distances
    # For simplicity, we'll use a fixed eps value that often works well
    eps = 0.5
    min_samples = 10
    
    print(f"Using eps={eps}, min_samples={min_samples}")
    
    # Apply DBSCAN
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    clusters = dbscan.fit_predict(X_train)
    
    # Calculate silhouette score (only if we have more than 1 cluster)
    n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
    if n_clusters > 1:
        silhouette_avg = silhouette_score(X_train, clusters)
        print(f"Number of clusters: {n_clusters}")
        print(f"Silhouette Score: {silhouette_avg:.4f}")
        
        # Visualize clusters using PCA (reduce to 2D for visualization)
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_train)
        
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis', alpha=0.6)
        plt.title(f'DBSCAN Clustering (n_clusters={n_clusters}, eps={eps})')
        plt.xlabel('First Principal Component')
        plt.ylabel('Second Principal Component')
        plt.colorbar(scatter, label='Cluster Label')
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
    else:
        print("DBSCAN did not find any meaningful clusters.")
        return 0.0
    
    # For evaluation, we'll use the cluster assignments as features in a classifier
    from sklearn.ensemble import RandomForestClassifier
    
    # Add cluster assignments as a feature
    X_train_with_clusters = np.column_stack((X_train, clusters))
    
    # Train a classifier on the cluster assignments
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_with_clusters, y_train)
    
    # Predict clusters for test data
    test_distances = NearestNeighbors(n_neighbors=min_samples, algorithm='ball_tree').fit(X_train)
    test_distances, test_indices = test_distances.kneighbors(X_test)
    
    # Assign test points to the most common cluster among their nearest neighbors
    test_clusters = []
    for neighbors in test_indices:
        neighbor_clusters = [clusters[i] for i in neighbors]
        test_cluster = max(set(neighbor_clusters), key=neighbor_clusters.count)
        test_clusters.append(test_cluster)
    
    # Add cluster assignments to test features
    X_test_with_clusters = np.column_stack((X_test, test_clusters))
    
    # Make predictions
    y_pred = clf.predict(X_test_with_clusters)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\nDBSCAN + Random Forest Accuracy:", accuracy)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return accuracy

def main():
    # Step 1: Load and preprocess data
    X_train_scaled, X_test_scaled, X_train, X_test, y_train, y_test, feature_names, _ = load_and_preprocess_data()
    
    # Step 2-4: Train and evaluate models
    # Decision Tree
    dt_model, dt_accuracy = train_decision_tree(X_train, y_train, X_test, y_test, feature_names)
    
    # XGBoost
    xgb_model, xgb_accuracy = train_xgboost(X_train_scaled, y_train, X_test_scaled, y_test)
    
    # DBSCAN (unsupervised, so we'll use a different approach)
    dbscan_accuracy = apply_dbscan(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Step 5: Model Comparison
    print("\n" + "="*50)
    print("Model Comparison")
    print("="*50)
    
    # Create a comparison bar plot
    models = ['Decision Tree', 'XGBoost', 'DBSCAN+RF']
    accuracies = [dt_accuracy, xgb_accuracy, dbscan_accuracy]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, accuracies, color=['skyblue', 'lightgreen', 'salmon'])
    plt.title('Model Comparison - Accuracy')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.0)
    
    # Add the accuracy values on top of the bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(1.0)  # Longer pause for the final visualization
    
    print(f"\nDecision Tree Accuracy: {dt_accuracy:.4f}")
    print(f"XGBoost Accuracy: {xgb_accuracy:.4f}")
    print(f"DBSCAN + Random Forest Accuracy: {dbscan_accuracy:.4f}")
    
    # Create a correlation heatmap of the features
    plt.figure(figsize=(14, 12))
    corr = pd.DataFrame(X_train, columns=feature_names).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap='coolwarm', center=0, 
                square=True, linewidths=.5, cbar_kws={"shrink": .5})
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.1)

if __name__ == "__main__":
    try:
        main()
        # Keep plots open until closed
        plt.show(block=True)
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        # Ensure all figures are closed properly
        plt.close('all')
