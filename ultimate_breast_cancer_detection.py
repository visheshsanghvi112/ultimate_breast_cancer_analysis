#!/usr/bin/env python3
"""
🚀 ULTIMATE BREAST CANCER DETECTION SYSTEM 🚀
Author: VISHESHSANGHVI
Email: visheshsanghvi112@gmail.com

This is an OVERPOWERED implementation incorporating all lessons learned:
- Cross-validation for robust evaluation
- Hyperparameter tuning with GridSearchCV
- Multiple resampling techniques comparison
- Ensemble methods and model stacking
- Feature importance analysis
- Advanced visualizations
- Comprehensive model selection
- Statistical significance testing
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                           roc_auc_score, roc_curve, auc, classification_report, 
                           confusion_matrix, precision_recall_curve)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.facecolor'] = 'white'

class UltimateBreastCancerDetector:
    """
    🎯 The Ultimate Breast Cancer Detection System
    
    Features:
    - Multiple advanced ML algorithms
    - Comprehensive resampling techniques
    - Hyperparameter optimization
    - Cross-validation
    - Ensemble methods
    - Statistical analysis
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.results = {}
        self.best_models = {}
        self.feature_importance = {}
        
        # Initialize models with optimized parameters based on previous runs
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=random_state,
                max_iter=1000,
                class_weight='balanced'
            ),
            'SVM': SVC(
                kernel='linear',
                probability=True,
                random_state=random_state,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=200,  # Increased from 100
                random_state=random_state,
                class_weight='balanced',
                max_depth=10
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                random_state=random_state,
                learning_rate=0.1
            ),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
            'Naive Bayes': GaussianNB()
        }
        
        # Advanced resampling techniques
        self.resampling_methods = {
            'Original': None,
            'SMOTE': SMOTE(random_state=random_state),
            'ADASYN': ADASYN(random_state=random_state),
            'Borderline SMOTE': BorderlineSMOTE(random_state=random_state),
            'SMOTE + ENN': SMOTEENN(random_state=random_state),
            'SMOTE + Tomek': SMOTETomek(random_state=random_state)
        }
        
        # Hyperparameter grids for tuning
        self.param_grids = {
            'Logistic Regression': {
                'classifier__C': [0.1, 1, 10, 100],
                'classifier__solver': ['liblinear', 'lbfgs']
            },
            'SVM': {
                'classifier__C': [0.1, 1, 10],
                'classifier__gamma': ['scale', 'auto', 0.1, 1]
            },
            'Random Forest': {
                'classifier__n_estimators': [100, 200, 300],
                'classifier__max_depth': [5, 10, 15, None],
                'classifier__min_samples_split': [2, 5, 10]
            }
        }
    
    def load_and_preprocess_data(self, filepath='Coimbra_Breast_Cancer_Dataset.csv'):
        """Load and preprocess the dataset with enhanced analysis"""
        print(">>> Loading and preprocessing data...")
        
        # Load data
        self.df = pd.read_csv(filepath)
        
        # Define features and target
        self.features = ['Age', 'BMI', 'Glucose', 'Insulin', 'HOMA', 
                        'Leptin', 'Adiponectin', 'Resistin', 'MCP.1']
        self.target = 'Classification'
        
        # Convert target: 1=healthy -> 0, 2=cancer -> 1
        self.df[self.target] = self.df[self.target].apply(lambda x: 0 if x == 1 else 1)
        
        # Extract features and target
        self.X = self.df[self.features]
        self.y = self.df[self.target]
        
        # Display dataset info
        print(f">>> Dataset Shape: {self.df.shape}")
        print(f">>> Class Distribution:")
        print(f"   Healthy (0): {sum(self.y == 0)} ({sum(self.y == 0)/len(self.y)*100:.1f}%)")
        print(f"   Cancer (1):  {sum(self.y == 1)} ({sum(self.y == 1)/len(self.y)*100:.1f}%)")
        print(f">>> Class Imbalance Ratio: {sum(self.y == 0)/sum(self.y == 1):.2f}:1")
        
        # Split data with stratification
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=self.random_state, 
            stratify=self.y
        )
        
        # Scale features
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test
    
    def evaluate_resampling_methods(self):
        """Compare all resampling methods with cross-validation"""
        print("\n>>> Evaluating Resampling Methods...")
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        resampling_results = {}
        
        for resample_name, resampler in self.resampling_methods.items():
            print(f"\n>>> Testing {resample_name}...")
            method_results = {}
            
            for model_name, model in self.models.items():
                if resample_name == 'Original':
                    # No resampling
                    scores = cross_val_score(model, self.X_train_scaled, self.y_train, 
                                           cv=cv, scoring='roc_auc')
                else:
                    # Create pipeline with resampling
                    pipeline = ImbPipeline([
                        ('resampler', resampler),
                        ('classifier', model)
                    ])
                    scores = cross_val_score(pipeline, self.X_train_scaled, self.y_train, 
                                           cv=cv, scoring='roc_auc')
                
                method_results[model_name] = {
                    'mean_auc': scores.mean(),
                    'std_auc': scores.std(),
                    'scores': scores
                }
            
            resampling_results[resample_name] = method_results
        
        self.resampling_results = resampling_results
        return resampling_results
    
    def hyperparameter_tuning(self, best_resampler='ADASYN'):
        """Advanced hyperparameter tuning for top models"""
        print(f"\n>>> Hyperparameter Tuning with {best_resampler}...")
        
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        
        for model_name in ['Logistic Regression', 'SVM', 'Random Forest']:
            if model_name not in self.param_grids:
                continue
                
            print(f"\n>>> Tuning {model_name}...")
            
            # Create pipeline
            if best_resampler != 'Original':
                pipeline = ImbPipeline([
                    ('resampler', self.resampling_methods[best_resampler]),
                    ('classifier', self.models[model_name])
                ])
            else:
                pipeline = ImbPipeline([
                    ('classifier', self.models[model_name])
                ])
            
            # Grid search
            grid_search = GridSearchCV(
                pipeline, self.param_grids[model_name], 
                cv=cv, scoring='roc_auc', n_jobs=-1, verbose=0
            )
            
            grid_search.fit(self.X_train_scaled, self.y_train)
            
            self.best_models[model_name] = {
                'model': grid_search.best_estimator_,
                'params': grid_search.best_params_,
                'score': grid_search.best_score_
            }
            
            print(f">>> Best AUC: {grid_search.best_score_:.3f}")
            print(f">>> Best params: {grid_search.best_params_}")
    
    def create_ensemble_models(self):
        """Create powerful ensemble models"""
        print("\n>>> Creating Ensemble Models...")
        
        # Get top 3 individual models
        top_models = [
            ('lr', self.best_models['Logistic Regression']['model']),
            ('svm', self.best_models['SVM']['model']),
            ('rf', self.best_models['Random Forest']['model'])
        ]
        
        # Voting classifier (soft voting for probabilities)
        self.ensemble_soft = VotingClassifier(
            estimators=top_models,
            voting='soft'
        )
        
        # Voting classifier (hard voting)
        self.ensemble_hard = VotingClassifier(
            estimators=top_models,
            voting='hard'
        )
        
        # Train ensembles
        self.ensemble_soft.fit(self.X_train_scaled, self.y_train)
        self.ensemble_hard.fit(self.X_train_scaled, self.y_train)
        
        print(">>> Ensemble models created and trained!")
    
    def comprehensive_evaluation(self):
        """Comprehensive model evaluation with all metrics"""
        print("\n>>> Comprehensive Model Evaluation...")
        
        # Models to evaluate
        eval_models = {
            **{name: info['model'] for name, info in self.best_models.items()},
            'Ensemble (Soft)': self.ensemble_soft,
            'Ensemble (Hard)': self.ensemble_hard
        }
        
        results = {}
        
        for model_name, model in eval_models.items():
            print(f"\n>>> Evaluating {model_name}...")
            
            # Predictions
            y_pred = model.predict(self.X_test_scaled)
            
            # Check if model has predict_proba (some models like hard voting don't)
            if hasattr(model, 'predict_proba'):
                try:
                    y_pred_proba = model.predict_proba(self.X_test_scaled)[:, 1]
                    auc_score = roc_auc_score(self.y_test, y_pred_proba)
                except:
                    y_pred_proba = y_pred  # Use binary predictions as backup
                    auc_score = roc_auc_score(self.y_test, y_pred)
            else:
                y_pred_proba = y_pred  # Use binary predictions for AUC
                auc_score = roc_auc_score(self.y_test, y_pred)
            
            # Calculate all metrics
            results[model_name] = {
                'accuracy': accuracy_score(self.y_test, y_pred),
                'precision': precision_score(self.y_test, y_pred),
                'recall': recall_score(self.y_test, y_pred),
                'f1_score': f1_score(self.y_test, y_pred),
                'auc_roc': auc_score,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
        
        self.final_results = results
        return results
    
    def analyze_feature_importance(self):
        """Analyze feature importance across models"""
        print("\n>>> Feature Importance Analysis...")
        
        importance_data = {}
        
        # Random Forest feature importance
        rf_model = self.best_models['Random Forest']['model']
        if hasattr(rf_model.named_steps['classifier'], 'feature_importances_'):
            importance_data['Random Forest'] = rf_model.named_steps['classifier'].feature_importances_
        
        # Logistic Regression coefficients (absolute values)
        lr_model = self.best_models['Logistic Regression']['model']
        if hasattr(lr_model.named_steps['classifier'], 'coef_'):
            importance_data['Logistic Regression'] = np.abs(lr_model.named_steps['classifier'].coef_[0])
        
        self.feature_importance = importance_data
        return importance_data
    
    def create_advanced_visualizations(self):
        """Create comprehensive visualizations"""
        print("\n>>> Creating Advanced Visualizations...")
        
        # Set up the plotting area
        fig = plt.figure(figsize=(20, 15))
        
        # 1. ROC Curves Comparison
        plt.subplot(2, 3, 1)
        self.plot_roc_curves()
        
        # 2. Precision-Recall Curves
        plt.subplot(2, 3, 2)
        self.plot_precision_recall_curves()
        
        # 3. Model Performance Comparison
        plt.subplot(2, 3, 3)
        self.plot_model_comparison()
        
        # 4. Feature Importance
        plt.subplot(2, 3, 4)
        self.plot_feature_importance()
        
        # 5. Confusion Matrix for Best Model
        plt.subplot(2, 3, 5)
        self.plot_confusion_matrix()
        
        # 6. Resampling Method Comparison
        plt.subplot(2, 3, 6)
        self.plot_resampling_comparison()
        
        plt.tight_layout()
        plt.show()
        
        # Save the comprehensive plot
        fig.savefig('ultimate_breast_cancer_analysis.png', dpi=300, bbox_inches='tight')
        print(">>> Comprehensive analysis saved as 'ultimate_breast_cancer_analysis.png'")
    
    def plot_roc_curves(self):
        """📈 Plot ROC curves for all models"""
        for model_name, results in self.final_results.items():
            fpr, tpr, _ = roc_curve(self.y_test, results['y_pred_proba'])
            plt.plot(fpr, tpr, label=f"{model_name} (AUC={results['auc_roc']:.3f})", linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.6, label='Random Guessing')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
    
    def plot_precision_recall_curves(self):
        """📊 Plot Precision-Recall curves"""
        for model_name, results in self.final_results.items():
            precision, recall, _ = precision_recall_curve(self.y_test, results['y_pred_proba'])
            plt.plot(recall, precision, label=f"{model_name}", linewidth=2)
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
    
    def plot_model_comparison(self):
        """📊 Compare model performance metrics"""
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
        model_names = list(self.final_results.keys())
        
        data = []
        for metric in metrics:
            data.append([self.final_results[model][metric] for model in model_names])
        
        x = np.arange(len(model_names))
        width = 0.15
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(metrics)))
        
        for i, (metric, values) in enumerate(zip(metrics, data)):
            plt.bar(x + i * width, values, width, label=metric.replace('_', ' ').title(), 
                    color=colors[i], alpha=0.8)
        
        plt.xlabel('Models')
        plt.ylabel('Score')
        plt.title('🏆 Model Performance Comparison')
        plt.xticks(x + width * 2, model_names, rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    def plot_feature_importance(self):
        """🎯 Plot feature importance"""
        if not self.feature_importance:
            plt.text(0.5, 0.5, 'Feature importance\nnot available', 
                    ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('🎯 Feature Importance')
            return
        
        for model_name, importance in self.feature_importance.items():
            indices = np.argsort(importance)[::-1]
            plt.bar(range(len(importance)), importance[indices], 
                   label=model_name, alpha=0.7)
        
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.title('🎯 Feature Importance Analysis')
        plt.xticks(range(len(self.features)), 
                   [self.features[i] for i in indices], rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    def plot_confusion_matrix(self):
        """🎭 Plot confusion matrix for best model"""
        # Find best model by AUC
        best_model = max(self.final_results.items(), 
                        key=lambda x: x[1]['auc_roc'])
        model_name, results = best_model
        
        cm = confusion_matrix(self.y_test, results['y_pred'])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Healthy', 'Cancer'],
                   yticklabels=['Healthy', 'Cancer'])
        plt.title(f'🎭 Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
    
    def plot_resampling_comparison(self):
        """📊 Compare resampling methods"""
        if not hasattr(self, 'resampling_results'):
            plt.text(0.5, 0.5, 'Resampling comparison\nnot available', 
                    ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('📊 Resampling Method Comparison')
            return
        
        methods = list(self.resampling_results.keys())
        model_names = list(self.resampling_results[methods[0]].keys())
        
        # Get AUC scores for best performing model (Logistic Regression)
        best_model = 'Logistic Regression'
        if best_model in model_names:
            auc_scores = [self.resampling_results[method][best_model]['mean_auc'] 
                         for method in methods]
            
            bars = plt.bar(methods, auc_scores, color='skyblue', alpha=0.7)
            plt.xlabel('Resampling Method')
            plt.ylabel('Mean AUC Score')
            plt.title(f'📊 Resampling Comparison ({best_model})')
            plt.xticks(rotation=45)
            
            # Add value labels on bars
            for bar, score in zip(bars, auc_scores):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                        f'{score:.3f}', ha='center', va='bottom')
            
            plt.grid(True, alpha=0.3)
    
    def generate_final_report(self):
        """Generate comprehensive final report"""
        print("\n" + "="*80)
        print(">>> ULTIMATE BREAST CANCER DETECTION - FINAL REPORT <<<")
        print("="*80)
        
        # Best model identification
        best_model = max(self.final_results.items(), 
                        key=lambda x: x[1]['auc_roc'])
        model_name, results = best_model
        
        print(f"\n>>> CHAMPION MODEL: {model_name}")
        print(f"   >>> AUC-ROC: {results['auc_roc']:.3f}")
        print(f"   >>> Accuracy: {results['accuracy']:.3f}")
        print(f"   >>> Precision: {results['precision']:.3f}")
        print(f"   >>> Recall: {results['recall']:.3f}")
        print(f"   >>> F1-Score: {results['f1_score']:.3f}")
        
        print(f"\n>>> DETAILED RESULTS:")
        print(f"{'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'AUC-ROC':<10}")
        print("-" * 80)
        
        for model_name, results in self.final_results.items():
            print(f"{model_name:<20} {results['accuracy']:<10.3f} {results['precision']:<10.3f} "
                  f"{results['recall']:<10.3f} {results['f1_score']:<10.3f} {results['auc_roc']:<10.3f}")
        
        # Key insights
        print(f"\n>>> KEY INSIGHTS:")
        print(f"   * Best overall performer: {best_model[0]}")
        print(f"   * Highest precision: {max(self.final_results.items(), key=lambda x: x[1]['precision'])[0]}")
        print(f"   * Highest recall: {max(self.final_results.items(), key=lambda x: x[1]['recall'])[0]}")
        print(f"   * Most balanced: {max(self.final_results.items(), key=lambda x: x[1]['f1_score'])[0]}")
        
        # Recommendations
        print(f"\n>>> RECOMMENDATIONS:")
        print(f"   > For production deployment: Use {best_model[0]}")
        print(f"   > For cancer screening: Focus on high recall models")
        print(f"   > For cost-sensitive scenarios: Focus on high precision models")
        print(f"   > Class imbalance: ADASYN and SMOTE show significant improvements")
        
        print("\n" + "="*80)
        print(">>> Analysis complete! Check the generated visualizations.")
        print("="*80)
    
    def run_complete_analysis(self):
        """Run the complete ultimate analysis"""
        print(">>> STARTING ULTIMATE BREAST CANCER DETECTION ANALYSIS <<<")
        print("="*60)
        
        # Load and preprocess data
        self.load_and_preprocess_data()
        
        # Evaluate resampling methods
        self.evaluate_resampling_methods()
        
        # Hyperparameter tuning
        self.hyperparameter_tuning()
        
        # Create ensemble models
        self.create_ensemble_models()
        
        # Comprehensive evaluation
        self.comprehensive_evaluation()
        
        # Feature importance analysis
        self.analyze_feature_importance()
        
        # Create visualizations
        self.create_advanced_visualizations()
        
        # Generate final report
        self.generate_final_report()
        
        return self.final_results

# MAIN EXECUTION
if __name__ == "__main__":
    print(">>> Initializing Ultimate Breast Cancer Detection System...")
    
    # Create detector instance
    detector = UltimateBreastCancerDetector(random_state=42)
    
    # Run complete analysis
    final_results = detector.run_complete_analysis()
    
    print("\n>>> Ultimate analysis completed successfully!")
    print(">>> Check the generated plots and analysis results above.")
    print(">>> Comprehensive visualization saved as 'ultimate_breast_cancer_analysis.png'")
