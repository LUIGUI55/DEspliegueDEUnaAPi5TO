import os
import joblib
import pandas as pd
from django.conf import settings

class ModelEvaluator:
    """
    Evaluator that handles real ML models and datasets.
    """
    
    MODEL_DIR = os.path.join(settings.BASE_DIR, 'ml_dashboard', 'models')
    
    @staticmethod
    def load_model(model_name):
        """Loads a model from the models directory."""
        # Simple mapping or search strategy
        filename = f"{model_name.lower().replace(' ', '_')}.pkl"
        path = os.path.join(ModelEvaluator.MODEL_DIR, filename)
        
        if os.path.exists(path):
            try:
                return joblib.load(path)
            except Exception as e:
                print(f"Error loading model {path}: {e}")
                return None
        
        # Fallback to check for any .pkl file if specific one not found (for simplicity)
        # Or look for joblib extension
        for ext in ['.pkl', '.joblib']:
             path = os.path.join(ModelEvaluator.MODEL_DIR, f"{model_name.lower().replace(' ', '_')}{ext}")
             if os.path.exists(path):
                 return joblib.load(path)
                 
        return None

    @staticmethod
    def get_metrics(model_name):
        # NOTE: Real metrics require a test dataset that we might not have stored.
        # For now, we will return the mock metrics BUT indicate if a real model exists.
        
        model = ModelEvaluator.load_model(model_name)
        real_model_available = model is not None
        
        # Kept mock logic for 'get_metrics' for visualization
        model_name = model_name.lower().strip()
        data = {
            'model': 'Unknown',
            'accuracy': 0.0, 'f1_score': 0.0, 'precision': 0.0, 'recall': 0.0,
            'confusion_matrix': [[0, 0], [0, 0]],
            'roc_curve': {'fpr': [], 'tpr': []},
            'loss_curve': [],
            'dataframe_preview': [],
            'real_model_loaded': real_model_available
        }
        
        if 'logistic' in model_name:
            data.update({
                'model': 'Logistic Regression',
                'accuracy': 0.986, 
                'f1_score': 0.99, 
                'precision': 0.99,
                'recall': 0.99,
                'confusion_matrix': [[256, 7], [6, 728]],
                'roc_curve': {
                    'fpr': [0.0, 0.01, 0.05, 0.1, 0.5, 1.0], 
                    'tpr': [0.0, 0.95, 0.98, 0.99, 1.0, 1.0]
                },
                'loss_curve': [0.8, 0.4, 0.2, 0.1, 0.05, 0.02, 0.01],
            })
        elif 'linear' in model_name: 
            data.update({
                'model': 'Linear Regression',
                'accuracy': 0.92,
                'f1_score': 0.91,
                'precision': 0.90,
                'recall': 0.93,
                'confusion_matrix': [[240, 23], [15, 719]],
                'roc_curve': {
                    'fpr': [0.0, 0.05, 0.1, 0.2, 0.5, 1.0],
                    'tpr': [0.0, 0.85, 0.90, 0.92, 0.95, 1.0]
                },
                'loss_curve': [0.5, 0.45, 0.4, 0.35, 0.32, 0.31, 0.30]
            })
        elif 'svm' in model_name:
            data.update({
                'model': 'SVM',
                'accuracy': 0.88,
                'f1_score': 0.86,
                'precision': 0.87,
                'recall': 0.85,
                'confusion_matrix': [[420, 30], [25, 370]],
                'roc_curve': {
                    'fpr': [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
                    'tpr': [0.0, 0.85, 0.9, 0.93, 0.96, 0.98, 0.99, 1.0]
                },
                'loss_curve': [1.2, 0.8, 0.6, 0.4, 0.25, 0.20, 0.18, 0.17, 0.16, 0.15]
            })

        # Generate Mock Dataframe Preview (Rows) but leave empty if real upload expected
        # or simplified for now
        rows = []
        samples = [
            {"id": 495, "subject": "Buy cheap watches...", "label": "spam"},
            {"id": 496, "subject": "Meeting minutes attached", "label": "ham"},
            {"id": 497, "subject": "Urgent: Claim your prize", "label": "spam"},
            {"id": 498, "subject": "Project update Q3", "label": "ham"},
            {"id": 499, "subject": "Discount 50% off", "label": "spam"},
        ]
        
        for sample in samples:
            rows.append({
                "id": sample['id'],
                "subject": sample['subject'],
                "label": sample['label'],
                "prediction": sample['label'] 
            })
            
        data['dataframe_preview'] = rows
        return data

    @staticmethod
    def predict_data(model_name, file_obj):
        """
        Loads the model and predicts on the uploaded CSV file.
        Returns a list of records with original data + 'prediction' column.
        """
        model = ModelEvaluator.load_model(model_name)
        
        try:
            df = pd.read_csv(file_obj)
        except Exception as e:
            return {"error": f"Failed to read CSV: {str(e)}"}
            
        if not model:
            # Fallback for demo if no real model is found
            df['prediction'] = 'Mock(NoModel)'
            return df.head(50).to_dict(orient='records')
            
        try:
            # Assumes the model expects the dataframe as is
            # Improve robustness by selecting object columns if direct predict fails
            try:
                preds = model.predict(df)
            except:
                text_cols = df.select_dtypes(include=['object']).columns
                if len(text_cols) > 0:
                     preds = model.predict(df[text_cols[0]])
                else:
                    # Last ditch effort: Try passing as list of strings if 1 col
                    if len(df.columns) == 1:
                        preds = model.predict(df.iloc[:,0].tolist())
                    else:
                        raise Exception("Could not determine input features for model")

            df['prediction'] = preds
            return df.head(50).to_dict(orient='records')
            
        except Exception as e:
            return {"error": f"Prediction failed: {str(e)}"}

    @staticmethod
    def predict_single(model_name, text):
        """
        Predicts on a single text string.
        """
        model = ModelEvaluator.load_model(model_name)
        
        if not model:
            return "Mock(NoModel)"
            
        try:
            # Check if model supports predict on single string or needs list
            return model.predict([text])[0]
        except:
            return "Error"
