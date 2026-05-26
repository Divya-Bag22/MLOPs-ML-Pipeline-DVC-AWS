import os 
import numpy as np 
import pandas as pd
import pickle
import json
from sklearn.metrics import accuracy_score, precision_score,recall_score, f1_score, classification_report, confusion_matrix,roc_auc_score
import logging
from dvclive import Live
import yaml


##Ensure the "logs" directory exists
##Logging Module
log_dir = "logs"
os.makedirs(log_dir , exist_ok=True)

##Logging configuration
logger= logging.getLogger('model_evaluation')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join(log_dir, 'model_evaluation.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_params(params_path: str) -> dict:
    """
    Load configuration parameters from a YAML file.

    :param file_path: Path to the YAML file
    :return: Dictionary containing the parameters
    """
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug(f'Parameters loaded successfully from {params_path}')
        return params
    except FileNotFoundError as e:
        logger.error(f'YAML file not found: {e}')
        raise
    except yaml.YAMLError as e:
        logger.error(f'Error parsing YAML file: {e}')
        raise
    except Exception as e:
        logger.error(f'Unexpected error loading parameters: {e}')
        raise

def load_model(file_path:str):
    """
    Load the trained model from a pickle file.

    :param file_path: Path to the pickle file
    :return: Trained model object
    """
    try:
        with open(file_path, 'rb') as file:
            model = pickle.load(file)
        logger.debug('Model Loaded from %s', file_path)
        return model
    except FileNotFoundError as e:
        logger.error('Model file not found: %s', e)
        raise
    except Exception as e:
        logger.error('Error loading model: %s', e)
        raise

def load_data(file_path:str)->pd.DataFrame:
    """
    Load data from a CSV File.
    :param file_path :Path to the CSV file
    :return :Loaded DataFrame
    """
    try:
        df = pd.read_csv(file_path)
        logger.debug('Data Loaded from %s with shape %s', file_path, df.shape)
        return df
    except pd.errors.ParserError as e:
        logger.error('Failed to Parse the CSV file: %s', e)
        raise
    except FileNotFoundError as e:
        logger.error('File not Found: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error occured while loading data: %s', e)
        raise

def evaluate_model(clf, X_test:np.ndarray, y_true:np.ndarray)->dict:
    """
    Evaluate the model performance using accuracy, precision, recall, and F1-score.

    :param clf: Trained model object
    :param X_test: Test features
    :param y_true: True labels
    :return: Dictionary containing evaluation metrics
    """
    try:

        y_pred= clf.predict(X_test)
        y_pred_proba=clf.predict_proba(X_test)[:,1]
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_pred_proba)
       
        metrics_dict= {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc
        }
        logger.debug('Model evaluated successfully')
        return metrics_dict
    except Exception as e:
        logger.error('Error during evaluating model: %s', e)
        raise

def save_metrics(metrics: dict, file_path: str)->None:
    """
    Save the evaluation metrics to a JSON file.

    :param metrics: Dictionary containing evaluation metrics
    :param file_path: Path to save the metrics
    """
    try:
        ##Ensure the directory exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        ##Save the metrics
        with open(file_path, 'w') as file:
            json.dump(metrics, file , indent = 4)
        logger.debug('Metrics saved to %s', file_path)
    except Exception as e:
        logger.error('Error occured while saving the  metrics: %s', e)
        raise

def main():
    """
    Main function to orchestrate the model evaluation process.
    """
    try:
        params = load_params(params_path= 'params.yaml')
        clf = load_model('./models/model.pkl')
        test_data = load_data('./data/processed/test_processed.csv')

        X_test = test_data.iloc[:, :-1].values
        y_test = test_data.iloc[:, -1].values

        metrics = evaluate_model(clf, X_test, y_test)
        
        ##Experiment tracking using Dvclive
        with Live(save_dvc_exp=True) as live:
            live.log_metric('accuracy', metrics['accuracy'])
            live.log_metric('precision', metrics['precision'])
            live.log_metric('recall', metrics['recall'])
            live.log_metric('f1', metrics['f1'])
            live.log_metric('auc', metrics['auc'])

            live.log_params(params)
            
        save_metrics(metrics, 'reports/metrics.json')
    except Exception as e:
        logger.error('Failed to complete the model evaluation process: %s', e)
        print(f"Error: {e}")

if __name__ == "__main__":
    main()