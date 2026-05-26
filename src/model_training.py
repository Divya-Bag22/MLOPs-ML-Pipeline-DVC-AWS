import os 
import numpy as np 
import pandas as pd
import pickle
import logging
from sklearn.ensemble import RandomForestClassifier
import yaml 

##Ensure the "logs" directory exists
##Logging Module
log_dir = "logs"
os.makedirs(log_dir , exist_ok=True)

##Logging configuration
logger= logging.getLogger('model_training')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join(log_dir, 'model_training.log')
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

def load_data(file_path:str)->pd.DataFrame:
    """
    Load data from a CSV File.
    :param file_path :Path to the CSV file
    :return :Loaded DataFrame
    """

    try:
        df = pd.read_csv(file_path)
        logger.debug('Data Loadedfrom %s with shape %s', file_path, df.shape)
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

def train_model(X_train: np.ndarray, y_train: np.ndarray, params:dict)->RandomForestClassifier:
    """
    Train a RandomForestClassifier model with the given parameters.

    :param X_train :Training Features
    :Param y_train: Training labels
    :param params :Dictionary of G-hyperparameters
    :return: Trained RandomForestClassifier
    """

    try :
        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError("Number of samples in features must match number of samples in labels")

        logger.debug('Initializing RandomForest model with parameters: %s', params)
        clf = RandomForestClassifier(n_estimators= params['n_estimators'], random_state= params['random_state'])

        logger.debug('Model Training started with %d samples', X_train.shape[0])
        clf.fit(X_train, y_train)
        logger.debug('Model training completed')

        return clf
    except ValueError as e:
        logger.error('Value Error during model training: %s', e)
        raise
    except Exception as e:
        logger.error('Error during model Training : %s',e)
        raise


def save_model(model, file_path: str) ->None:
    """
    Save the trained model to a file.

    :param model :Trained model object 
    :param file_path :Path to save the model file 
    """
    try:
        ##Ensure the directory exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'wb') as file:
            pickle.dump(model, file)
            logger.debug('Model saved to %s', file_path)

    except FileNotFoundError as e:
        logger.error('File path not found %s', file_path)
        raise
    except Exception as e:
        logger.error('Error while saving the model: %s', e)
        raise


def main():
    try:
        params = load_params(params_path = 'params.yaml')['model_training']
        
        train_data = load_data('./data/processed/train_processed.csv')
       
        X_train = train_data.iloc[:, :-1].values
        y_train = train_data.iloc[:, -1].values

        clf = train_model(X_train, y_train, params)
        model_save_path = 'models/model.pkl'
        save_model(clf, model_save_path)

    except Exception as e:
        logger.error("Failed to complete the model training process: %s", e)
        print(f"Error: {e}")
        raise

if __name__ == "__main__":
    main()

    