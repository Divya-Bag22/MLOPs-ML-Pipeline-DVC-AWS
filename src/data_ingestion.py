##it will bring the data from define source

import pandas as pd
import os
from sklearn.model_selection import train_test_split
import logging
import yaml


##Ensure the "logs" directory exists
##Logging Module
log_dir = "logs"
os.makedirs(log_dir , exist_ok=True)

##Logging configuration
logger= logging.getLogger('data_ingestion')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join(log_dir, 'data_ingestion.log')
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

def load_data(data_url :str) ->pd.DataFrame:
    """
    Load data from a csv file. """

    try:
        df = pd.read_csv(data_url)
        logger.debug(f"Data loaded successfully from {data_url}")
        return df
    except pd.errors.ParserError as e:
        logger.error(f"Failed to parse the CSV File: {e}")
    except Exception as e:
        logger.error('Unexpected error occurred while loading data: %s', e)
        raise


def preprocess_data(df:pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the data by handling missing values and encoding categorical variables. """

    try:
        df.drop(columns= ['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], inplace=True)
        df.rename(columns = {'v1': 'target', 'v2'  :'text'}, inplace=True)
        logger.debug("Data Preprocessing Completed.")
        return df
    except KeyError as e:
        logger.error(f"Missing Columns in the DataFrame: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in pre-processing: {e}")
        raise

def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, data_path: str) ->None:
    """
    Save the train and test datasets. """
    try:
        raw_data_path = os.path.join(data_path, 'raw')
        os.makedirs(raw_data_path, exist_ok=True)
        train_data.to_csv(os.path.join(raw_data_path, 'train_data.csv'), index=False)
        test_data.to_csv(os.path.join(raw_data_path, 'test_data.csv'), index=False)
        logger.debug('Train and test data saved to %s', raw_data_path)
    except Exception as e:
        logger.error('Unexpected error occured while saving the data: %s' ,e)
        raise


def main():
    try:
        params = load_params(params_path = 'params.yaml')
        ##accessing in dictionary style
        test_size = params['data_ingestion']['test_size']
        data_path = 'https://raw.githubusercontent.com/vikashishere/YT-MLOPS-Complete-ML-Pipeline/refs/heads/main/experiments/spam.csv'
        df = load_data(data_path)
        final_df = preprocess_data(df)
        train_data, test_data = train_test_split(final_df, test_size=test_size, random_state=42)
        save_data(train_data, test_data, data_path= './data')
    except Exception as e:
        logger.error('Failed to Complete the data ingestion process: %s', e)
        print(f"Error: {e}")
    
if __name__ == "__main__": 

    main()


