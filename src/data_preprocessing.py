import os 
import logging 
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from nltk.stem.porter import PorterStemmer 
from nltk.corpus import stopwords
import string 
import nltk
nltk.download('punkt')
nltk.download('stopwords')

# Initialize Stemmer and stop words once globally for high performance
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

##Ensure the "logs" directory exists
##Logging Module
log_dir = "logs"
os.makedirs(log_dir , exist_ok=True)

##Logging configuration
logger= logging.getLogger('data_preprocessing')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join(log_dir, 'data_preprocessing.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def transform_text(text):
    """
    Transforms the input text by converting it to lowercase , tokenizing , removing stopwords and punctuation , and stemming."""

    ##Converting to lowercase
    text = text.lower()
    ##Tokenizing the text
    text= nltk.word_tokenize(text)
    ##Removing non-alphanumeric tokens
    text= [word for word in text if word.isalnum()]
    ##Removing stopwords and punctuation
    text = [word for word in text if word not in stop_words and word not in string.punctuation]
    ##Stemming
    text = [ps.stem(word) for word in text]
    ##Joining the words back to form a sentence
    text = " ".join(text)
    return text

def preprocess_df(df, text_column='text', target_column= 'target'):
    """ Preprocess the DataFrame by encoding the target column , removing duplicates , and transforming the text column"""

    try:
        logger.debug("Starting the PreProcessing for the DataFrame")
        ##Encode the target column
        encoder= LabelEncoder()
        df[target_column]= encoder.fit_transform(df[target_column])
        logger.debug("Target Column Encoded")

        ##Removing the duplicate rows
        df = df.drop_duplicates(keep='first')
        logger.debug('Duplicates Removed')

        ##Apply text transformation to the specified text column
        df.loc[:, text_column]= df[text_column].apply(transform_text)
        logger.debug('Text column Transformed')
        return df
        
    except KeyError as e:
        logger.error(f"Column not found: {e}")
        raise
    except Exception as e:
        logger.error(f"Error during text normalization {e}")
        raise

def main(text_column = 'text', target_column = 'target'):
    """
    Main function to load raw data, preprocess it , and sace the processed data"""

    try:
        ##fetch the data from data/raw
        train_data = pd.read_csv('data/raw/train_data.csv')
        test_data = pd.read_csv('data/raw/test_data.csv')
        logger.debug('Data loaded successfully')
        
        ##Transform  the data
        train_processed_data = preprocess_df(train_data, text_column, target_column)
        test_processed_data = preprocess_df(test_data, text_column, target_column)

        ##Store tge data inside data/processed
        data_path= os.path.join("./data" , "interim")
        os.makedirs(data_path, exist_ok=True)

        train_processed_data.to_csv(os.path.join(data_path, 'train_processed.csv'), index=False)
        test_processed_data.to_csv(os.path.join(data_path, 'test_processed.csv'), index=False)

        logger.debug("Processed data saved to %s", data_path)
    except FileNotFoundError as e:
        logger.error('File not Found %s' ,e)
    except pd.errors.EmptyDataError as e:
        logger.error("No data %s", e)
    except Exception as e:
        logger.error('Failed to complete the data transformation process: %s', e)
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
