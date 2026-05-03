import json
import pandas as pd
import re

def clean_data(path:str) -> pd.DataFrame:
    """
    Clean and preprocess the questions DataFrame.

    Args:
        df: DataFrame containing the raw questions data

    Returns:
        DataFrame containing the cleaned and preprocessed data
    """
    df = pd.read_json(path, lines=True)
    # Remove duplicates
    df.drop_duplicates(subset="question", inplace=True)

    df["experience"] = df["experience"].str.replace("+", "-15")
    df["min_experience"] = df["experience"].str.split("-").str[0].astype(int)
    df["max_experience"] = df["experience"].str.split("-").str[1].astype(int)
    
    # Remove unnecessary columns
    df.drop(columns=["created_at", "experience"], inplace=True)
    
    return df




    


