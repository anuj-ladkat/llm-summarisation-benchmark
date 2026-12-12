import warnings
import os
warnings.filterwarnings('ignore', category=ResourceWarning)
warnings.filterwarnings('ignore', message='.*ResourceTracker.*')

# I set this to avoid tokenizer warnings during parallel processing
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

from datasets import load_dataset
import pandas as pd
from typing import List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Load and prepare CNN/DailyMail dataset"""
    
    def __init__(self, subset_size: int = 500):
        self.subset_size = subset_size
        self.data = None
        
    def load_data(self) -> pd.DataFrame:
        logger.info(f"Loading CNN/DailyMail dataset (subset: {self.subset_size})...")
        
        try:
            # Load dataset from HuggingFace
            dataset = load_dataset('cnn_dailymail', '3.0.0', split='test')
            
            # Select subset
            subset = dataset.select(range(min(self.subset_size, len(dataset))))
            
            # Convert to DataFrame
            data = []
            for item in subset:
                data.append({
                    'article': item['article'],
                    'reference_summary': item['highlights']
                })
            
            self.data = pd.DataFrame(data)
            
            # Filter out empty or very short articles
            self.data = self.data[
                (self.data['article'].str.len() > 100) & 
                (self.data['reference_summary'].str.len() > 20)
            ]
            
            logger.info(f"Loaded {len(self.data)} valid articles")
            return self.data
            
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            raise
    
    def get_sample(self, n: int = 20) -> pd.DataFrame:
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        return self.data.sample(n=min(n, len(self.data)), random_state=42)
    
    def save_data(self, filepath: str = 'data/dataset.csv'):
        """Save loaded data to CSV"""
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        self.data.to_csv(filepath, index=False)
        logger.info(f"Data saved to {filepath}")
