"""
LLM-based abstractive summarization module with multi-model support
"""
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import logging
from typing import List, Dict
from preprocess import TextPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMSummarizer:
    
    def __init__(
        self, 
        model_name: str = "google/pegasus-cnn_dailymail",
        max_length: int = 64,
        min_length: int = 30,
        num_beams: int = 4,
        length_penalty: float = 2.0,
        max_input_length: int = 1024
    ):

        self.model_name = model_name
        self.max_length = max_length
        self.min_length = min_length
        self.num_beams = num_beams
        self.length_penalty = length_penalty
        self.max_input_length = max_input_length
        self.preprocessor = TextPreprocessor()
        self.device = 0 if torch.cuda.is_available() else -1
        
        logger.info("="*80)
        logger.info(f"Loading LLM model: {model_name}")
        logger.info(f"Device: {'GPU (CUDA)' if self.device == 0 else 'CPU'}")
        logger.info(f"Max length: {max_length} tokens")
        logger.info(f"Min length: {min_length} tokens")
        logger.info("="*80)
        
        try:
            # I load the tokenizer first because I need it for preprocessing
            logger.info("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # I load the model after tokenizer to keep initialization logical
            logger.info("Loading model...")
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            
            # I move the model to GPU if available for much faster inference
            if self.device == 0:
                self.model = self.model.cuda()
                logger.info("Model moved to GPU")
            
            logger.info(f"✓ Model {model_name} loaded successfully!")
            logger.info("="*80)
        except Exception as e:
            logger.error(f"✗ Error loading model {model_name}: {e}")
            raise
    
    def summarize(self, article: str) -> str:
 
        try:
            # Handle edge cases
            if not article or len(article.strip()) < 50:
                logger.warning("Article too short for summarization")
                return article.strip()
            
            # Clean text for LLM (minimal preprocessing)
            cleaned_article = self.preprocessor.clean_for_llm(article)
            
            # Tokenize with proper truncation (NO manual word-based truncation)
            inputs = self.tokenizer(
                cleaned_article,
                max_length=self.max_input_length,
                truncation=True,
                return_tensors="pt"
            )
            
            # Move to device
            if self.device == 0:
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            # Generate summary
            summary_ids = self.model.generate(
                inputs["input_ids"],
                max_length=self.max_length,
                min_length=self.min_length,
                num_beams=self.num_beams,
                length_penalty=self.length_penalty,
                early_stopping=True
            )
            
            # Decode summary
            summary_text = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            
            # Ensure summary is not identical to input
            if summary_text.strip() == cleaned_article.strip():
                logger.warning("Summary identical to input")
                sentences = self.preprocessor.segment_sentences(article)
                return ' '.join(sentences[:3]) if sentences else article[:200]
            
            return summary_text
            
        except Exception as e:
            logger.error(f"Error in LLM summarization: {e}")
            # I fall back to simple extractive approach if LLM fails
            # This ensures the pipeline doesn't crash completely
            sentences = self.preprocessor.segment_sentences(article)
            return ' '.join(sentences[:3]) if sentences else article[:200]
    
    def summarize_batch(self, articles: List[str]) -> List[str]:

        summaries = []
        total = len(articles)
        
        logger.info(f"Processing {total} articles with {self.model_name}...")
        logger.info("="*80)
        
        for idx, article in enumerate(articles, 1):
            if idx % 10 == 0 or idx == 1:
                logger.info(f"Progress: {idx}/{total} articles ({idx/total*100:.1f}%)")
            
            try:
                summary = self.summarize(article)
                summaries.append(summary)
                    
            except Exception as e:
                logger.error(f"✗ Error processing article {idx}: {e}")
                # Fallback to extractive approach
                try:
                    sentences = self.preprocessor.segment_sentences(article)
                    fallback_summary = ' '.join(sentences[:3]) if sentences else article[:200]
                    summaries.append(fallback_summary)
                    logger.warning(f"Used fallback summary for article {idx}")
                except:
                    summaries.append(article[:200])
                    logger.warning(f"Used truncated text for article {idx}")
        
        logger.info("="*80)
        logger.info(f"✓ Completed processing all {total} articles with {self.model_name}")
        logger.info("="*80)
        return summaries


class MultiModelSummarizer:
    """Manage multiple LLM models for summarization"""
    
    def __init__(self, model_configs: List[Dict]):

        self.summarizers = {}
        
        logger.info("="*80)
        logger.info("INITIALIZING MULTI-MODEL SUMMARIZER")
        logger.info("="*80)
        
        for config in model_configs:
            model_name = config['name']
            logger.info(f"\nLoading model: {model_name}")
            
            try:
                summarizer = LLMSummarizer(
                    model_name=model_name,
                    max_length=config.get('max_length', 64),
                    min_length=config.get('min_length', 30),
                    num_beams=config.get('num_beams', 4),
                    length_penalty=config.get('length_penalty', 2.0),
                    max_input_length=config.get('max_input_length', 1024)
                )
                
                # Store with short name
                short_name = model_name.split('/')[-1]
                self.summarizers[short_name] = summarizer
                logger.info(f"✓ Model '{short_name}' ready")
                
            except Exception as e:
                logger.error(f"✗ Failed to load {model_name}: {e}")
                logger.warning(f"Skipping model {model_name}")
        
        logger.info("="*80)
        logger.info(f"✓ Loaded {len(self.summarizers)} models successfully")
        logger.info(f"Available models: {list(self.summarizers.keys())}")
        logger.info("="*80)
    
    def summarize_all(self, articles: List[str]) -> Dict[str, List[str]]:

        results = {}
        
        for model_name, summarizer in self.summarizers.items():
            logger.info(f"\n{'='*80}")
            logger.info(f"GENERATING SUMMARIES WITH: {model_name}")
            logger.info(f"{'='*80}")
            
            summaries = summarizer.summarize_batch(articles)
            results[model_name] = summaries
        
        return results
