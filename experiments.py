"""
Experiment runner for different configurations
"""
import pandas as pd
from typing import Dict, List
import logging
from extractive import ExtractiveSummarizer
from llm import LLMSummarizer
from evaluation import Evaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExperimentRunner:
    
    def __init__(self):
        self.evaluator = Evaluator()
        self.results = []
    
    def experiment_1_baseline_comparison(
        self, 
        articles: List[str], 
        references: List[str]
    ) -> Dict:
        logger.info("="*80)
        logger.info("EXPERIMENT 1: Baseline Comparison (3 sentences)")
        logger.info("="*80)
        
        # Extractive summarization
        ext_summarizer = ExtractiveSummarizer(num_sentences=3)
        ext_summaries = ext_summarizer.summarize_batch(articles)
        ext_results = self.evaluator.evaluate_all(ext_summaries, references, "Extractive")
        
        # LLM summarization
        llm_summarizer = LLMSummarizer()
        llm_summaries = llm_summarizer.summarize_batch(articles)
        llm_results = self.evaluator.evaluate_all(llm_summaries, references, "LLM")
        
        result = {
            'experiment': 'Baseline Comparison',
            'config': 'num_sentences=3',
            'extractive_results': ext_results,
            'llm_results': llm_results,
            'extractive_summaries': ext_summaries,
            'llm_summaries': llm_summaries
        }
        
        self.results.append(result)
        return result
    
    def experiment_2_length_variation(
        self, 
        articles: List[str], 
        references: List[str]
    ) -> Dict:
        logger.info("="*80)
        logger.info("EXPERIMENT 2: Length Variation")
        logger.info("="*80)
        
        results = {}
        
        for num_sentences in [2, 4]:
            logger.info(f"\nTesting with {num_sentences} sentences...")
            
            # Extractive
            ext_summarizer = ExtractiveSummarizer(num_sentences=num_sentences)
            ext_summaries = ext_summarizer.summarize_batch(articles)
            ext_results = self.evaluator.evaluate_all(
                ext_summaries, references, f"Extractive-{num_sentences}"
            )
            
            # LLM (adjust max_length)
            max_length = 80 if num_sentences == 2 else 160
            llm_summarizer = LLMSummarizer(max_length=max_length)
            llm_summaries = llm_summarizer.summarize_batch(articles)
            llm_results = self.evaluator.evaluate_all(
                llm_summaries, references, f"LLM-{num_sentences}"
            )
            
            results[f'{num_sentences}_sentences'] = {
                'extractive': ext_results,
                'llm': llm_results
            }
        
        result = {
            'experiment': 'Length Variation',
            'results': results
        }
        
        self.results.append(result)
        return result
    
    def experiment_3_position_weighting(
        self, 
        articles: List[str], 
        references: List[str]
    ) -> Dict:
        logger.info("="*80)
        logger.info("EXPERIMENT 3: Position Weighting Impact")
        logger.info("="*80)
        
        results = {}
        
        for position_weight in [0.0, 0.3, 0.5, 0.7]:
            logger.info(f"\nTesting with position_weight={position_weight}...")
            
            ext_summarizer = ExtractiveSummarizer(
                num_sentences=3, 
                position_weight=position_weight
            )
            ext_summaries = ext_summarizer.summarize_batch(articles)
            ext_results = self.evaluator.evaluate_all(
                ext_summaries, references, f"Extractive-PW{position_weight}"
            )
            
            results[f'weight_{position_weight}'] = ext_results
        
        result = {
            'experiment': 'Position Weighting',
            'results': results
        }
        
        self.results.append(result)
        return result
    
    def create_experiment_summary(self) -> pd.DataFrame:
        summary_data = []
        
        for result in self.results:
            if result['experiment'] == 'Baseline Comparison':
                for method in ['extractive', 'llm']:
                    key = f'{method}_results'
                    if key in result:
                        row = {
                            'Experiment': result['experiment'],
                            'Method': method.capitalize(),
                            'Config': result['config']
                        }
                        row.update(result[key])
                        summary_data.append(row)
        
        return pd.DataFrame(summary_data)
