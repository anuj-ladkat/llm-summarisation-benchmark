
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU
from bert_score import score as bert_score
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Evaluator:
    
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'], 
            use_stemmer=True  # I enable stemming for better matching
        )
        self.bleu = BLEU()
    
    def compute_rouge(
        self, 
        predictions: List[str], 
        references: List[str]
    ) -> Dict[str, float]:
        rouge1_scores = []
        rouge2_scores = []
        rougeL_scores = []
        
        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rouge2_scores.append(scores['rouge2'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)
        
        return {
            'ROUGE-1': np.mean(rouge1_scores),
            'ROUGE-2': np.mean(rouge2_scores),
            'ROUGE-L': np.mean(rougeL_scores),
        }
    
    def compute_bleu(
        self, 
        predictions: List[str], 
        references: List[str]
    ) -> Dict[str, float]:
        # Format references for sacrebleu (list of lists)
        refs = [[ref] for ref in references]
        
        bleu_scores = {}
        
        # Compute BLEU for different n-grams
        for n in range(1, 5):
            try:
                bleu = BLEU(max_ngram_order=n)
                score = bleu.corpus_score(predictions, list(zip(*refs)))
                bleu_scores[f'BLEU-{n}'] = score.score
            except Exception as e:
                logger.warning(f"Error computing BLEU-{n}: {e}")
                bleu_scores[f'BLEU-{n}'] = 0.0
        
        return bleu_scores
    
    def compute_bertscore(
        self, 
        predictions: List[str], 
        references: List[str],
        model_type: str = "microsoft/deberta-xlarge-mnli",
        fallback_model: str = "bert-base-uncased"
    ) -> Dict[str, float]:
        logger.info(f"Computing BERTScore with model: {model_type}")
        
        try:
            P, R, F1 = bert_score(
                predictions, 
                references, 
                model_type=model_type,
                verbose=False
            )
            
            logger.info(f"✓ BERTScore computed successfully with {model_type}")
            
            return {
                'BERTScore-P': P.mean().item(),
                'BERTScore-R': R.mean().item(),
                'BERTScore-F1': F1.mean().item(),
            }
        except Exception as e:
            logger.error(f"✗ Error computing BERTScore with {model_type}: {e}")
            logger.warning(f"Falling back to {fallback_model}")
            
            try:
                P, R, F1 = bert_score(
                    predictions, 
                    references, 
                    model_type=fallback_model,
                    verbose=False
                )
                
                logger.info(f"✓ BERTScore computed with fallback model {fallback_model}")
                
                return {
                    'BERTScore-P': P.mean().item(),
                    'BERTScore-R': R.mean().item(),
                    'BERTScore-F1': F1.mean().item(),
                }
            except Exception as e2:
                logger.error(f"✗ Fallback also failed: {e2}")
                return {
                    'BERTScore-P': 0.0,
                    'BERTScore-R': 0.0,
                    'BERTScore-F1': 0.0,
                }
    
    def evaluate_all(
        self, 
        predictions: List[str], 
        references: List[str],
        method_name: str = "Method",
        bertscore_model: str = "microsoft/deberta-xlarge-mnli",
        bertscore_fallback: str = "bert-base-uncased"
    ) -> Dict[str, float]:
        logger.info(f"Evaluating {method_name}...")
        logger.info("="*80)
        
        results = {}
        
        # ROUGE scores
        logger.info("Computing ROUGE scores...")
        rouge_scores = self.compute_rouge(predictions, references)
        results.update(rouge_scores)
        logger.info(f"✓ ROUGE-1: {rouge_scores['ROUGE-1']:.4f}")
        
        # BLEU scores
        logger.info("Computing BLEU scores...")
        bleu_scores = self.compute_bleu(predictions, references)
        results.update(bleu_scores)
        logger.info(f"✓ BLEU-1: {bleu_scores['BLEU-1']:.4f}")
        
        # BERTScore
        logger.info("Computing BERTScore...")
        bert_scores = self.compute_bertscore(
            predictions, 
            references,
            model_type=bertscore_model,
            fallback_model=bertscore_fallback
        )
        results.update(bert_scores)
        logger.info(f"✓ BERTScore-F1: {bert_scores['BERTScore-F1']:.4f}")
        
        logger.info("="*80)
        logger.info(f"✓ Evaluation complete for {method_name}")
        logger.info("="*80)
        return results
    
    def create_comparison_table(
        self, 
        extractive_results: Dict[str, float],
        llm_results: Dict[str, float]
    ) -> pd.DataFrame:
        df = pd.DataFrame({
            'Extractive': extractive_results,
            'LLM': llm_results
        })
        
        # Calculate difference
        df['Difference'] = df['LLM'] - df['Extractive']
        
        return df


class QualitativeEvaluator:
    """Manual qualitative evaluation framework"""
    
    def __init__(self):
        """Initialize qualitative evaluator"""
        self.criteria = [
            'coherence',
            'fluency',
            'coverage',
            'redundancy',
            'hallucination'
        ]
    
    def create_evaluation_template(
        self, 
        articles: List[str],
        extractive_summaries: List[str],
        llm_summaries: List[str],
        reference_summaries: List[str]
    ) -> pd.DataFrame:
        
        data = []
        
        for idx, (article, ext_sum, llm_sum, ref_sum) in enumerate(
            zip(articles, extractive_summaries, llm_summaries, reference_summaries)
        ):
            data.append({
                'sample_id': idx,
                'article': article[:200] + '...',
                'extractive_summary': ext_sum,
                'llm_summary': llm_sum,
                'reference_summary': ref_sum,
                'ext_coherence': None,
                'ext_fluency': None,
                'ext_coverage': None,
                'ext_redundancy': None,
                'llm_coherence': None,
                'llm_fluency': None,
                'llm_coverage': None,
                'llm_redundancy': None,
                'llm_hallucination': None
            })
        
        return pd.DataFrame(data)
    
    def save_evaluation_template(
        self, 
        df: pd.DataFrame, 
        filepath: str = 'results/qualitative_evaluation_template.csv'
    ):
        """Save evaluation template to CSV"""
        df.to_csv(filepath, index=False)
        logger.info(f"Qualitative evaluation template saved to {filepath}")
        logger.info("Please manually score each summary on a 1-5 scale")
