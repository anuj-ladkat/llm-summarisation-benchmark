"""
Main execution script for NLP summarization research project
"""
import os
import sys
import warnings
import pandas as pd
import logging
from pathlib import Path

# Suppress multiprocess ResourceTracker warnings (Python 3.12 compatibility issue)
warnings.filterwarnings('ignore', category=ResourceWarning)
warnings.filterwarnings('ignore', message='.*ResourceTracker.*')

# Suppress the specific AttributeError from multiprocess cleanup
if sys.version_info >= (3, 12):
    # Monkey patch for Python 3.12 compatibility
    try:
        import multiprocess.resource_tracker as resource_tracker
        original_stop = resource_tracker.ResourceTracker._stop_locked
        def patched_stop_locked(self):
            try:
                original_stop(self)
            except (AttributeError, RuntimeError):
                pass
        resource_tracker.ResourceTracker._stop_locked = patched_stop_locked
    except:
        pass

from data_loader import DataLoader
from extractive import ExtractiveSummarizer
from llm import MultiModelSummarizer
from evaluation import Evaluator
from experiments import ExperimentRunner
from visualization import Visualizer
from config import get_config

# Get configurations
dataset_config = get_config('dataset')
extractive_config = get_config('extractive')
llm_config = get_config('llm')
evaluation_config = get_config('evaluation')
qualitative_config = get_config('qualitative')
output_config = get_config('output')
logging_config = get_config('logging')

logging.basicConfig(
    level=getattr(logging, logging_config.get('level', 'INFO')),
    format=logging_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
)
logger = logging.getLogger(__name__)


def setup_directories():
    """Create necessary directories"""
    dirs = [
        output_config.get('data_dir', 'data'),
        output_config.get('results_dir', 'results'),
        output_config.get('figures_dir', 'results/figures'),
        output_config.get('summaries_dir', 'results/summaries')
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    logger.info(f"Directories created: {', '.join(dirs)}")


def main():
    """Main execution pipeline"""
    
    logger.info("="*80)
    logger.info("NLP SUMMARIZATION RESEARCH PROJECT")
    logger.info("Comparing Extractive vs LLM-based Summarization")
    logger.info("="*80)
    
    # Setup
    setup_directories()
    
    # 1. Load Data
    logger.info("\n" + "="*80)
    logger.info("STEP 1: Loading Dataset")
    logger.info("="*80)
    
    data_loader = DataLoader(subset_size=dataset_config.get('subset_size', 50))
    data = data_loader.load_data()
    data_loader.save_data(output_config.get('dataset_file', 'data/dataset.csv'))
    
    articles = data['article'].tolist()
    references = data['reference_summary'].tolist()
    
    logger.info(f"Loaded {len(articles)} articles")
    
    # 2. Generate Summaries
    logger.info("\n" + "="*80)
    logger.info("STEP 2: Generating Summaries")
    logger.info("="*80)
    
    # Extractive summaries
    logger.info("\nGenerating extractive summaries...")
    ext_summarizer = ExtractiveSummarizer(
        num_sentences=extractive_config.get('num_sentences', 3),
        position_weight=extractive_config.get('position_weight', 0.3)
    )
    extractive_summaries = ext_summarizer.summarize_batch(articles)
    
    # LLM summaries - Multiple models
    logger.info("\n" + "="*80)
    logger.info("GENERATING LLM SUMMARIES WITH MULTIPLE MODELS")
    logger.info("="*80)
    
    multi_summarizer = MultiModelSummarizer(llm_config.get('models', []))
    llm_results = multi_summarizer.summarize_all(articles)
    
    # Extract individual model summaries
    pegasus_summaries = llm_results.get('pegasus-cnn_dailymail', [])
    flan_summaries = llm_results.get('flan-t5-base', [])
    
    # Save summaries
    summaries_df = pd.DataFrame({
        'article': articles,
        'reference_summary': references,
        'extractive_summary': extractive_summaries,
        'llm_pegasus_summary': pegasus_summaries,
        'llm_flan_summary': flan_summaries
    })
    summaries_df.to_csv(output_config.get('summaries_file', 'results/summaries/all_summaries.csv'), index=False)
    logger.info(f"Summaries saved to {output_config.get('summaries_file', 'results/summaries/all_summaries.csv')}")
    
    # 3. Evaluation
    logger.info("\n" + "="*80)
    logger.info("STEP 3: Automatic Evaluation")
    logger.info("="*80)
    
    evaluator = Evaluator()
    
    # Get BERTScore model from config
    bertscore_model = evaluation_config.get('bertscore_model', 'microsoft/deberta-xlarge-mnli')
    bertscore_fallback = evaluation_config.get('bertscore_fallback', 'bert-base-uncased')
    
    # Evaluate extractive
    logger.info("\nEvaluating Extractive method...")
    extractive_results = evaluator.evaluate_all(
        extractive_summaries, 
        references, 
        "Extractive",
        bertscore_model=bertscore_model,
        bertscore_fallback=bertscore_fallback
    )
    
    # Evaluate PEGASUS
    logger.info("\nEvaluating PEGASUS method...")
    pegasus_results = evaluator.evaluate_all(
        pegasus_summaries, 
        references, 
        "PEGASUS",
        bertscore_model=bertscore_model,
        bertscore_fallback=bertscore_fallback
    )
    
    # Evaluate FLAN-T5
    logger.info("\nEvaluating FLAN-T5 method...")
    flan_results = evaluator.evaluate_all(
        flan_summaries, 
        references, 
        "FLAN-T5",
        bertscore_model=bertscore_model,
        bertscore_fallback=bertscore_fallback
    )
    
    # Create comparison table for all methods
    comparison_df = pd.DataFrame({
        'Extractive': extractive_results,
        'PEGASUS': pegasus_results,
        'FLAN-T5': flan_results
    })
    
    # Calculate differences from extractive baseline
    comparison_df['PEGASUS-Diff'] = comparison_df['PEGASUS'] - comparison_df['Extractive']
    comparison_df['FLAN-Diff'] = comparison_df['FLAN-T5'] - comparison_df['Extractive']
    
    logger.info("\n" + "="*80)
    logger.info("EVALUATION RESULTS")
    logger.info("="*80)
    print("\n", comparison_df.to_string())
    
    # Save results
    comparison_df.to_csv(output_config.get('evaluation_file', 'results/evaluation_results.csv'))
    logger.info(f"\nResults saved to {output_config.get('evaluation_file', 'results/evaluation_results.csv')}")
    
    # 4. Visualizations
    logger.info("\n" + "="*80)
    logger.info("STEP 4: Creating Visualizations")
    logger.info("="*80)
    
    visualizer = Visualizer(output_dir=output_config.get('figures_dir', 'results/figures'))
    
    # Existing visualizations
    logger.info("\nGenerating comparison visualizations...")
    visualizer.plot_metric_comparison(comparison_df)
    visualizer.plot_metric_groups(comparison_df)
    visualizer.plot_difference_heatmap(comparison_df)
    
    # NEW: Research-level visualizations
    logger.info("\nGenerating research-level visualizations...")
    
    # 1. Box plots - Score distributions
    logger.info("  - Creating box plot for ROUGE-L distribution...")
    visualizer.plot_score_distribution(
        summaries_file=output_config.get('summaries_file', 'results/summaries/all_summaries.csv'),
        metric='rouge-l',
        filename='score_distribution_rouge_l.png'
    )
    
    logger.info("  - Creating box plot for ROUGE-1 distribution...")
    visualizer.plot_score_distribution(
        summaries_file=output_config.get('summaries_file', 'results/summaries/all_summaries.csv'),
        metric='rouge-1',
        filename='score_distribution_rouge_1.png'
    )
    
    # 2. Scatter plots - Method comparisons
    logger.info("  - Creating scatter plot (Extractive vs PEGASUS)...")
    visualizer.plot_scatter_comparison(
        summaries_file=output_config.get('summaries_file', 'results/summaries/all_summaries.csv'),
        metric='rouge-l',
        extractive_method='Extractive',
        llm_method='PEGASUS',
        filename='scatter_extractive_vs_pegasus.png'
    )
    
    logger.info("  - Creating scatter plot (Extractive vs FLAN-T5)...")
    visualizer.plot_scatter_comparison(
        summaries_file=output_config.get('summaries_file', 'results/summaries/all_summaries.csv'),
        metric='rouge-l',
        extractive_method='Extractive',
        llm_method='FLAN-T5',
        filename='scatter_extractive_vs_flan.png'
    )
    
    # 3. Length comparison
    logger.info("  - Creating length comparison bar chart...")
    visualizer.plot_length_comparison(
        summaries_file=output_config.get('summaries_file', 'results/summaries/all_summaries.csv'),
        filename='length_comparison.png'
    )
    
    # Create example comparisons
    logger.info("\nGenerating example comparisons...")
    for i in range(min(3, len(articles))):
        visualizer.create_example_comparison(
            articles[i],
            extractive_summaries[i],
            pegasus_summaries[i] if i < len(pegasus_summaries) else "",
            references[i],
            llm_summary2=flan_summaries[i] if i < len(flan_summaries) else "",
            filename=f'example_comparison_{i+1}.txt'
        )
    
    logger.info("\n✓ All visualizations saved to results/figures/")
    
    # 5. Skip Experiments (Using Main Results)
    logger.info("\n" + "="*80)
    logger.info("STEP 5: Skipping Additional Experiments (Using Main Results)")
    logger.info("="*80)
    logger.info("Experiments would re-run LLM summarization multiple times.")
    logger.info("Using the main results from Step 2 instead.")
    
    # Create a simple experiment summary from main results
    exp1_results = {
        'experiment': 'Multi-Model Comparison',
        'config': 'num_sentences=3, models=PEGASUS+FLAN-T5',
        'extractive_results': extractive_results,
        'pegasus_results': pegasus_results,
        'flan_results': flan_results,
    }
    
    # Save simplified experiment results
    exp_summary = pd.DataFrame([
        {'Experiment': 'Multi-Model', 'Method': 'Extractive', **extractive_results},
        {'Experiment': 'Multi-Model', 'Method': 'PEGASUS', **pegasus_results},
        {'Experiment': 'Multi-Model', 'Method': 'FLAN-T5', **flan_results}
    ])
    exp_summary.to_csv(output_config.get('experiment_file', 'results/experiment_results.csv'), index=False)
    logger.info(f"Experiment results saved to {output_config.get('experiment_file', 'results/experiment_results.csv')}")
    
    # 6. Generate Analysis Report
    logger.info("\n" + "="*80)
    logger.info("STEP 6: Generating Analysis Report")
    logger.info("="*80)
    
    generate_analysis_report(comparison_df, exp1_results, num_articles=len(articles))
    
    logger.info("\n" + "="*80)
    logger.info("PROJECT COMPLETE!")
    logger.info("="*80)
    logger.info("\nGenerated files:")
    logger.info(f"  - {output_config.get('dataset_file', 'data/dataset.csv')}")
    logger.info("  - results/summaries/all_summaries.csv")
    logger.info("  - results/evaluation_results.csv")
    logger.info("  - results/experiment_results.csv")
    logger.info("  - results/figures/metric_comparison.png")
    logger.info("  - results/figures/metric_groups.png")
    logger.info("  - results/figures/difference_heatmap.png")
    logger.info("  - results/figures/score_distribution_rouge_l.png (NEW)")
    logger.info("  - results/figures/score_distribution_rouge_1.png (NEW)")
    logger.info("  - results/figures/scatter_extractive_vs_pegasus.png (NEW)")
    logger.info("  - results/figures/scatter_extractive_vs_flan.png (NEW)")
    logger.info("  - results/figures/length_comparison.png (NEW)")
    logger.info("  - results/analysis_report.txt")


def generate_analysis_report(comparison_df: pd.DataFrame, exp_results: dict, num_articles: int = None):
    """Generate comprehensive analysis report for multi-model comparison"""
    
    # Get main metrics (non-std columns)
    main_metrics = [col for col in comparison_df.index if '-std' not in col]
    
    report = f"""
{'='*80}
NLP SUMMARIZATION RESEARCH PROJECT - MULTI-MODEL ANALYSIS REPORT
{'='*80}

1. OVERVIEW
{'-'*80}
This report compares three summarization approaches:
- Extractive (TF-IDF based)
- PEGASUS (google/pegasus-cnn_dailymail)
- FLAN-T5 (google/flan-t5-base)

Dataset: CNN/DailyMail ({num_articles if num_articles is not None else 'unknown number of'} articles)

2. EVALUATION METRICS
{'-'*80}

{comparison_df.to_string()}

3. KEY FINDINGS
{'-'*80}

A. ROUGE Scores (Recall-Oriented):
   - Measures content overlap and recall
   - ROUGE-1: Unigram overlap
   - ROUGE-2: Bigram overlap (more strict)
   - ROUGE-L: Longest common subsequence
   
   Best ROUGE-1: {comparison_df.loc['ROUGE-1'].idxmax()} ({comparison_df.loc['ROUGE-1'].max():.4f})
   
B. BLEU Scores (Precision-Oriented):
   - Measures precision of generated summaries
   - Higher n-grams = stricter matching
   
   Best BLEU-1: {comparison_df.loc['BLEU-1'].idxmax()} ({comparison_df.loc['BLEU-1'].max():.4f})
   
C. BERTScore (Semantic Similarity):
   - Measures deep semantic similarity using DeBERTa-XLarge
   - Captures meaning even when wording differs
   - Most important for understanding true quality
   
   Best BERTScore-F1: {comparison_df.loc['BERTScore-F1'].idxmax()} ({comparison_df.loc['BERTScore-F1'].max():.4f})

4. MODEL COMPARISON
{'-'*80}

EXTRACTIVE METHOD (TF-IDF):
Strengths:
  ✓ Fast and computationally efficient
  ✓ Factually accurate (uses original sentences)
  ✓ No hallucination risk
  ✓ Interpretable and explainable

Weaknesses:
  ✗ May lack coherence between sentences
  ✗ Cannot paraphrase or simplify
  ✗ Limited by original sentence structure

PEGASUS (google/pegasus-cnn_dailymail):
Strengths:
  ✓ Pre-trained specifically for summarization
  ✓ Good balance of quality and speed
  ✓ Can paraphrase and simplify
  ✓ Coherent output

Weaknesses:
  ✗ Computationally expensive
  ✗ Risk of hallucination
  ✗ Requires GPU for efficiency

FLAN-T5 (google/flan-t5-base):
Strengths:
  ✓ Instruction-tuned for better following
  ✓ Versatile multi-task model
  ✓ Good generalization

Weaknesses:
  ✗ May be less specialized for summarization
  ✗ Requires careful prompt engineering
  ✗ Computationally expensive

5. RECOMMENDATIONS
{'-'*80}

Use EXTRACTIVE when:
- Speed and efficiency are critical
- Factual accuracy is paramount
- Resources are limited
- Interpretability is required

Use PEGASUS when:
- Quality and coherence are most important
- Summarization-specific task
- GPU resources available
- Natural language output is valued

Use FLAN-T5 when:
- Multi-task capabilities needed
- Instruction following is important
- Flexibility in output format required

6. FUTURE WORK
{'-'*80}
- Hybrid approaches combining extractive and abstractive
- Fine-tuning models on domain-specific data
- Exploring other evaluation metrics (METEOR, etc.)
- Human evaluation studies
- Cross-domain generalization testing
- Ensemble methods combining multiple models

{'='*80}
END OF REPORT
{'='*80}
"""
    
    with open(output_config.get('analysis_file', 'results/analysis_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report)
    
    logger.info(f"Analysis report saved to {output_config.get('analysis_file', 'results/analysis_report.txt')}")


if __name__ == "__main__":
    # Critical: Set multiprocessing start method for Python 3.12+ compatibility
    import multiprocessing
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Already set
    
    main()
