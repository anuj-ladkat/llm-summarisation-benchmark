"""
Visualization module for results with multi-model support
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class Visualizer:
    """Create visualizations for evaluation results"""
    
    def __init__(self, output_dir: str = 'results/figures'):

        self.output_dir = output_dir
    
    def plot_metric_comparison(
        self, 
        comparison_df: pd.DataFrame,
        title: str = "Multi-Model Summarization Comparison",
        filename: str = "metric_comparison.png"
    ):

        fig, ax = plt.subplots(figsize=(16, 8))
        
        # Get only main metrics (exclude diff columns)
        main_metrics = [m for m in comparison_df.index if 'Diff' not in str(m)]
        
        # Get method columns (exclude diff columns)
        methods = [col for col in comparison_df.columns if 'Diff' not in col]
        
        # Prepare data
        metrics = main_metrics[:10]  # Limit to first 10 metrics for readability
        x = np.arange(len(metrics))
        width = 0.25
        
        # Create bars for each method
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        for i, method in enumerate(methods):
            offset = (i - len(methods)/2 + 0.5) * width
            scores = [comparison_df.loc[m, method] if m in comparison_df.index else 0 for m in metrics]
            bars = ax.bar(x + offset, scores, width, label=method, alpha=0.8, color=colors[i % len(colors)])
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.3f}',
                           ha='center', va='bottom', fontsize=7)
        
        # Customize plot
        ax.set_xlabel('Metrics', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/{filename}', dpi=300, bbox_inches='tight')
        logger.info(f"✓ Saved plot: {filename}")
        plt.close()
    
    def plot_metric_groups(
        self, 
        comparison_df: pd.DataFrame,
        filename: str = "metric_groups.png"
    ):

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Get method columns (exclude diff columns)
        methods = [col for col in comparison_df.columns if 'Diff' not in col]
        
        # Group metrics
        rouge_metrics = [m for m in comparison_df.index if 'ROUGE' in m]
        bleu_metrics = [m for m in comparison_df.index if 'BLEU' in m]
        bert_metrics = [m for m in comparison_df.index if 'BERT' in m]
        
        metric_groups = [
            (rouge_metrics, 'ROUGE Scores (Recall-Oriented)', axes[0]),
            (bleu_metrics, 'BLEU Scores (Precision-Oriented)', axes[1]),
            (bert_metrics, 'BERTScore (Semantic Similarity)', axes[2])
        ]
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        
        for metrics, title, ax in metric_groups:
            if not metrics:
                continue
            
            data = comparison_df.loc[metrics]
            x = np.arange(len(metrics))
            width = 0.25
            
            for i, method in enumerate(methods):
                offset = (i - len(methods)/2 + 0.5) * width
                ax.bar(x + offset, data[method], width, label=method, alpha=0.8, color=colors[i % len(colors)])
            
            ax.set_title(title, fontsize=11, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(metrics, rotation=45, ha='right', fontsize=9)
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/{filename}', dpi=300, bbox_inches='tight')
        logger.info(f"✓ Saved plot: {filename}")
        plt.close()
    
    def plot_difference_heatmap(
        self, 
        comparison_df: pd.DataFrame,
        filename: str = "difference_heatmap.png"
    ):

        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Get only main metrics and method columns
        main_metrics = [m for m in comparison_df.index if len(m) < 20][:15]
        methods = [col for col in comparison_df.columns if 'Diff' not in col]
        
        # Prepare data for heatmap
        data = comparison_df.loc[main_metrics, methods].T
        
        # Create heatmap
        sns.heatmap(
            data, 
            annot=True, 
            fmt='.3f', 
            cmap='RdYlGn', 
            center=0.5,
            cbar_kws={'label': 'Score'},
            ax=ax
        )
        
        ax.set_title('Multi-Method Comparison Heatmap', fontsize=14, fontweight='bold')
        ax.set_ylabel('Method', fontsize=12)
        ax.set_xlabel('Metric', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/{filename}', dpi=300, bbox_inches='tight')
        logger.info(f"✓ Saved plot: {filename}")
        plt.close()
    
    def create_example_comparison(
        self,
        article: str,
        extractive_summary: str,
        llm_summary: str,
        reference_summary: str,
        llm_summary2: str = "",
        filename: str = "example_comparison.txt"
    ):

        content = f"""
{'='*80}
EXAMPLE SUMMARY COMPARISON
{'='*80}

ORIGINAL ARTICLE (first 500 chars):
{'-'*80}
{article[:500]}...

REFERENCE SUMMARY:
{'-'*80}
{reference_summary}

EXTRACTIVE SUMMARY (TF-IDF):
{'-'*80}
{extractive_summary}

LLM SUMMARY (PEGASUS):
{'-'*80}
{llm_summary}
"""
        
        if llm_summary2:
            content += f"""
LLM SUMMARY (FLAN-T5):
{'-'*80}
{llm_summary2}
"""
        
        content += f"""
{'='*80}
"""
        
        with open(f'{self.output_dir}/{filename}', 'w', encoding='utf-8') as f:
            f.write(content)
        
        logger.info(f"✓ Saved example comparison: {filename}")
    
    def plot_score_distribution(
        self,
        summaries_file: str = 'results/summaries/all_summaries.csv',
        metric: str = 'rouge-l',
        filename: str = 'score_distribution.png'
    ):

        try:
            from rouge_score import rouge_scorer
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            
            # Load summaries
            df = pd.read_csv(summaries_file)
            logger.info(f"Loaded {len(df)} samples for score distribution")
            
            # Compute per-sample scores
            methods = ['Extractive', 'PEGASUS', 'FLAN-T5']
            summary_cols = ['extractive_summary', 'llm_pegasus_summary', 'llm_flan_summary']
            
            scores_data = {method: [] for method in methods}
            
            if 'rouge' in metric.lower():
                # Use ROUGE scorer - fix metric name format
                # 'rouge-1' -> 'rouge1', 'rouge-l' -> 'rougeL'
                rouge_metric = metric.lower().replace('-', '')
                if rouge_metric == 'rougel':
                    rouge_metric = 'rougeL'  # Capital L for ROUGE-L
                
                scorer = rouge_scorer.RougeScorer([rouge_metric], use_stemmer=True)
                
                for idx, row in df.iterrows():
                    reference = row['reference_summary']
                    
                    for method, col in zip(methods, summary_cols):
                        if pd.notna(row[col]) and pd.notna(reference):
                            scores = scorer.score(reference, row[col])
                            # Use F1 score
                            score = scores[rouge_metric].fmeasure
                            scores_data[method].append(score)
                
                metric_label = metric.upper()
                
            elif 'bleu' in metric.lower():
                # Use BLEU scorer
                smooth = SmoothingFunction().method1
                
                for idx, row in df.iterrows():
                    reference = row['reference_summary'].split()
                    
                    for method, col in zip(methods, summary_cols):
                        if pd.notna(row[col]):
                            candidate = row[col].split()
                            score = sentence_bleu([reference], candidate, smoothing_function=smooth)
                            scores_data[method].append(score)
                
                metric_label = 'BLEU'
            
            # Create box plot using matplotlib only
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Prepare data for box plot
            data_to_plot = [scores_data[method] for method in methods]
            
            # Create box plot
            bp = ax.boxplot(data_to_plot, labels=methods, patch_artist=True,
                           showmeans=True, meanline=True)
            
            # Customize colors
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.6)
            
            # Customize plot
            ax.set_xlabel('Method', fontsize=12, fontweight='bold')
            ax.set_ylabel(f'{metric_label} Score', fontsize=12, fontweight='bold')
            ax.set_title(f'Distribution of {metric_label} Scores Across Methods', 
                        fontsize=14, fontweight='bold')
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            
            # Add mean values as text
            for i, method in enumerate(methods):
                mean_val = np.mean(scores_data[method])
                ax.text(i+1, mean_val, f'{mean_val:.3f}', 
                       ha='center', va='bottom', fontweight='bold', fontsize=9)
            
            plt.tight_layout()
            plt.savefig(f'{self.output_dir}/{filename}', dpi=300, bbox_inches='tight')
            logger.info(f"✓ Saved plot: {filename}")
            plt.close()
            
        except Exception as e:
            logger.error(f"Error creating score distribution plot: {e}")
            import traceback
            traceback.print_exc()
    
    def plot_scatter_comparison(
        self,
        summaries_file: str = 'results/summaries/all_summaries.csv',
        metric: str = 'rouge-l',
        extractive_method: str = 'Extractive',
        llm_method: str = 'PEGASUS',
        filename: str = 'scatter_comparison.png'
    ):

        try:
            from rouge_score import rouge_scorer
            
            # Load summaries
            df = pd.read_csv(summaries_file)
            logger.info(f"Loaded {len(df)} samples for scatter comparison")
            
            # Compute per-sample scores
            extractive_scores = []
            llm_scores = []
            
            if 'rouge' in metric.lower():
                # Fix metric name format for rouge_scorer
                # 'rouge-1' -> 'rouge1', 'rouge-l' -> 'rougeL'
                rouge_metric = metric.lower().replace('-', '')
                if rouge_metric == 'rougel':
                    rouge_metric = 'rougeL'  # Capital L for ROUGE-L
                
                scorer = rouge_scorer.RougeScorer([rouge_metric], use_stemmer=True)
                
                for idx, row in df.iterrows():
                    reference = row['reference_summary']
                    
                    if pd.notna(row['extractive_summary']) and pd.notna(reference):
                        ext_score = scorer.score(reference, row['extractive_summary'])
                        extractive_scores.append(ext_score[rouge_metric].fmeasure)
                    
                    llm_col = 'llm_pegasus_summary' if llm_method == 'PEGASUS' else 'llm_flan_summary'
                    if pd.notna(row[llm_col]) and pd.notna(reference):
                        llm_score = scorer.score(reference, row[llm_col])
                        llm_scores.append(llm_score[rouge_metric].fmeasure)
                
                metric_label = metric.upper()
            
            # Create scatter plot
            fig, ax = plt.subplots(figsize=(10, 10))
            
            # Plot points with transparency
            ax.scatter(extractive_scores, llm_scores, alpha=0.5, s=50, 
                      color='#1f77b4', edgecolors='black', linewidth=0.5)
            
            # Add diagonal reference line (y = x)
            min_val = min(min(extractive_scores), min(llm_scores))
            max_val = max(max(extractive_scores), max(llm_scores))
            ax.plot([min_val, max_val], [min_val, max_val], 
                   'r--', linewidth=2, label='Equal Performance (y=x)', alpha=0.7)
            
            # Add labels and title
            ax.set_xlabel(f'{extractive_method} {metric_label} Score', 
                         fontsize=12, fontweight='bold')
            ax.set_ylabel(f'{llm_method} {metric_label} Score', 
                         fontsize=12, fontweight='bold')
            ax.set_title(f'{extractive_method} vs {llm_method} Performance Comparison', 
                        fontsize=14, fontweight='bold')
            
            # Add grid
            ax.grid(True, alpha=0.3, linestyle='--')
            
            # Add legend
            ax.legend(fontsize=10)
            
            # Add statistics text
            above_line = sum(1 for e, l in zip(extractive_scores, llm_scores) if l > e)
            below_line = sum(1 for e, l in zip(extractive_scores, llm_scores) if l < e)
            equal_line = len(extractive_scores) - above_line - below_line
            
            stats_text = f'{llm_method} better: {above_line} ({above_line/len(extractive_scores)*100:.1f}%)\n'
            stats_text += f'{extractive_method} better: {below_line} ({below_line/len(extractive_scores)*100:.1f}%)\n'
            stats_text += f'Equal: {equal_line} ({equal_line/len(extractive_scores)*100:.1f}%)'
            
            ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
                   fontsize=10, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            plt.tight_layout()
            plt.savefig(f'{self.output_dir}/{filename}', dpi=300, bbox_inches='tight')
            logger.info(f"✓ Saved plot: {filename}")
            plt.close()
            
        except Exception as e:
            logger.error(f"Error creating scatter comparison plot: {e}")
            import traceback
            traceback.print_exc()
    
    def plot_length_comparison(
        self,
        summaries_file: str = 'results/summaries/all_summaries.csv',
        filename: str = 'length_comparison.png'
    ):

        try:
            # Load summaries
            df = pd.read_csv(summaries_file)
            logger.info(f"Loaded {len(df)} samples for length comparison")
            
            # Compute average lengths (word count)
            methods = ['Reference', 'Extractive', 'PEGASUS', 'FLAN-T5']
            columns = ['reference_summary', 'extractive_summary', 
                      'llm_pegasus_summary', 'llm_flan_summary']
            
            avg_lengths = []
            for col in columns:
                lengths = df[col].dropna().apply(lambda x: len(str(x).split()))
                avg_lengths.append(lengths.mean())
            
            # Create bar chart
            fig, ax = plt.subplots(figsize=(10, 6))
            
            colors = ['#d62728', '#1f77b4', '#ff7f0e', '#2ca02c']
            bars = ax.bar(methods, avg_lengths, color=colors, alpha=0.7, 
                         edgecolor='black', linewidth=1.5)
            
            # Add value labels on bars
            for bar, length in zip(bars, avg_lengths):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{length:.1f}',
                       ha='center', va='bottom', fontsize=12, fontweight='bold')
            
            # Customize plot
            ax.set_xlabel('Method', fontsize=12, fontweight='bold')
            ax.set_ylabel('Average Length (words)', fontsize=12, fontweight='bold')
            ax.set_title('Average Summary Length Comparison', 
                        fontsize=14, fontweight='bold')
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            
            # Set y-axis to start from 0
            ax.set_ylim(bottom=0)
            
            plt.tight_layout()
            plt.savefig(f'{self.output_dir}/{filename}', dpi=300, bbox_inches='tight')
            logger.info(f"✓ Saved plot: {filename}")
            plt.close()
            
        except Exception as e:
            logger.error(f"Error creating length comparison plot: {e}")
            import traceback
            traceback.print_exc()
