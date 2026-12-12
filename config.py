"""
Configuration file for the NLP summarization project

I centralized all hyperparameters here to make experimentation easier.
This way I can tune parameters without modifying the core implementation files.
"""

# Dataset Configuration
DATASET_CONFIG = {
    'name': 'cnn_dailymail',
    'version': '3.0.0',
    'split': 'test',  # I use only test split because I'm evaluating pre-trained models, not training
    'subset_size': 500,  # I chose 500 articles as a balance between comprehensive evaluation and runtime
    'min_article_length': 100,  # I filter out very short articles to ensure quality
    'min_summary_length': 20,  # I filter out very short summaries to avoid noise
}

# Extractive Summarization Configuration
EXTRACTIVE_CONFIG = {
    'num_sentences': 3,  # I chose 3 sentences to match typical news summary length
    'position_weight': 0.3,  # I set this to 0.3 because news articles often have important info early,
                             # but I don't want to rely solely on position (that would be too simplistic)
}

# LLM Summarization Configuration
LLM_CONFIG = {
    'models': [
        {
            'name': 'google/pegasus-cnn_dailymail',
            'max_length': 64,  # I tuned this to generate ~3 sentences, matching extractive output
            'min_length': 30,  # I set minimum to avoid overly short summaries
            'num_beams': 4,  # I use beam search with 4 beams for better quality (deterministic)
            'length_penalty': 2.0,  # I encourage longer summaries to capture more information
        },
        {
            'name': 'google/flan-t5-base',
            'max_length': 64,  # I keep same length as PEGASUS for fair comparison
            'min_length': 30,
            'num_beams': 4,  # I use same beam search settings across models
            'length_penalty': 2.0,
        }
    ],
    'batch_size': 1,  # I process one article at a time to avoid memory issues and ensure stability
    'max_input_length': 1024,  # I limit input to 1024 tokens to fit in GPU memory
}

# Evaluation Configuration
EVALUATION_CONFIG = {
    'rouge_metrics': ['rouge1', 'rouge2', 'rougeL'],  # I use all three ROUGE variants for comprehensive evaluation
    'bleu_ngrams': [1, 2, 3, 4],  # I compute BLEU-1 through BLEU-4 to assess different n-gram matches
    'bertscore_model': 'microsoft/deberta-xlarge-mnli',  # I chose DeBERTa-XLarge because it's state-of-the-art for semantic similarity
    'bertscore_fallback': 'bert-base-uncased',  # I provide a fallback in case the large model causes memory issues
}

# Qualitative Evaluation Configuration
QUALITATIVE_CONFIG = {
    'sample_size': 20,  # Number of samples for manual evaluation
    'criteria': [
        'coherence',  # How well ideas flow together
        'fluency',  # Grammar and readability
        'coverage',  # How much key information is included
        'redundancy',  # Repetition of information
        'hallucination',  # Factual errors (LLM only)
    ],
    'scale': (1, 5),  # Rating scale
}

# Experiment Configuration
EXPERIMENT_CONFIG = {
    'exp1_baseline': {
        'num_sentences': 3,
        'position_weight': 0.3,
    },
    'exp2_length_variation': {
        'lengths': [2, 4],  # Number of sentences to test
    },
    'exp3_position_weights': {
        'weights': [0.0, 0.3, 0.5, 0.7],  # Position weights to test
    },
    'experiment_subset_size': 50,  # Use smaller subset for experiments
}

# Output Configuration
OUTPUT_CONFIG = {
    'data_dir': 'data',
    'results_dir': 'results',
    'figures_dir': 'results/figures',
    'summaries_dir': 'results/summaries',
    'dataset_file': 'data/dataset.csv',
    'summaries_file': 'results/summaries/all_summaries.csv',
    'evaluation_file': 'results/evaluation_results.csv',
    'experiment_file': 'results/experiment_results.csv',
    'qualitative_file': 'results/qualitative_evaluation_template.csv',
    'analysis_file': 'results/analysis_report.txt',
}

# Visualization Configuration
VISUALIZATION_CONFIG = {
    'figure_size': (12, 6),
    'dpi': 300,
    'style': 'whitegrid',
    'color_palette': 'Set2',
}

# Logging Configuration
LOGGING_CONFIG = {
    'level': 'INFO',  # DEBUG, INFO, WARNING, ERROR, CRITICAL
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
}

# Performance Configuration
PERFORMANCE_CONFIG = {
    'use_gpu': True,  # Use GPU if available
    'num_workers': 4,  # Number of workers for data loading
    'cache_dir': '.cache',  # Cache directory for models
}


def get_config(config_name: str) -> dict:
    """
    Get configuration by name
    
    Args:
        config_name: Name of configuration
        
    Returns:
        Configuration dictionary
    """
    configs = {
        'dataset': DATASET_CONFIG,
        'extractive': EXTRACTIVE_CONFIG,
        'llm': LLM_CONFIG,
        'evaluation': EVALUATION_CONFIG,
        'qualitative': QUALITATIVE_CONFIG,
        'experiment': EXPERIMENT_CONFIG,
        'output': OUTPUT_CONFIG,
        'visualization': VISUALIZATION_CONFIG,
        'logging': LOGGING_CONFIG,
        'performance': PERFORMANCE_CONFIG,
    }
    
    return configs.get(config_name, {})


def print_config():
    """Print all configurations"""
    print("="*80)
    print("PROJECT CONFIGURATION")
    print("="*80)
    
    configs = [
        ('Dataset', DATASET_CONFIG),
        ('Extractive', EXTRACTIVE_CONFIG),
        ('LLM', LLM_CONFIG),
        ('Evaluation', EVALUATION_CONFIG),
        ('Qualitative', QUALITATIVE_CONFIG),
        ('Experiment', EXPERIMENT_CONFIG),
        ('Output', OUTPUT_CONFIG),
        ('Visualization', VISUALIZATION_CONFIG),
        ('Logging', LOGGING_CONFIG),
        ('Performance', PERFORMANCE_CONFIG),
    ]
    
    for name, config in configs:
        print(f"\n{name} Configuration:")
        print("-"*80)
        for key, value in config.items():
            print(f"  {key}: {value}")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    print_config()
