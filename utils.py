"""
Utility functions for the project
"""
import os
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List
import logging

logger = logging.getLogger(__name__)


def ensure_dir(directory: str):

    Path(directory).mkdir(parents=True, exist_ok=True)


def save_json(data: Dict, filepath: str):

    ensure_dir(os.path.dirname(filepath))
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved JSON to {filepath}")


def load_json(filepath: str) -> Dict:

    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    logger.info(f"Loaded JSON from {filepath}")
    return data


def save_pickle(data: Any, filepath: str):

    ensure_dir(os.path.dirname(filepath))
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    logger.info(f"Saved pickle to {filepath}")


def load_pickle(filepath: str) -> Any:

    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    logger.info(f"Loaded pickle from {filepath}")
    return data


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:

    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def count_words(text: str) -> int:

    return len(text.split())


def count_sentences(text: str) -> int:

    return text.count('.') + text.count('!') + text.count('?')


def calculate_compression_ratio(original: str, summary: str) -> float:

    orig_words = count_words(original)
    summ_words = count_words(summary)
    
    if orig_words == 0:
        return 0.0
    
    return summ_words / orig_words


def format_results_table(results: Dict[str, float], title: str = "Results") -> str:

    lines = []
    lines.append("=" * 60)
    lines.append(title)
    lines.append("=" * 60)
    
    for key, value in results.items():
        lines.append(f"{key:30s}: {value:.4f}")
    
    lines.append("=" * 60)
    
    return "\n".join(lines)


def get_file_size(filepath: str) -> str:

    size = os.path.getsize(filepath)
    
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    
    return f"{size:.2f} TB"


def print_summary_comparison(
    article: str,
    extractive: str,
    llm: str,
    reference: str,
    max_article_length: int = 500
):

    print("=" * 80)
    print("SUMMARY COMPARISON")
    print("=" * 80)
    
    print("\nORIGINAL ARTICLE:")
    print("-" * 80)
    print(truncate_text(article, max_article_length))
    print(f"\n[Word count: {count_words(article)}]")
    
    print("\nREFERENCE SUMMARY:")
    print("-" * 80)
    print(reference)
    print(f"[Word count: {count_words(reference)}]")
    
    print("\nEXTRACTIVE SUMMARY:")
    print("-" * 80)
    print(extractive)
    print(f"[Word count: {count_words(extractive)}]")
    print(f"[Compression: {calculate_compression_ratio(article, extractive):.2%}]")
    
    print("\nLLM SUMMARY:")
    print("-" * 80)
    print(llm)
    print(f"[Word count: {count_words(llm)}]")
    print(f"[Compression: {calculate_compression_ratio(article, llm):.2%}]")
    
    print("\n" + "=" * 80)


def validate_summaries(summaries: List[str], min_length: int = 10) -> List[bool]:

    return [len(s.strip()) >= min_length for s in summaries]


def filter_invalid_summaries(
    articles: List[str],
    summaries: List[str],
    references: List[str],
    min_length: int = 10
) -> tuple:

    valid = validate_summaries(summaries, min_length)
    
    filtered_articles = [a for a, v in zip(articles, valid) if v]
    filtered_summaries = [s for s, v in zip(summaries, valid) if v]
    filtered_references = [r for r, v in zip(references, valid) if v]
    
    removed = len(articles) - len(filtered_articles)
    if removed > 0:
        logger.warning(f"Filtered out {removed} invalid summaries")
    
    return filtered_articles, filtered_summaries, filtered_references


class ProgressTracker:
    """Simple progress tracker for batch processing"""
    
    def __init__(self, total: int, description: str = "Processing"):

        self.total = total
        self.current = 0
        self.description = description
    
    def update(self, n: int = 1):
        """Update progress"""
        self.current += n
        percentage = (self.current / self.total) * 100
        print(f"\r{self.description}: {self.current}/{self.total} ({percentage:.1f}%)", end='')
        
        if self.current >= self.total:
            print()  # New line when complete
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        if self.current < self.total:
            print()  # Ensure new line


if __name__ == "__main__":
    # Test utilities
    print("Testing utility functions...")
    
    # Test text functions
    text = "This is a test. It has multiple sentences! Does it work?"
    print(f"Word count: {count_words(text)}")
    print(f"Sentence count: {count_sentences(text)}")
    print(f"Truncated: {truncate_text(text, 20)}")
    
    # Test compression ratio
    original = "This is a very long article with many words and sentences."
    summary = "Short summary."
    print(f"Compression ratio: {calculate_compression_ratio(original, summary):.2%}")
    
    print("\n✓ All utility functions working!")
