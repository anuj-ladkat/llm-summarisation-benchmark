"""
Text preprocessing module with advanced NLP techniques

I created this module to handle all text preprocessing in one place.
I use NLTK because it's reliable and well-documented. I added POS-aware
lemmatization because it's more accurate than simple lemmatization
(e.g., "better" as adjective vs. adverb gets different treatments).
"""
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
import re
import logging
from typing import List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextPreprocessor:
    """Handle text preprocessing for extractive summarization
    
    I designed this class to provide both heavy preprocessing (for TF-IDF)
    and minimal preprocessing (for LLMs). The order of operations matters -
    I lemmatize before removing stopwords because POS tagging needs full sentences.
    """
    
    def __init__(self):
        """Initialize preprocessor and download required NLTK data
        
        I download NLTK data automatically on first run so users don't have
        to do it manually. I handle errors gracefully if downloads fail.
        """
        self._download_nltk_data()
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        # I use regex to preserve hyphenated words like "covid-19" and "state-of-the-art"
        self.token_pattern = re.compile(r'^[a-zA-Z0-9\-]+$')
    
    def _download_nltk_data(self):
        """Download required NLTK resources with robust error handling"""
        resources = {
            'punkt': 'tokenizers/punkt',
            'stopwords': 'corpora/stopwords',
            'wordnet': 'corpora/wordnet',
            'averaged_perceptron_tagger': 'taggers/averaged_perceptron_tagger',
            'omw-1.4': 'corpora/omw-1.4'  # For multilingual wordnet
        }
        
        for resource, path in resources.items():
            try:
                nltk.data.find(path)
            except LookupError:
                try:
                    logger.info(f"Downloading NLTK resource: {resource}")
                    nltk.download(resource, quiet=True)
                except Exception as e:
                    logger.warning(f"Could not download {resource}: {e}")
    
    def _get_wordnet_pos(self, treebank_tag: str) -> str:

        if treebank_tag.startswith('J'):
            return wordnet.ADJ
        elif treebank_tag.startswith('V'):
            return wordnet.VERB
        elif treebank_tag.startswith('N'):
            return wordnet.NOUN
        elif treebank_tag.startswith('R'):
            return wordnet.ADV
        else:
            return wordnet.NOUN  # Default to noun
    
    def segment_sentences(self, text: str) -> List[str]:

        if not text or len(text.strip()) == 0:
            return []
        
        sentences = sent_tokenize(text)
        # Filter sentences based on token count (more robust than character count)
        filtered_sentences = []
        for s in sentences:
            s = s.strip()
            # Use token-based filtering instead of character-based
            tokens = word_tokenize(s)
            if len(tokens) > 5:  # At least 5 tokens
                filtered_sentences.append(s)
        
        return filtered_sentences
    
    def tokenize(self, text: str) -> List[str]:

        if not text:
            return []
        
        tokens = word_tokenize(text.lower())
        # Filter tokens using regex pattern (preserves hyphenated words)
        tokens = [t for t in tokens if self.token_pattern.match(t)]
        return tokens
    
    def normalize_numbers(self, tokens: List[str]) -> List[str]:

        normalized = []
        for token in tokens:
            # Check if token is primarily numeric
            if re.match(r'^\d+[\d\-\.]*$', token):
                normalized.append('<NUM>')
            else:
                normalized.append(token)
        return normalized
    
    def lemmatize_with_pos(self, tokens: List[str]) -> List[str]:

        try:
            # Get POS tags for tokens
            pos_tags = pos_tag(tokens)
            
            # Lemmatize with appropriate POS tag
            lemmatized = []
            for token, tag in pos_tags:
                wordnet_pos = self._get_wordnet_pos(tag)
                lemma = self.lemmatizer.lemmatize(token, pos=wordnet_pos)
                lemmatized.append(lemma)
            
            return lemmatized
        except Exception as e:
            logger.warning(f"POS tagging failed, using default lemmatization: {e}")
            # Fallback to simple lemmatization
            return [self.lemmatizer.lemmatize(t) for t in tokens]
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:

        return [t for t in tokens if t not in self.stop_words]
    
    def lemmatize(self, tokens: List[str]) -> List[str]:

        return [self.lemmatizer.lemmatize(t) for t in tokens]
    
    def preprocess_for_extractive(self, text: str) -> List[str]:

        # Step 1: Tokenize with improved filtering
        tokens = self.tokenize(text)
        
        # Step 2: Optional number normalization
        tokens = self.normalize_numbers(tokens)
        
        # Step 3: POS-aware lemmatization (before stopword removal)
        tokens = self.lemmatize_with_pos(tokens)
        
        # Step 4: Remove stopwords (after lemmatization for better matching)
        tokens = self.remove_stopwords(tokens)
        
        return tokens
    
    def clean_for_llm(self, text: str) -> str:

        # Only remove extra whitespace and keep punctuation intact
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
