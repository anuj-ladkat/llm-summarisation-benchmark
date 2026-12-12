from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List, Tuple, Optional
import logging
from preprocess import TextPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExtractiveSummarizer:
    
    def __init__(
        self, 
        num_sentences: int = 3, 
        position_weight: float = 0.3,
        mmr_lambda: float = 0.7,
        use_ner_boost: bool = True
    ):

        self.num_sentences = num_sentences
        self.position_weight = position_weight
        self.mmr_lambda = mmr_lambda
        self.use_ner_boost = use_ner_boost
        self.preprocessor = TextPreprocessor()
        
        # I try to load spaCy for NER, but gracefully fall back if it's not available
        self.nlp = None
        if use_ner_boost:
            try:
                import spacy
                self.nlp = spacy.load('en_core_web_sm')
            except:
                logger.info("spaCy not available, NER boost disabled")
                self.use_ner_boost = False
    
    def _get_sentence_length_penalty(self, sentence: str) -> float:

        words = self.preprocessor.tokenize(sentence)
        word_count = len(words)
        
        # I chose 5-40 words as optimal range based on manual inspection of summaries
        if word_count < 5:
            # I apply a penalty for very short sentences
            return 0.5 + (word_count / 10)  # Gradually increases from 0.5 to 1.0
        elif word_count > 40:
            # I apply a penalty for very long sentences
            penalty = max(0.5, 1.0 - ((word_count - 40) / 100))
            return penalty
        else:
            # No penalty for sentences in the optimal range
            return 1.0
    
    def _get_ner_boost(self, sentence: str) -> float:

        if not self.use_ner_boost or self.nlp is None:
            return 1.0
        
        try:
            doc = self.nlp(sentence)
            # I focus on important entity types that indicate key information
            important_entities = ['PERSON', 'ORG', 'GPE', 'EVENT', 'PRODUCT']
            has_important_entity = any(
                ent.label_ in important_entities for ent in doc.ents
            )
            
            if has_important_entity:
                return 1.1  # I give a 10% boost
            return 1.0
        except:
            return 1.0
    
    def _normalize_scores(self, scores: List[float]) -> np.ndarray:

        scores_array = np.array(scores)
        
        # Handle edge case where all scores are the same
        if np.std(scores_array) == 0:
            return np.ones_like(scores_array)
        
        # Min-max normalization
        min_score = np.min(scores_array)
        max_score = np.max(scores_array)
        
        if max_score - min_score == 0:
            return np.ones_like(scores_array)
        
        normalized = (scores_array - min_score) / (max_score - min_score)
        return normalized
    
    def _compute_sentence_scores(
        self, 
        sentences: List[str], 
        tfidf_matrix: np.ndarray
    ) -> np.ndarray:

        scores = []
        
        for idx, sentence in enumerate(sentences):
            # 1. TF-IDF relevance score
            tfidf_score = np.sum(tfidf_matrix[idx])
            
            # 2. Normalize by sentence length (sqrt normalization)
            words = self.preprocessor.tokenize(sentence)
            length_norm = len(words) if len(words) > 0 else 1
            normalized_score = tfidf_score / np.sqrt(length_norm)
            
            # 3. Improved position scoring (normalized between 0 and 1)
            position_score = 1 - (idx / len(sentences))
            
            # 4. Sentence length penalty
            length_penalty = self._get_sentence_length_penalty(sentence)
            
            # 5. Named entity boost (optional)
            ner_boost = self._get_ner_boost(sentence)
            
            # Combine all features
            final_score = (
                (1 - self.position_weight) * normalized_score + 
                self.position_weight * position_score
            ) * length_penalty * ner_boost
            
            scores.append(final_score)
        
        # Normalize final scores
        normalized_scores = self._normalize_scores(scores)
        return normalized_scores
    
    def _select_sentences_with_mmr(
        self,
        sentences: List[str],
        tfidf_matrix: np.ndarray,
        scores: np.ndarray,
        num_sentences: int
    ) -> List[int]:

        selected_indices = []
        remaining_indices = list(range(len(sentences)))
        
        # Select first sentence with highest score
        first_idx = np.argmax(scores)
        selected_indices.append(first_idx)
        remaining_indices.remove(first_idx)
        
        # Iteratively select remaining sentences
        while len(selected_indices) < num_sentences and remaining_indices:
            mmr_scores = []
            
            for idx in remaining_indices:
                # Relevance component
                relevance = scores[idx]
                
                # Redundancy component: max similarity to already selected sentences
                similarities = []
                for selected_idx in selected_indices:
                    # Compute cosine similarity using TF-IDF vectors
                    sim = cosine_similarity(
                        tfidf_matrix[idx].reshape(1, -1),
                        tfidf_matrix[selected_idx].reshape(1, -1)
                    )[0][0]
                    similarities.append(sim)
                
                max_similarity = max(similarities) if similarities else 0
                
                # MMR score: balance relevance and diversity
                mmr_score = (
                    self.mmr_lambda * relevance - 
                    (1 - self.mmr_lambda) * max_similarity
                )
                mmr_scores.append(mmr_score)
            
            # Select sentence with highest MMR score
            best_idx_in_remaining = np.argmax(mmr_scores)
            best_idx = remaining_indices[best_idx_in_remaining]
            
            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)
        
        return selected_indices
    
    def summarize(self, article: str) -> str:
        try:
            # Handle edge cases
            if not article or len(article.strip()) < 50:
                logger.warning("Article too short for summarization")
                return article.strip()
            
            # Segment into sentences
            sentences = self.preprocessor.segment_sentences(article)
            
            if len(sentences) == 0:
                return article[:200]  # Return first 200 chars as fallback
            
            # If article has fewer sentences than requested, return all
            if len(sentences) <= self.num_sentences:
                return ' '.join(sentences)
            
            # Preprocess sentences for TF-IDF
            preprocessed_sentences = []
            for sent in sentences:
                tokens = self.preprocessor.preprocess_for_extractive(sent)
                preprocessed_sentences.append(' '.join(tokens))
            
            # Compute TF-IDF with improved parameters (adaptive min_df for short docs)
            min_df = min(2, len(sentences) - 1) if len(sentences) > 2 else 1
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),  # Use unigrams and bigrams
                max_df=0.9,          # Ignore terms in >90% of documents
                min_df=min_df        # Adaptive: at least 2 docs or 1 for short texts
            )
            tfidf_matrix = vectorizer.fit_transform(preprocessed_sentences).toarray()
            
            # Compute sentence scores
            scores = self._compute_sentence_scores(sentences, tfidf_matrix)
            
            # Select top sentences using MMR for redundancy reduction
            top_indices = self._select_sentences_with_mmr(
                sentences, 
                tfidf_matrix, 
                scores, 
                self.num_sentences
            )
            
            # Sort by original order to maintain coherence
            top_indices = sorted(top_indices)
            
            # Generate summary
            summary_sentences = [sentences[i] for i in top_indices]
            summary = ' '.join(summary_sentences)
            
            return summary
            
        except Exception as e:
            logger.error(f"Error in extractive summarization: {e}")
            # Return first few sentences as fallback
            sentences = self.preprocessor.segment_sentences(article)
            return ' '.join(sentences[:self.num_sentences]) if sentences else article[:200]
    
    def summarize_batch(self, articles: List[str]) -> List[str]:

        summaries = []
        for article in articles:
            summary = self.summarize(article)
            summaries.append(summary)
        
        return summaries
