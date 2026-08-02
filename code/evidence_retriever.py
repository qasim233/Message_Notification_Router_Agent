import pandas as pd
import numpy as np
from typing import List, Tuple, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class EvidenceRetriever:
    """
    Retrieves historical message evidence for a given incoming message using TF-IDF similarity.
    """
    
    def __init__(self, history_df: pd.DataFrame, events_df: pd.DataFrame):
        """
        Initializes the EvidenceRetriever and builds the TF-IDF index.
        
        Args:
            history_df: DataFrame containing message history
            events_df: DataFrame containing message events
        """
        self.history_df = history_df.copy() if history_df is not None else pd.DataFrame()
        self.events_df = events_df.copy() if events_df is not None else pd.DataFrame()
        
        if len(self.history_df) > 0:
            # Preprocess text
            self.history_df['processed_text'] = self.history_df['message_text'].fillna('')
            
            # Build TF-IDF index
            self.vectorizer = TfidfVectorizer(
                max_features=7000,
                stop_words='english',
                ngram_range=(1, 2),
                sublinear_tf=True
            )
            
            # Fit vectorizer only on non-empty text
            valid_texts = self.history_df['processed_text'][self.history_df['processed_text'] != '']
            if len(valid_texts) > 0:
                self.vectorizer.fit(valid_texts)
                self.history_tfidf = self.vectorizer.transform(self.history_df['processed_text'])
                self.is_fitted = True
            else:
                self.is_fitted = False
        else:
            self.is_fitted = False

    def _get_val(self, ctx: Any, key: str, default: Any = None) -> Any:
        """Helper to get value from either dict or object."""
        if isinstance(ctx, dict):
            return ctx.get(key, default)
        return getattr(ctx, key, default)
            
    def find_evidence(self, ctx: Any) -> Tuple[List[str], bool]:
        """
        Finds relevant historical evidence messages for the given context.
        
        Args:
            ctx: The context of the incoming message (dict or object)
                 Expected fields: user_id, message_text, full_text, sender_user_id, 
                 group_id, business_id, conversation_type, media_type
                 
        Returns:
            Tuple containing:
            - List of top evidence message_ids (or ['none'])
            - Boolean indicating if strong evidence was found (similarity > 0.40)
        """
        if not self.is_fitted or len(self.history_df) == 0:
            return ['none'], False
            
        user_id = self._get_val(ctx, 'user_id')
        
        # Try full_text first, fallback to message_text
        query_text = self._get_val(ctx, 'full_text')
        if pd.isna(query_text) or query_text == '':
            query_text = self._get_val(ctx, 'message_text', '')
            
        if pd.isna(query_text) or query_text == '':
            media_type = self._get_val(ctx, 'media_type', 'none')
            if media_type == 'image':
                query_text = 'image message'
            elif media_type == 'voice':
                query_text = 'voice message'
            else:
                return ['none'], False
                
        # Get query vector
        query_vec = self.vectorizer.transform([query_text])
        
        # Compute similarities
        similarities = cosine_similarity(query_vec, self.history_tfidf).flatten()
        
        # Filter indices where similarity > 0
        candidate_indices = np.where(similarities > 0.0)[0]
        
        if len(candidate_indices) == 0:
            return ['none'], False
            
        # Extract candidates
        candidates = self.history_df.iloc[candidate_indices].copy()
        candidates['raw_similarity'] = similarities[candidate_indices]
        
        # Prioritize by user, sender, group, business
        sender_id = self._get_val(ctx, 'sender_user_id')
        group_id = self._get_val(ctx, 'group_id')
        business_id = self._get_val(ctx, 'business_id')
        
        # Calculate boost
        boosts = np.ones(len(candidates))
        
        if sender_id and not pd.isna(sender_id):
            boosts[candidates['sender_user_id'] == sender_id] = 1.5
        if group_id and not pd.isna(group_id):
            group_mask = candidates['group_id'] == group_id
            boosts[group_mask] = np.maximum(boosts[group_mask], 1.3)
        if business_id and not pd.isna(business_id):
            biz_mask = candidates['business_id'] == business_id
            boosts[biz_mask] = np.maximum(boosts[biz_mask], 1.2)
            
        # Apply boost
        candidates['boosted_similarity'] = candidates['raw_similarity'] * boosts
        
        # Filter candidates for the current user first, unless no matches
        if user_id and not pd.isna(user_id):
            user_candidates = candidates[candidates['user_id'] == user_id]
            if len(user_candidates) > 0:
                candidates = user_candidates
                
        # Filter by threshold > 0.15
        valid_candidates = candidates[candidates['boosted_similarity'] > 0.15]
        
        if len(valid_candidates) == 0:
            return ['none'], False
            
        # Sort by boosted similarity desc
        valid_candidates = valid_candidates.sort_values(by='boosted_similarity', ascending=False)
        
        # Get top 3
        top_3 = valid_candidates.head(3)
        evidence_ids = top_3['message_id'].tolist()
        
        # Check strong evidence > 0.40
        has_strong = float(top_3.iloc[0]['boosted_similarity']) > 0.40
        
        return evidence_ids, has_strong
