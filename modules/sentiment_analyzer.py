"""Financial sentiment analysis using FinBERT."""

import logging
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)

class FinancialSentimentAnalyzer:
    """Analyze financial news and documents using FinBERT."""
    
    def __init__(self, model_name: str = "ProsusAI/finbert"):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self.labels = ["positive", "negative", "neutral"]
        self._load_model()
    
    def _load_model(self):
        """Load FinBERT model."""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
            logger.info(f"FinBERT model loaded on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load FinBERT: {e}")
            raise
    
    def analyze_text(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment of a single text.
        
        Returns:
            Dictionary with sentiment label and confidence scores
        """
        if len(text.strip()) < 10:
            return {"sentiment": "neutral", "confidence": 1.0, "scores": {"positive": 0.0, "negative": 0.0, "neutral": 1.0}}
        
        # Truncate if too long
        if len(text) > 512:
            text = text[:512]
        
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            scores = probs.cpu().numpy()[0]
        
        sentiment_idx = np.argmax(scores)
        sentiment = self.labels[sentiment_idx]
        confidence = float(scores[sentiment_idx])
        
        return {
            "sentiment": sentiment,
            "confidence": confidence,
            "scores": {label: float(score) for label, score in zip(self.labels, scores)}
        }
    
    def analyze_news_articles(self, articles: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        Analyze multiple news articles.
        
        Args:
            articles: List of dicts with 'title' and 'content' keys
            
        Returns:
            Aggregated sentiment analysis
        """
        if not articles:
            return {
                "overall_sentiment": "neutral",
                "confidence": 1.0,
                "article_count": 0,
                "sentiment_distribution": {"positive": 0, "negative": 0, "neutral": 0}
            }
        
        results = []
        
        for article in articles:
            # Combine title and content
            text = f"{article.get('title', '')} {article.get('content', '')}"
            result = self.analyze_text(text)
            results.append(result)
        
        # Aggregate results
        sentiment_counts = {label: 0 for label in self.labels}
        total_confidence = 0
        
        for r in results:
            sentiment_counts[r["sentiment"]] += 1
            total_confidence += r["confidence"]
        
        # Determine overall sentiment (majority voting)
        overall = max(sentiment_counts, key=sentiment_counts.get)
        
        # Calculate weighted confidence
        avg_confidence = total_confidence / len(results) if results else 0
        
        return {
            "overall_sentiment": overall,
            "confidence": avg_confidence,
            "article_count": len(articles),
            "sentiment_distribution": sentiment_counts,
            "detailed_results": results
        }
    
    def analyze_financial_statements(self, text: str) -> Dict[str, Any]:
        """
        Analyze financial statements section by section.
        """
        # Split into sections (simplified)
        sections = {
            "management_discussion": self._extract_section(text, "management discussion", "financial"),
            "financial_highlights": self._extract_section(text, "financial highlights", "balance"),
            "risk_factors": self._extract_section(text, "risk factors", "outlook"),
            "outlook": self._extract_section(text, "outlook", "forward")
        }
        
        section_sentiments = {}
        for section_name, section_text in sections.items():
            if section_text:
                section_sentiments[section_name] = self.analyze_text(section_text)
            else:
                section_sentiments[section_name] = {"sentiment": "neutral", "confidence": 1.0}
        
        # Overall sentiment from key sections
        key_sections = ["management_discussion", "outlook"]
        relevant_sentiments = [section_sentiments[s] for s in key_sections if s in section_sentiments]
        
        if relevant_sentiments:
            overall = max(set([s["sentiment"] for s in relevant_sentiments]), 
                         key=[s["sentiment"] for s in relevant_sentiments].count)
        else:
            overall = "neutral"
        
        return {
            "overall_sentiment": overall,
            "section_sentiments": section_sentiments
        }
    
    def _extract_section(self, text: str, start_marker: str, end_marker: str) -> Optional[str]:
        """Extract a section from text between markers."""
        import re
        
        # Simple extraction (can be improved)
        pattern = rf"{start_marker}.*?(?={end_marker}|$)"
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        
        if match:
            return match.group(0).strip()
        return None

def run_sentiment_analysis(text: str, model_name: str = "ProsusAI/finbert") -> Dict:
    """Compatibility function for existing code."""
    analyzer = FinancialSentimentAnalyzer(model_name)
    return analyzer.analyze_text(text)