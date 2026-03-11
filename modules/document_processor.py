"""Document processing module using LayoutLM for structured extraction."""

import logging
import torch
from pathlib import Path
from typing import Dict, Any, List, Optional
from PIL import Image
import pdfplumber
import pandas as pd
from transformers import LayoutLMForTokenClassification, LayoutLMTokenizer
import numpy as np

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Process documents using LayoutLM for structured information extraction."""
    
    def __init__(self, model_name: str = "microsoft/layoutlm-base-uncased"):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load LayoutLM model for document understanding."""
        try:
            self.tokenizer = LayoutLMTokenizer.from_pretrained(self.model_name)
            self.model = LayoutLMForTokenClassification.from_pretrained(
                self.model_name, 
                num_labels=7  # Financial entities: revenue, profit, assets, etc.
            ).to(self.device)
            self.model.eval()
            logger.info(f"LayoutLM model loaded on {self.device}")
        except Exception as e:
            logger.warning(f"Could not load LayoutLM: {e}. Using fallback extraction.")
    
    def process_pdf(self, file_path: str) -> Dict[str, Any]:
        """
        Extract structured information from PDF using LayoutLM.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Dictionary with extracted financial entities
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        logger.info(f"Processing PDF: {path.name}")
        
        # Extract text and layout information
        pages_data = self._extract_pdf_pages(str(path))
        
        # If LayoutLM is available, use it for entity extraction
        if self.model is not None:
            entities = self._extract_entities_with_layoutlm(pages_data)
        else:
            # Fallback to rule-based extraction
            entities = self._rule_based_extraction(pages_data)
        
        return {
            "file_name": path.name,
            "page_count": len(pages_data),
            "extracted_entities": entities,
            "full_text": "\n".join([p["text"] for p in pages_data])
        }
    
    def _extract_pdf_pages(self, file_path: str) -> List[Dict]:
        """Extract text and layout info from each page."""
        pages = []
        
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                # Extract text
                text = page.extract_text() or ""
                
                # Extract tables
                tables = page.extract_tables()
                table_data = []
                for table in tables:
                    if table:
                        table_data.append([[str(cell) if cell else "" for cell in row] for row in table])
                
                # Get words with bounding boxes
                words = page.extract_words()
                
                pages.append({
                    "page_num": page_num,
                    "text": text,
                    "tables": table_data,
                    "words": words[:100]  # Limit for performance
                })
        
        return pages
    
    def _extract_entities_with_layoutlm(self, pages_data: List[Dict]) -> Dict[str, Any]:
        """Use LayoutLM to extract financial entities."""
        # This would implement actual LayoutLM inference
        # For prototype, we'll use rule-based extraction
        return self._rule_based_extraction(pages_data)
    
    def _rule_based_extraction(self, pages_data: List[Dict]) -> Dict[str, Any]:
        """Rule-based extraction of financial entities."""
        entities = {
            "revenue": [],
            "ebitda": [],
            "net_profit": [],
            "total_assets": [],
            "total_liabilities": [],
            "total_debt": [],
            "equity": [],
            "operating_cash_flow": []
        }
        
        # Keywords to look for
        keywords = {
            "revenue": ["revenue", "sales", "turnover", "income"],
            "ebitda": ["ebitda", "operating profit", "operating income"],
            "net_profit": ["net profit", "net income", "profit after tax", "pat"],
            "total_assets": ["total assets", "assets"],
            "total_liabilities": ["total liabilities", "liabilities"],
            "total_debt": ["total debt", "borrowings", "debt"],
            "equity": ["equity", "shareholders equity", "net worth"],
            "operating_cash_flow": ["operating cash flow", "cash from operations", "ocf"]
        }
        
        import re
        
        for page in pages_data:
            text = page["text"]
            
            for entity, patterns in keywords.items():
                for pattern in patterns:
                    # Look for pattern like "Revenue: 100,000" or "Revenue 100,000"
                    regex = rf"{pattern}[\s:]*([\d,]+\.?\d*)\s*(million|billion|lakh|crore|mn|bn|cr|m|b)?"
                    matches = re.finditer(regex, text, re.IGNORECASE)
                    
                    for match in matches:
                        value_str = match.group(1).replace(",", "")
                        unit = (match.group(2) or "").lower()
                        
                        try:
                            value = float(value_str)
                            
                            # Convert to base units
                            if unit in ["million", "mn", "m"]:
                                value *= 1_000_000
                            elif unit in ["billion", "bn", "b"]:
                                value *= 1_000_000_000
                            elif unit in ["lakh", "lac"]:
                                value *= 100_000
                            elif unit in ["crore", "cr"]:
                                value *= 10_000_000
                            
                            entities[entity].append({
                                "value": value,
                                "context": text[max(0, match.start()-50):min(len(text), match.end()+50)],
                                "page": page["page_num"]
                            })
                        except:
                            pass
        
        # Process extracted values (take most recent/plausible)
        processed = {}
        for entity, values in entities.items():
            if values:
                # Sort by page (assuming later pages have recent data) and take latest
                values.sort(key=lambda x: x["page"], reverse=True)
                processed[entity] = values[0]["value"]
            else:
                processed[entity] = None
        
        return processed
    
    def process_csv(self, file_path: str) -> pd.DataFrame:
        """Process CSV file for structured data."""
        df = pd.read_csv(file_path)
        logger.info(f"Loaded CSV with {len(df)} rows and {len(df.columns)} columns")
        return df

def extract_text_from_pdf(file_path: str) -> str:
    """Simple PDF text extraction (compatibility with existing code)."""
    processor = DocumentProcessor()
    result = processor.process_pdf(file_path)
    return result["full_text"]