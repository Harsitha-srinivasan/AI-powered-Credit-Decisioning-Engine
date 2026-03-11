"""Utility functions for the Credit Decisioning Engine."""

import json
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from datetime import datetime
import hashlib

logger = logging.getLogger(__name__)

def calculate_ratios(financial_data: Dict[str, Any]) -> Dict[str, float]:
    """Calculate financial ratios from raw data."""
    
    def safe_div(n, d):
        return round(n / d, 4) if d and n and d != 0 else None
    
    rev = financial_data.get("revenue")
    ebitda = financial_data.get("ebitda")
    pat = financial_data.get("net_profit")
    debt = financial_data.get("total_debt")
    equity = financial_data.get("equity")
    assets = financial_data.get("total_assets")
    liabilities = financial_data.get("total_liabilities")
    
    ratios = {}
    ratios["ebitda_margin"] = safe_div(ebitda, rev)
    ratios["net_margin"] = safe_div(pat, rev)
    ratios["debt_to_equity"] = safe_div(debt, equity)
    ratios["debt_to_assets"] = safe_div(debt, assets)
    ratios["debt_to_ebitda"] = safe_div(debt, ebitda)
    ratios["current_ratio"] = safe_div(assets, liabilities) if assets and liabilities else None
    ratios["return_on_assets"] = safe_div(pat, assets)
    ratios["return_on_equity"] = safe_div(pat, equity)
    ratios["asset_turnover"] = safe_div(rev, assets)
    
    # Clean None values
    return {k: v for k, v in ratios.items() if v is not None}

def validate_financial_data(data: Dict[str, Any]) -> List[str]:
    """Validate financial data and return list of issues."""
    issues = []
    
    required_fields = ["revenue", "ebitda", "total_assets", "total_debt", "equity"]
    
    for field in required_fields:
        if field not in data or data[field] is None:
            issues.append(f"Missing {field}")
        elif data[field] < 0:
            issues.append(f"Negative {field}")
    
    # Check for logical consistency
    if data.get("total_debt", 0) > data.get("total_assets", 0) * 2:
        issues.append("Debt significantly exceeds assets")
    
    if data.get("ebitda", 0) > data.get("revenue", 0):
        issues.append("EBITDA exceeds revenue (possible data error)")
    
    return issues

def format_currency(value: float, currency: str = "USD") -> str:
    """Format value as currency."""
    if value is None:
        return "N/A"
    
    if value >= 1e9:
        return f"{currency} {value/1e9:.2f} B"
    elif value >= 1e6:
        return f"{currency} {value/1e6:.2f} M"
    elif value >= 1e3:
        return f"{currency} {value/1e3:.2f} K"
    else:
        return f"{currency} {value:.2f}"

def generate_job_id(prefix: str = "JOB") -> str:
    """Generate unique job ID."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    random_hash = hashlib.md5(str(np.random.random()).encode()).hexdigest()[:6]
    return f"{prefix}_{timestamp}_{random_hash}"

def load_sample_data() -> Dict[str, Any]:
    """Load sample data for testing."""
    return {
        "company_name": "Sample Corp",
        "financial_data": {
            "currency": "USD",
            "period": "FY2023",
            "revenue": 52400000.0,
            "ebitda": 7850000.0,
            "net_profit": 4200000.0,
            "total_assets": 45000000.0,
            "total_liabilities": 22000000.0,
            "total_debt": 12500000.0,
            "equity": 23000000.0,
            "operating_cash_flow": 6100000.0,
            "ratios": {
                "ebitda_margin": 0.15,
                "net_margin": 0.08,
                "debt_to_equity": 0.54,
                "current_ratio": 2.05
            }
        },
        "research_data": {
            "llm_summary": "Sample Corp operates in the technology sector with stable growth prospects. Recent news indicates expansion plans and positive industry tailwinds."
        }
    }

def extract_text_from_pdf(file_path: str) -> str:
    """Simple PDF text extraction (placeholder)."""
    import pdfplumber
    
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    
    return text