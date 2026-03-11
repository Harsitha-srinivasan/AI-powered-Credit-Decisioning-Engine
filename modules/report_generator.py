"""LLM-based Credit Appraisal Memo generation using Ollama."""

import logging
import json
from datetime import datetime
from typing import Dict, Any, Optional
import ollama
from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import markdown
from pathlib import Path

logger = logging.getLogger(__name__)

class CAMGenerator:
    """Generate Comprehensive Credit Appraisal Memos using LLM."""
    
    def __init__(self, model_name: str = "llama2", base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url
        self.llm = None
        self._init_llm()
    
    def _init_llm(self):
        """Initialize Ollama LLM."""
        try:
            self.llm = OllamaLLM(
                model=self.model_name,
                base_url=self.base_url,
                temperature=0.3,
                num_predict=2048
            )
            logger.info(f"LLM initialized with model: {self.model_name}")
        except Exception as e:
            logger.warning(f"Could not initialize Ollama: {e}. Using template-based generation.")
    
    def generate_cam(self, 
                     company_name: str,
                     financial_data: Dict[str, Any],
                     research_data: Dict[str, Any],
                     risk_result: Dict[str, Any],
                     sentiment_analysis: Optional[Dict] = None,
                     shap_explanation: Optional[Dict] = None,
                     structured_data: Optional[Dict] = None) -> str:
        """
        Generate comprehensive CAM report.
        
        Args:
            company_name: Name of the company
            financial_data: Extracted financial metrics
            research_data: Web research results
            risk_result: Credit risk predictions
            sentiment_analysis: FinBERT sentiment results
            shap_explanation: SHAP explanation data
            structured_data: Structured data analysis
            
        Returns:
            Markdown formatted CAM report
        """
        if self.llm:
            return self._generate_with_llm(
                company_name, financial_data, research_data, 
                risk_result, sentiment_analysis, shap_explanation, structured_data
            )
        else:
            return self._generate_template(
                company_name, financial_data, research_data, 
                risk_result, sentiment_analysis, shap_explanation, structured_data
            )
    
    def _generate_with_llm(self, *args) -> str:
        """Generate CAM using LLM."""
        (company_name, financial_data, research_data, 
         risk_result, sentiment_analysis, shap_explanation, structured_data) = args
        
        # Prepare context
        financial_summary = self._format_financials(financial_data)
        research_summary = research_data.get("llm_summary", "No research data available")
        
        # Extract key metrics
        pd = risk_result.get("probability_of_default", 0)
        risk_category = risk_result.get("risk_category", "Unknown")
        decision = risk_result.get("decision", "PENDING")
        credit_limit = risk_result.get("recommended_credit_limit", 0)
        interest_rate = risk_result.get("interest_rate_percent", 8.5)
        
        # Sentiment analysis
        sentiment = "neutral"
        if sentiment_analysis:
            sentiment = sentiment_analysis.get("overall_sentiment", "neutral")
        
        # SHAP explanations
        risk_factors = []
        mitigating_factors = []
        if shap_explanation:
            risk_factors = [f"{f['feature']} ({f['value']:.2f})" 
                           for f in shap_explanation.get("top_risk_factors", [])[:3]]
            mitigating_factors = [f"{f['feature']} ({f['value']:.2f})" 
                                 for f in shap_explanation.get("top_mitigating_factors", [])[:3]]
        
        # Create prompt
        prompt_template = """
        You are a senior credit analyst. Generate a comprehensive Credit Appraisal Memo (CAM) for {company_name}.
        
        COMPANY INFORMATION:
        - Name: {company_name}
        - Analysis Date: {date}
        
        FINANCIAL SUMMARY:
        {financial_summary}
        
        MARKET SENTIMENT:
        Overall sentiment: {sentiment}
        Research summary: {research_summary}
        
        CREDIT RISK ASSESSMENT:
        - Probability of Default: {pd:.2%}
        - Risk Category: {risk_category}
        - Recommended Credit Limit: ${credit_limit:,.2f}
        - Interest Rate: {interest_rate:.2f}%
        - Final Decision: {decision}
        
        KEY RISK FACTORS:
        {risk_factors}
        
        KEY MITIGATING FACTORS:
        {mitigating_factors}
        
        Generate a professional CAM report with the following sections:
        1. Executive Summary
        2. Company Overview
        3. Financial Health Analysis
        4. Industry Outlook & Market Sentiment
        5. Risk Analysis (with key drivers)
        6. Probability of Default Assessment
        7. Recommended Credit Facility
        8. Covenants & Conditions
        9. Final Recommendation
        
        Format the report in markdown with clear headings and bullet points where appropriate.
        Be specific with numbers and provide rationale for the credit decision.
        """
        
        prompt = PromptTemplate(
            input_variables=["company_name", "date", "financial_summary", "sentiment", 
                           "research_summary", "pd", "risk_category", "credit_limit", 
                           "interest_rate", "decision", "risk_factors", "mitigating_factors"],
            template=prompt_template
        )
        
        chain = LLMChain(llm=self.llm, prompt=prompt)
        
        response = chain.run(
            company_name=company_name,
            date=datetime.now().strftime("%Y-%m-%d"),
            financial_summary=financial_summary,
            sentiment=sentiment,
            research_summary=research_summary,
            pd=pd,
            risk_category=risk_category,
            credit_limit=credit_limit,
            interest_rate=interest_rate,
            decision=decision,
            risk_factors="\n".join([f"- {f}" for f in risk_factors]) if risk_factors else "- None identified",
            mitigating_factors="\n".join([f"- {f}" for f in mitigating_factors]) if mitigating_factors else "- None identified"
        )
        
        return response
    
    def _generate_template(self, *args) -> str:
        """Generate template-based CAM when LLM is unavailable."""
        (company_name, financial_data, research_data, 
         risk_result, sentiment_analysis, shap_explanation, structured_data) = args
        
        pd = risk_result.get("probability_of_default", 0)
        decision = risk_result.get("decision", "PENDING")
        credit_limit = risk_result.get("recommended_credit_limit", 0)
        interest_rate = risk_result.get("interest_rate_percent", 8.5)
        
        # Format financials
        ratios = financial_data.get("ratios", {})
        
        md = f"""
# Credit Appraisal Memo: {company_name}
**Date:** {datetime.now().strftime("%Y-%m-%d")}
**Confidential**

## 1. Executive Summary
Based on comprehensive analysis of financial statements, market research, and risk assessment, 
the credit committee recommends **{decision}** for {company_name}.

- **Probability of Default:** {pd:.2%}
- **Recommended Credit Limit:** ${credit_limit:,.2f}
- **Interest Rate:** {interest_rate:.2f}%
- **Risk Category:** {risk_result.get('risk_category', 'N/A')}

## 2. Company Overview
{company_name} operates in the {research_data.get('industry', 'General')} industry.
Sentiment analysis indicates {sentiment_analysis.get('overall_sentiment', 'neutral')} market perception.

## 3. Financial Health Analysis

### Key Metrics:
- **Revenue:** ${financial_data.get('revenue', 0):,.2f}
- **EBITDA:** ${financial_data.get('ebitda', 0):,.2f}
- **Net Profit:** ${financial_data.get('net_profit', 0):,.2f}
- **Total Assets:** ${financial_data.get('total_assets', 0):,.2f}
- **Total Debt:** ${financial_data.get('total_debt', 0):,.2f}
- **Equity:** ${financial_data.get('equity', 0):,.2f}

### Key Ratios:
- **EBITDA Margin:** {ratios.get('ebitda_margin', 0):.2%}
- **Net Margin:** {ratios.get('net_margin', 0):.2%}
- **Debt-to-Equity:** {ratios.get('debt_to_equity', 0):.2f}
- **Current Ratio:** {ratios.get('current_ratio', 0):.2f}

## 4. Industry Outlook & Market Sentiment
{research_data.get('llm_summary', 'No research data available.')}

## 5. Risk Analysis
"""
        # Add SHAP explanations if available
        if shap_explanation:
            md += "\n### Key Risk Factors:\n"
            for factor in shap_explanation.get('top_risk_factors', []):
                md += f"- **{factor['feature']}** (value: {factor['value']:.2f}): {factor['impact']}\n"
            
            md += "\n### Key Mitigating Factors:\n"
            for factor in shap_explanation.get('top_mitigating_factors', []):
                md += f"- **{factor['feature']}** (value: {factor['value']:.2f}): {factor['impact']}\n"
        
        md += f"""
## 6. Probability of Default Assessment
The XGBoost model predicts a {pd:.2%} probability of default over the next 12 months, 
placing the company in the **{risk_result.get('risk_category', 'N/A')}** category.

## 7. Recommended Credit Facility
- **Facility Type:** Working Capital Term Loan
- **Recommended Limit:** ${credit_limit:,.2f}
- **Tenor:** 12 months
- **Interest Rate:** Base Rate ({interest_rate:.2f}%)

## 8. Covenants & Conditions
Based on the risk assessment, the following covenants are recommended:

- **Financial Covenants:**
  - Maintain Debt-to-Equity < {max(2.0, ratios.get('debt_to_equity', 2.0) * 1.2):.2f}
  - Maintain Current Ratio > {min(1.2, ratios.get('current_ratio', 1.0) * 0.8):.2f}
  - Minimum EBITDA Margin: {max(0.05, ratios.get('ebitda_margin', 0.1) * 0.7):.2%}

- **Reporting Covenants:**
  - Quarterly financial statements within 45 days
  - Annual audited financials within 90 days of year-end
  - Immediate notification of any material adverse changes

## 9. Final Recommendation
**{decision}** - {self._get_recommendation_text(decision, pd)}

---
*This report was generated by the AI-Powered Credit Decisioning Engine. 
The analysis combines XGBoost machine learning models with financial sentiment analysis 
and expert knowledge for comprehensive credit assessment.*
"""
        return md
    
    def _format_financials(self, financial_data: Dict) -> str:
        """Format financial data for LLM context."""
        ratios = financial_data.get("ratios", {})
        
        lines = [
            f"Revenue: ${financial_data.get('revenue', 0):,.2f}",
            f"EBITDA: ${financial_data.get('ebitda', 0):,.2f}",
            f"Net Profit: ${financial_data.get('net_profit', 0):,.2f}",
            f"Total Assets: ${financial_data.get('total_assets', 0):,.2f}",
            f"Total Debt: ${financial_data.get('total_debt', 0):,.2f}",
            f"Equity: ${financial_data.get('equity', 0):,.2f}",
            f"EBITDA Margin: {ratios.get('ebitda_margin', 0):.2%}",
            f"Debt-to-Equity: {ratios.get('debt_to_equity', 0):.2f}",
            f"Current Ratio: {ratios.get('current_ratio', 0):.2f}"
        ]
        
        return "\n".join(lines)
    
    def _get_recommendation_text(self, decision: str, pd: float) -> str:
        """Get recommendation explanation text."""
        if decision == "APPROVE":
            return "The company demonstrates strong financial health and low credit risk."
        elif decision == "APPROVE WITH CONDITIONS":
            return "The company shows moderate risk; approval subject to enhanced covenants and monitoring."
        else:
            return f"The company exhibits high credit risk (PD: {pd:.2%}) and does not meet minimum underwriting standards."

def generate_cam_report(company_name: str, financial_data: Dict, research_data: Dict, 
                       risk_result: Dict, output_path: str, fmt: str = "pdf"):
    """Generate and save CAM report."""
    generator = CAMGenerator()
    
    # Generate markdown
    md_content = generator.generate_cam(
        company_name=company_name,
        financial_data=financial_data,
        research_data=research_data,
        risk_result=risk_result
    )
    
    # Save based on format
    path = Path(output_path)
    
    if fmt == "md":
        with open(path, 'w') as f:
            f.write(md_content)
    
    elif fmt == "pdf":
        # Convert markdown to PDF (simplified - would use weasyprint in production)
        html = markdown.markdown(md_content)
        
        # Simple HTML with styling
        full_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>Credit Appraisal Memo</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1 {{ color: #0d948c; }}
                h2 {{ color: #0d948c; margin-top: 30px; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .footer {{ margin-top: 50px; font-size: 0.8em; color: #666; }}
            </style>
        </head>
        <body>
            {html}
            <div class="footer">Generated by AI Credit Decisioning Engine</div>
        </body>
        </html>
        """
        
        with open(path.with_suffix('.html'), 'w') as f:
            f.write(full_html)
        
        logger.info(f"HTML report saved to {path.with_suffix('.html')}")
    
    elif fmt == "docx":
        # Would use python-docx in production
        with open(path.with_suffix('.txt'), 'w') as f:
            f.write(md_content)
        logger.info(f"Text report saved to {path.with_suffix('.txt')}")
    
    logger.info(f"Report generated for {company_name}")