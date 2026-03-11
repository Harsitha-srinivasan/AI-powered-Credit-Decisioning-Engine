"""
AI-Powered Credit Decisioning Engine
Streamlit Frontend for Comprehensive Credit Appraisal Memo Generation
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import tempfile
import os
import sys
import logging
from pathlib import Path
from datetime import datetime
import json
import time

# Add modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import modules
from modules.document_processor import DocumentProcessor, extract_text_from_pdf
from modules.financial_extractor import extract_financial_data
from modules.sentiment_analyzer import FinancialSentimentAnalyzer
from modules.credit_models import CreditRiskModels, extract_features_from_financials
from modules.explainability import CreditExplainer
from modules.report_generator import CAMGenerator
from modules import utils
from config import MODELS_DIR, UPLOAD_DIR, OUTPUTS_DIR

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="AI Credit Decisioning Engine",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #0d948c;
        font-weight: 700;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #0d948c;
        font-weight: 600;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #f0fdfa;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .approve-badge {
        background-color: #10b981;
        color: white;
        padding: 10px 20px;
        border-radius: 5px;
        font-weight: 600;
        text-align: center;
    }
    .reject-badge {
        background-color: #ef4444;
        color: white;
        padding: 10px 20px;
        border-radius: 5px;
        font-weight: 600;
        text-align: center;
    }
    .conditional-badge {
        background-color: #f59e0b;
        color: white;
        padding: 10px 20px;
        border-radius: 5px;
        font-weight: 600;
        text-align: center;
    }
    .stButton>button {
        background-color: #0d948c;
        color: white;
        font-weight: 600;
    }
    .stButton>button:hover {
        background-color: #0f766e;
    }
    .report-section {
        border-left: 4px solid #0d948c;
        padding-left: 20px;
        margin: 20px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'job_id' not in st.session_state:
    st.session_state.job_id = None
if 'financial_data' not in st.session_state:
    st.session_state.financial_data = None
if 'research_data' not in st.session_state:
    st.session_state.research_data = None
if 'risk_result' not in st.session_state:
    st.session_state.risk_result = None
if 'sentiment_analysis' not in st.session_state:
    st.session_state.sentiment_analysis = None
if 'shap_explanation' not in st.session_state:
    st.session_state.shap_explanation = None
if 'cam_report' not in st.session_state:
    st.session_state.cam_report = None
if 'structured_data' not in st.session_state:
    st.session_state.structured_data = None
if 'processing_complete' not in st.session_state:
    st.session_state.processing_complete = False

# Initialize models
@st.cache_resource
def init_models():
    """Initialize all ML models."""
    try:
        # Credit risk models
        credit_models = CreditRiskModels(MODELS_DIR)
        
        # Document processor
        doc_processor = DocumentProcessor()
        
        # Sentiment analyzer
        sentiment_analyzer = FinancialSentimentAnalyzer()
        
        # CAM generator
        cam_generator = CAMGenerator()
        
        return {
            'credit_models': credit_models,
            'doc_processor': doc_processor,
            'sentiment_analyzer': sentiment_analyzer,
            'cam_generator': cam_generator
        }
    except Exception as e:
        st.error(f"Error initializing models: {e}")
        return None

models = init_models()

# Sidebar
with st.sidebar:
    st.image("https://via.placeholder.com/300x100/0d948c/ffffff?text=AI+Credit+Engine", use_column_width=True)
    st.markdown("## Navigation")
    
    page = st.radio(
        "Go to",
        ["📤 Upload & Analyze", "📊 Risk Dashboard", "📝 CAM Report", "ℹ️ About"]
    )
    
    st.markdown("---")
    st.markdown("### Analysis Status")
    
    if st.session_state.processing_complete:
        st.success("✅ Analysis Complete")
    elif st.session_state.financial_data:
        st.warning("⏳ Processing in progress...")
    else:
        st.info("⏸️ No data loaded")
    
    st.markdown("---")
    st.markdown("### Sample Data")
    if st.button("Load Sample Company"):
        sample = utils.load_sample_data()
        st.session_state.financial_data = sample['financial_data']
        st.session_state.research_data = sample['research_data']
        
        # Extract features and predict
        features = extract_features_from_financials(sample['financial_data'])
        risk_result = models['credit_models'].predict(features)
        st.session_state.risk_result = risk_result
        st.session_state.processing_complete = True
        st.rerun()

# Main content
if page == "📤 Upload & Analyze":
    st.markdown('<div class="main-header">📤 Document Upload & Analysis</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="sub-header">Company Information</div>', unsafe_allow_html=True)
        
        company_name = st.text_input("Company Name *", value=st.session_state.get('company_name', ''))
        industry = st.selectbox("Industry", 
                               ["Technology", "Manufacturing", "Retail", "Healthcare", "Financial Services", "Energy", "Other"])
        country = st.selectbox("Country", ["USA", "India", "UK", "Canada", "Australia", "Germany", "Other"])
        
        st.markdown("### Additional Notes")
        qualitative_notes = st.text_area("Qualitative observations about management, operations, etc.", height=100)
    
    with col2:
        st.markdown('<div class="sub-header">Document Upload</div>', unsafe_allow_html=True)
        
        st.markdown("**Financial Statements (PDF)**")
        pdf_files = st.file_uploader(
            "Upload annual reports, financial statements", 
            type=['pdf'], 
            accept_multiple_files=True,
            key="pdf_upload"
        )
        
        st.markdown("**Structured Data (CSV)**")
        csv_file = st.file_uploader(
            "Upload GST returns, bank statements, or transaction data", 
            type=['csv'],
            key="csv_upload"
        )
        
        st.markdown("**News Articles (Optional)**")
        news_text = st.text_area("Paste news articles or press releases about the company", height=100)
    
    # Process button
    if st.button("🚀 Start Analysis", type="primary", use_container_width=True):
        if not company_name:
            st.error("Please enter company name")
        elif not pdf_files and not csv_file:
            st.warning("Please upload at least one document")
        else:
            with st.spinner("Processing documents and running analysis..."):
                # Create progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    # Step 1: Process PDFs
                    status_text.text("Step 1/5: Extracting financial data from PDFs...")
                    progress_bar.progress(10)
                    
                    all_financial_data = []
                    
                    if pdf_files:
                        for pdf in pdf_files:
                            # Save uploaded file temporarily
                            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
                                tmp.write(pdf.getvalue())
                                tmp_path = tmp.name
                            
                            # Extract text and financials
                            raw_text = extract_text_from_pdf(tmp_path)
                            financials = extract_financial_data(raw_text, company_name)
                            all_financial_data.append(financials)
                            
                            # Clean up
                            os.unlink(tmp_path)
                    
                    # Combine multiple PDFs (take most recent/largest)
                    if all_financial_data:
                        st.session_state.financial_data = all_financial_data[0]
                    
                    # Step 2: Process CSV
                    status_text.text("Step 2/5: Analyzing structured data...")
                    progress_bar.progress(30)
                    
                    if csv_file:
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as tmp:
                            tmp.write(csv_file.getvalue())
                            csv_path = tmp.name
                        
                        # Process CSV
                        df = pd.read_csv(csv_path)
                        st.session_state.structured_data = {
                            "shape": df.shape,
                            "columns": list(df.columns),
                            "preview": df.head(5).to_dict()
                        }
                        
                        os.unlink(csv_path)
                    
                    # Step 3: Sentiment analysis
                    status_text.text("Step 3/5: Analyzing sentiment with FinBERT...")
                    progress_bar.progress(50)
                    
                    if news_text:
                        sentiment = models['sentiment_analyzer'].analyze_text(news_text)
                    else:
                        # Use research data for sentiment
                        sentiment = {
                            "overall_sentiment": "neutral",
                            "confidence": 0.8,
                            "scores": {"positive": 0.3, "negative": 0.2, "neutral": 0.5}
                        }
                    
                    st.session_state.sentiment_analysis = sentiment
                    
                    # Step 4: Credit risk prediction
                    status_text.text("Step 4/5: Running XGBoost credit models...")
                    progress_bar.progress(70)
                    
                    features = extract_features_from_financials(st.session_state.financial_data)
                    risk_result = models['credit_models'].predict(features)
                    st.session_state.risk_result = risk_result
                    
                    # Step 5: SHAP explanation
                    status_text.text("Step 5/5: Generating explainability insights...")
                    progress_bar.progress(90)
                    
                    if models['credit_models'].pd_model is not None:
                        explainer = CreditExplainer(
                            models['credit_models'].pd_model,
                            models['credit_models'].feature_names,
                            models['credit_models'].scaler
                        )
                        shap_explanation = explainer.explain_prediction(features)
                        st.session_state.shap_explanation = shap_explanation
                    
                    # Research data (mock)
                    st.session_state.research_data = {
                        "llm_summary": f"{company_name} operates in the {industry} sector. Recent market analysis indicates moderate growth prospects with some regulatory considerations."
                    }
                    
                    # Complete
                    progress_bar.progress(100)
                    status_text.text("Analysis complete!")
                    time.sleep(1)
                    
                    st.session_state.processing_complete = True
                    st.session_state.company_name = company_name
                    st.session_state.industry = industry
                    
                    st.success("✅ Analysis completed successfully!")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error during analysis: {str(e)}")
                    logger.error(f"Analysis error: {e}", exc_info=True)

elif page == "📊 Risk Dashboard":
    st.markdown('<div class="main-header">📊 Credit Risk Dashboard</div>', unsafe_allow_html=True)
    
    if not st.session_state.processing_complete:
        st.warning("Please upload and analyze documents first")
        st.stop()
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    risk_result = st.session_state.risk_result
    financial_data = st.session_state.financial_data
    sentiment = st.session_state.sentiment_analysis
    
    with col1:
        pd_value = risk_result.get('probability_of_default', 0) * 100
        st.metric("Probability of Default", f"{pd_value:.1f}%", 
                 delta=None, delta_color="inverse")
    
    with col2:
        limit = risk_result.get('recommended_credit_limit', 0)
        st.metric("Recommended Limit", f"${limit:,.0f}")
    
    with col3:
        rate = risk_result.get('interest_rate_percent', 0)
        st.metric("Interest Rate", f"{rate:.2f}%")
    
    with col4:
        decision = risk_result.get('decision', 'PENDING')
        if decision == "APPROVE":
            st.markdown('<div class="approve-badge">APPROVE</div>', unsafe_allow_html=True)
        elif decision == "APPROVE WITH CONDITIONS":
            st.markdown('<div class="conditional-badge">CONDITIONAL</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="reject-badge">REJECT</div>', unsafe_allow_html=True)
    
    # Risk gauge
    st.markdown('<div class="sub-header">Risk Assessment</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Create gauge chart
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = pd_value,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Risk Score"},
            delta = {'reference': 15},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "#0d948c"},
                'steps': [
                    {'range': [0, 15], 'color': "lightgreen"},
                    {'range': [15, 30], 'color': "yellow"},
                    {'range': [30, 100], 'color': "salmon"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 30
                }
            }
        ))
        
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Sentiment pie chart
        if sentiment and 'scores' in sentiment:
            scores = sentiment['scores']
            fig = go.Figure(data=[go.Pie(
                labels=list(scores.keys()),
                values=list(scores.values()),
                hole=.3,
                marker_colors=['#10b981', '#ef4444', '#f59e0b']
            )])
            fig.update_layout(title="Sentiment Analysis", height=300)
            st.plotly_chart(fig, use_container_width=True)
    
    # Financial ratios
    st.markdown('<div class="sub-header">Financial Ratios</div>', unsafe_allow_html=True)
    
    ratios = financial_data.get('ratios', {})
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("EBITDA Margin", f"{ratios.get('ebitda_margin', 0):.1%}")
    with col2:
        st.metric("Net Margin", f"{ratios.get('net_margin', 0):.1%}")
    with col3:
        st.metric("Debt/Equity", f"{ratios.get('debt_to_equity', 0):.2f}")
    with col4:
        st.metric("Current Ratio", f"{ratios.get('current_ratio', 0):.2f}")
    
    # SHAP explanations
    if st.session_state.shap_explanation:
        st.markdown('<div class="sub-header">Key Risk Drivers (SHAP Analysis)</div>', unsafe_allow_html=True)
        
        shap_data = st.session_state.shap_explanation
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Top Risk Factors**")
            for factor in shap_data.get('top_risk_factors', [])[:5]:
                st.markdown(f"⚠️ **{factor['feature']}**: {factor['value']:.2f} (increases risk)")
        
        with col2:
            st.markdown("**Top Mitigating Factors**")
            for factor in shap_data.get('top_mitigating_factors', [])[:5]:
                st.markdown(f"✅ **{factor['feature']}**: {factor['value']:.2f} (decreases risk)")
        
        # Create SHAP waterfall chart
        explanations = shap_data.get('explanations', [])[:10]
        
        if explanations:
            df_shap = pd.DataFrame(explanations)
            df_shap = df_shap.sort_values('shap_value', ascending=True)
            
            fig = go.Figure(go.Bar(
                x=df_shap['shap_value'],
                y=df_shap['feature'],
                orientation='h',
                marker_color=['red' if x > 0 else 'green' for x in df_shap['shap_value']]
            ))
            
            fig.update_layout(
                title="Feature Impact on Credit Risk",
                xaxis_title="SHAP Value (impact on probability of default)",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)

elif page == "📝 CAM Report":
    st.markdown('<div class="main-header">📝 Credit Appraisal Memo</div>', unsafe_allow_html=True)
    
    if not st.session_state.processing_complete:
        st.warning("Please upload and analyze documents first")
        st.stop()
    
    # Generate CAM report if not already generated
    if st.session_state.cam_report is None:
        with st.spinner("Generating CAM report using LLM..."):
            generator = models['cam_generator']
            cam = generator.generate_cam(
                company_name=st.session_state.get('company_name', 'Company'),
                financial_data=st.session_state.financial_data,
                research_data=st.session_state.research_data,
                risk_result=st.session_state.risk_result,
                sentiment_analysis=st.session_state.sentiment_analysis,
                shap_explanation=st.session_state.shap_explanation,
                structured_data=st.session_state.structured_data
            )
            st.session_state.cam_report = cam
    
    # Export options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📄 Export as PDF", use_container_width=True):
            # Generate PDF (simplified - would use report generator)
            output_path = OUTPUTS_DIR / f"cam_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            from modules.report_generator import generate_cam_report
            generate_cam_report(
                st.session_state.get('company_name', 'Company'),
                st.session_state.financial_data,
                st.session_state.research_data,
                st.session_state.risk_result,
                str(output_path),
                'pdf'
            )
            st.success(f"Report saved to {output_path}")
    
    with col2:
        if st.button("📝 Export as Markdown", use_container_width=True):
            output_path = OUTPUTS_DIR / f"cam_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            with open(output_path, 'w') as f:
                f.write(st.session_state.cam_report)
            st.success(f"Report saved to {output_path}")
    
    with col3:
        if st.button("📋 Copy to Clipboard", use_container_width=True):
            st.code(st.session_state.cam_report, language="markdown")
    
    # Display CAM report
    st.markdown("---")
    st.markdown(st.session_state.cam_report, unsafe_allow_html=True)

else:  # About page
    st.markdown('<div class="main-header">ℹ️ About the AI Credit Decisioning Engine</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ## Overview
    This AI-powered system automates the credit appraisal process for corporate loan applications, 
    combining advanced machine learning with explainable AI to generate comprehensive Credit Appraisal Memos (CAM).
    
    ## Technology Stack
    - **Frontend**: Streamlit
    - **ML Models**: XGBoost (Classification & Regression)
    - **NLP**: FinBERT for sentiment analysis
    - **Document Processing**: LayoutLM for structured extraction
    - **Explainability**: SHAP for model interpretability
    - **Report Generation**: LLaMA/DeepSeek via Ollama
    
    ## Key Features
    
    ### 1. Multi-Format Document Processing
    - PDF parsing with LayoutLM for financial statement extraction
    - CSV processing for GST returns and bank statements
    - Automated financial ratio calculation
    
    ### 2. Intelligent Risk Assessment
    - XGBoost classifier for Probability of Default (PD)
    - XGBoost regressor for credit limit recommendation
    - Risk-based interest rate determination
    
    ### 3. Sentiment Analysis
    - FinBERT-powered news and document analysis
    - Market sentiment evaluation
    - Risk signal detection
    
    ### 4. Explainable AI
    - SHAP-based feature importance
    - Transparent decision factors
    - Visual risk driver identification
    
    ### 5. Automated CAM Generation
    - LLM-powered report generation (LLaMA/DeepSeek)
    - Comprehensive 9-section format
    - Professional PDF export
    
    ## Workflow
    1. **Upload** financial documents and news
    2. **Extract** structured data using LayoutLM
    3. **Analyze** sentiment with FinBERT
    4. **Predict** PD and credit limit with XGBoost
    5. **Explain** decisions with SHAP
    6. **Generate** comprehensive CAM report
    
    ## Version
    - **Current Version**: 2.0.0
    - **Last Updated**: March 2024
    """)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "AI-Powered Credit Decisioning Engine | © 2024 | v2.0.0"
    "</div>", 
    unsafe_allow_html=True
)