"""SHAP-based explainability for credit decisions."""

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)

class CreditExplainer:
    """Generate SHAP explanations for credit decisions."""
    
    def __init__(self, model, feature_names: List[str], scaler=None):
        self.model = model
        self.feature_names = feature_names
        self.scaler = scaler
        self.explainer = None
        self._init_explainer()
    
    def _init_explainer(self):
        """Initialize SHAP explainer."""
        try:
            if hasattr(self.model, 'get_booster'):
                # XGBoost model
                self.explainer = shap.TreeExplainer(self.model)
            else:
                # Fallback
                self.explainer = shap.Explainer(self.model)
            logger.info("SHAP explainer initialized")
        except Exception as e:
            logger.warning(f"Could not initialize SHAP explainer: {e}")
    
    def explain_prediction(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Generate explanation for a single prediction.
        
        Args:
            features: Feature values for the company
            
        Returns:
            SHAP values and explanation
        """
        if self.explainer is None:
            return {"error": "Explainer not initialized"}
        
        # Prepare feature vector
        feature_vector = []
        for feature in self.feature_names:
            value = features.get(feature, 0)
            if value is None:
                value = 0
            feature_vector.append(value)
        
        X = np.array(feature_vector).reshape(1, -1)
        
        # Scale if needed
        if self.scaler is not None:
            X = self.scaler.transform(X)
        
        # Calculate SHAP values
        shap_values = self.explainer.shap_values(X)
        
        # For probability output, shap_values might be a list
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        
        # Create explanation for each feature
        explanations = []
        for i, feature in enumerate(self.feature_names):
            shap_value = float(shap_values[0, i]) if len(shap_values.shape) > 1 else float(shap_values[i])
            
            # Determine impact direction
            if shap_value > 0:
                impact = "increases risk"
                impact_desc = "negative"
            else:
                impact = "decreases risk"
                impact_desc = "positive"
            
            explanations.append({
                "feature": feature,
                "value": features.get(feature, 0),
                "shap_value": shap_value,
                "impact": impact,
                "impact_description": impact_desc,
                "magnitude": abs(shap_value)
            })
        
        # Sort by absolute SHAP value
        explanations.sort(key=lambda x: x["magnitude"], reverse=True)
        
        # Calculate base value
        if hasattr(self.explainer, 'expected_value'):
            if isinstance(self.explainer.expected_value, list):
                base_value = float(self.explainer.expected_value[1])
            else:
                base_value = float(self.explainer.expected_value)
        else:
            base_value = 0.5
        
        # Calculate feature contributions
        positive_factors = [e for e in explanations if e["shap_value"] > 0][:5]
        negative_factors = [e for e in explanations if e["shap_value"] < 0][:5]
        
        return {
            "base_value": base_value,
            "prediction": float(self.model.predict_proba(X)[0, 1] if hasattr(self.model, 'predict_proba') 
                              else self.model.predict(X)[0]),
            "explanations": explanations,
            "top_risk_factors": positive_factors,
            "top_mitigating_factors": negative_factors,
            "summary": self._generate_summary(positive_factors, negative_factors)
        }
    
    def _generate_summary(self, positive_factors: List, negative_factors: List) -> str:
        """Generate human-readable summary of risk factors."""
        summary_parts = []
        
        if positive_factors:
            top_risk = positive_factors[0]
            summary_parts.append(
                f"Primary risk driver: {top_risk['feature']} (value: {top_risk['value']:.2f}) "
                f"increases default probability."
            )
        
        if negative_factors:
            top_mitigator = negative_factors[0]
            summary_parts.append(
                f"Key mitigating factor: {top_mitigator['feature']} (value: {top_mitigator['value']:.2f}) "
                f"reduces default probability."
            )
        
        if not summary_parts:
            return "No significant risk factors identified."
        
        return " ".join(summary_parts)
    
    def plot_shap_summary(self, feature_values: Dict[str, float], save_path: Optional[str] = None):
        """Create waterfall plot for SHAP values."""
        if self.explainer is None:
            return None
        
        # Prepare data
        feature_vector = []
        for feature in self.feature_names:
            value = feature_values.get(feature, 0)
            if value is None:
                value = 0
            feature_vector.append(value)
        
        X = np.array(feature_vector).reshape(1, -1)
        
        if self.scaler is not None:
            X = self.scaler.transform(X)
        
        # Calculate SHAP values
        shap_values = self.explainer.shap_values(X)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        
        # Create waterfall plot
        plt.figure(figsize=(10, 6))
        
        # Create DataFrame for plotting
        df_plot = pd.DataFrame({
            'feature': self.feature_names,
            'shap_value': shap_values[0] if len(shap_values.shape) > 1 else shap_values,
            'feature_value': [feature_values.get(f, 0) for f in self.feature_names]
        })
        
        df_plot = df_plot.sort_values('shap_value', ascending=True)
        df_plot = df_plot[df_plot['shap_value'].abs() > 0.01]  # Filter small values
        
        # Create horizontal bar chart
        colors = ['red' if x > 0 else 'green' for x in df_plot['shap_value']]
        plt.barh(df_plot['feature'], df_plot['shap_value'], color=colors)
        
        plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        plt.xlabel('SHAP Value (impact on model output)')
        plt.title('Feature Impact on Credit Risk')
        
        # Add value annotations
        for i, (_, row) in enumerate(df_plot.iterrows()):
            value_text = f"Value: {row['feature_value']:.2f}"
            x_pos = row['shap_value'] + (0.01 if row['shap_value'] > 0 else -0.05)
            plt.text(x_pos, i, value_text, va='center', fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
        
        return plt.gcf()