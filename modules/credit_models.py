"""XGBoost models for credit risk prediction."""

import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error
import joblib
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import pickle

logger = logging.getLogger(__name__)

class CreditRiskModels:
    """XGBoost models for probability of default and credit limit prediction."""
    
    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self.pd_model = None  # Probability of Default classifier
        self.limit_model = None  # Credit Limit regressor
        self.scaler = StandardScaler()
        self.feature_names = None
        
        # Try to load existing models
        self._load_models()
    
    def _load_models(self):
        """Load pre-trained models if they exist."""
        pd_model_path = self.models_dir / "xgboost_pd.pkl"
        limit_model_path = self.models_dir / "xgboost_limit.pkl"
        scaler_path = self.models_dir / "scaler.pkl"
        features_path = self.models_dir / "feature_names.pkl"
        
        if pd_model_path.exists():
            self.pd_model = joblib.load(pd_model_path)
            logger.info("Loaded PD model")
        
        if limit_model_path.exists():
            self.limit_model = joblib.load(limit_model_path)
            logger.info("Loaded credit limit model")
        
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
            logger.info("Loaded scaler")
        
        if features_path.exists():
            with open(features_path, 'rb') as f:
                self.feature_names = pickle.load(f)
            logger.info("Loaded feature names")
    
    def save_models(self):
        """Save trained models."""
        if self.pd_model:
            joblib.dump(self.pd_model, self.models_dir / "xgboost_pd.pkl")
        
        if self.limit_model:
            joblib.dump(self.limit_model, self.models_dir / "xgboost_limit.pkl")
        
        joblib.dump(self.scaler, self.models_dir / "scaler.pkl")
        
        if self.feature_names:
            with open(self.models_dir / "feature_names.pkl", 'wb') as f:
                pickle.dump(self.feature_names, f)
        
        logger.info("Models saved")
    
    def train_models(self, df: pd.DataFrame, target_col_pd: str = "default", 
                     target_col_limit: str = "credit_limit", test_size: float = 0.2):
        """
        Train XGBoost models for PD and credit limit.
        
        Args:
            df: DataFrame with features and targets
            target_col_pd: Column name for default indicator (0/1)
            target_col_limit: Column name for credit limit
            test_size: Test set proportion
        """
        # Prepare features (exclude target columns)
        feature_cols = [col for col in df.columns 
                       if col not in [target_col_pd, target_col_limit]]
        
        self.feature_names = feature_cols
        X = df[feature_cols].copy()
        y_pd = df[target_col_pd]
        y_limit = df[target_col_limit]
        
        # Handle missing values
        X = X.fillna(X.median())
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_pd_train, y_pd_test, y_limit_train, y_limit_test = train_test_split(
            X_scaled, y_pd, y_limit, test_size=test_size, random_state=42
        )
        
        # Train Probability of Default classifier
        logger.info("Training XGBoost PD classifier...")
        self.pd_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        self.pd_model.fit(X_train, y_pd_train)
        
        # Evaluate PD model
        y_pred = self.pd_model.predict(X_test)
        y_pred_proba = self.pd_model.predict_proba(X_test)[:, 1]
        
        pd_accuracy = accuracy_score(y_pd_test, y_pred)
        pd_auc = roc_auc_score(y_pd_test, y_pred_proba)
        
        logger.info(f"PD Model - Accuracy: {pd_accuracy:.4f}, AUC: {pd_auc:.4f}")
        
        # Train Credit Limit regressor
        logger.info("Training XGBoost credit limit regressor...")
        self.limit_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        self.limit_model.fit(X_train, y_limit_train)
        
        # Evaluate limit model
        y_pred_limit = self.limit_model.predict(X_test)
        limit_rmse = np.sqrt(mean_squared_error(y_limit_test, y_pred_limit))
        limit_mae = np.mean(np.abs(y_limit_test - y_pred_limit))
        
        logger.info(f"Limit Model - RMSE: {limit_rmse:.2f}, MAE: {limit_mae:.2f}")
        
        # Save models
        self.save_models()
        
        return {
            "pd_accuracy": pd_accuracy,
            "pd_auc": pd_auc,
            "limit_rmse": limit_rmse,
            "limit_mae": limit_mae
        }
    
    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Make predictions for a single company.
        
        Args:
            features: Dictionary of feature values
            
        Returns:
            Predictions with probability of default and recommended credit limit
        """
        if self.pd_model is None or self.limit_model is None:
            logger.warning("Models not trained. Using rule-based fallback.")
            return self._rule_based_prediction(features)
        
        # Prepare feature vector
        feature_vector = []
        
        for feature in self.feature_names:
            value = features.get(feature, 0)
            if value is None:
                value = 0
            feature_vector.append(value)
        
        # Convert to numpy array and scale
        X = np.array(feature_vector).reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        
        # Predict
        pd_proba = self.pd_model.predict_proba(X_scaled)[0, 1]
        credit_limit = self.limit_model.predict(X_scaled)[0]
        
        # Determine risk category
        if pd_proba < 0.15:
            risk_category = "Low Risk"
            interest_premium = 150  # 1.5%
        elif pd_proba < 0.30:
            risk_category = "Moderate Risk"
            interest_premium = 350  # 3.5%
        elif pd_proba < 0.50:
            risk_category = "High Risk"
            interest_premium = 600  # 6.0%
        else:
            risk_category = "Very High Risk"
            interest_premium = 1000  # 10.0%
        
        # Decision based on PD
        if pd_proba < 0.30:
            decision = "APPROVE"
        elif pd_proba < 0.50:
            decision = "APPROVE WITH CONDITIONS"
        else:
            decision = "REJECT"
        
        return {
            "probability_of_default": float(pd_proba),
            "risk_category": risk_category,
            "recommended_credit_limit": float(credit_limit),
            "interest_rate_premium_bps": interest_premium,
            "interest_rate_percent": 8.5 + (interest_premium / 100),
            "decision": decision,
            "confidence": float(1 - pd_proba) if decision != "REJECT" else float(pd_proba)
        }
    
    def _rule_based_prediction(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Fallback rule-based prediction when models aren't available."""
        # Extract key metrics
        revenue = features.get("revenue", 0)
        ebitda_margin = features.get("ebitda_margin", 0)
        debt_to_equity = features.get("debt_to_equity", 2.0)
        current_ratio = features.get("current_ratio", 1.0)
        
        # Simple scoring
        score = 50  # Base score
        
        if ebitda_margin > 0.15:
            score += 20
        elif ebitda_margin > 0.10:
            score += 10
        elif ebitda_margin < 0.05:
            score -= 20
        
        if debt_to_equity < 0.8:
            score += 20
        elif debt_to_equity < 1.5:
            score += 10
        elif debt_to_equity > 2.5:
            score -= 20
        
        if current_ratio > 1.5:
            score += 10
        elif current_ratio < 1.0:
            score -= 10
        
        # Normalize to 0-100
        score = max(0, min(100, score))
        
        # Convert to PD (inverse relationship)
        pd_proba = (100 - score) / 100
        
        # Calculate credit limit (simplified)
        credit_limit = revenue * 0.15 * (score / 50)
        
        return {
            "probability_of_default": pd_proba,
            "risk_category": "Moderate Risk" if score > 50 else "High Risk",
            "recommended_credit_limit": credit_limit,
            "interest_rate_premium_bps": 350 if score > 50 else 600,
            "interest_rate_percent": 8.5 + (3.5 if score > 50 else 6.0),
            "decision": "APPROVE" if score >= 50 else "REJECT",
            "confidence": score / 100
        }
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from XGBoost models."""
        if self.pd_model is None:
            return pd.DataFrame()
        
        # PD model importance
        pd_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance_pd': self.pd_model.feature_importances_
        }).sort_values('importance_pd', ascending=False)
        
        # Limit model importance if available
        if self.limit_model is not None:
            limit_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance_limit': self.limit_model.feature_importances_
            })
            importance = pd.merge(pd_importance, limit_importance, on='feature')
        else:
            importance = pd_importance
        
        return importance

def extract_features_from_financials(financial_data: Dict) -> Dict[str, float]:
    """Extract feature vector from financial data."""
    ratios = financial_data.get("ratios", {})
    
    features = {
        "revenue": financial_data.get("revenue", 0),
        "ebitda": financial_data.get("ebitda", 0),
        "net_profit": financial_data.get("net_profit", 0),
        "total_assets": financial_data.get("total_assets", 0),
        "total_debt": financial_data.get("total_debt", 0),
        "equity": financial_data.get("equity", 0),
        "ebitda_margin": ratios.get("ebitda_margin", 0),
        "net_margin": ratios.get("net_margin", 0),
        "debt_to_equity": ratios.get("debt_to_equity", 2.0),
        "debt_to_ebitda": ratios.get("debt_to_ebitda", 3.0),
        "current_ratio": ratios.get("current_ratio", 1.0),
        "asset_turnover": financial_data.get("revenue", 0) / max(financial_data.get("total_assets", 1), 1),
        "profitability_score": ratios.get("ebitda_margin", 0) * 100,
        "leverage_score": 1 / max(ratios.get("debt_to_equity", 2.0), 0.1),
        "liquidity_score": ratios.get("current_ratio", 1.0)
    }
    
    return features