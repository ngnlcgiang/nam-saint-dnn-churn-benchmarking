import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings('ignore')


class DropColumnsTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, columns_to_drop):
        self.columns_to_drop = columns_to_drop
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        return X.drop(columns=self.columns_to_drop, errors='ignore')


class DateTimeFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.reference_date = None
    
    def fit(self, X, y=None):
        X = X.copy()
        X['joining_date'] = pd.to_datetime(X['joining_date'], format='mixed', dayfirst=True)
        X['last_visit_time'] = pd.to_datetime(X['last_visit_time'], format='mixed', dayfirst=True)
        self.reference_date = X['last_visit_time'].max()
        return self
    
    def transform(self, X):
        X = X.copy()
        X['joining_date'] = pd.to_datetime(X['joining_date'], format='mixed', dayfirst=True)
        X['last_visit_time'] = pd.to_datetime(X['last_visit_time'], format='mixed', dayfirst=True)

        
        X['joining_year'] = X['joining_date'].dt.year
        X['joining_month'] = X['joining_date'].dt.month
        X['joining_day_of_week'] = X['joining_date'].dt.dayofweek
        X['days_since_joining'] = (self.reference_date - X['joining_date']).dt.days
        
        X['last_visit_hour'] = X['last_visit_time'].dt.hour
        X['last_visit_day_of_week'] = X['last_visit_time'].dt.dayofweek
        X['days_since_last_visit'] = (self.reference_date - X['last_visit_time']).dt.days
        
        X = X.drop(['joining_date', 'last_visit_time'], axis=1)
        return X


class DataTypeCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        if 'avg_frequency_login_days' in X.columns:
            X['avg_frequency_login_days'] = pd.to_numeric(X['avg_frequency_login_days'], errors='coerce')
        return X


def build_preprocessing_pipeline():
    numerical_features = [
        'age', 'days_since_last_login', 'avg_time_spent', 
        'avg_transaction_value', 'avg_frequency_login_days', 
        'points_in_wallet', 'days_since_joining', 'days_since_last_visit',
        'joining_year', 'joining_month', 'joining_day_of_week',
        'last_visit_hour', 'last_visit_day_of_week'
    ]
    
    categorical_features = [
        'gender', 'region_category', 'membership_category',
        'joined_through_referral', 'preferred_offer_types',
        'medium_of_operation', 'internet_option',
        'used_special_discount', 'offer_application_preference',
        'past_complaint', 'complaint_status', 'feedback'
    ]
    
    drop_features = ['security_no', 'referral_id']
    
    preprocessing_pipeline = Pipeline([
        ('drop_columns', DropColumnsTransformer(columns_to_drop=drop_features)),
        ('datetime_engineer', DateTimeFeatureEngineer()),
        ('data_cleaner', DataTypeCleaner()),
        ('column_transformer', ColumnTransformer([
            ('numerical', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', MinMaxScaler())
            ]), numerical_features),
            ('categorical', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
            ]), categorical_features)
        ], remainder='drop'))
    ])
    
    return preprocessing_pipeline


def preprocess_fold(X_train, X_val):
    """
    Tiền xử lý dữ liệu cho một fold.
    Fit pipeline trên train data, transform cả train và val.
    
    Parameters:
    -----------
    X_train : pd.DataFrame - Raw train data
    X_val : pd.DataFrame - Raw validation data
    
    Returns:
    --------
    X_train_processed : np.ndarray - Train data đã preprocess
    X_val_processed : np.ndarray - Validation data đã preprocess
    pipeline : Pipeline - Pipeline đã fit (để dùng cho test set nếu cần)
    """
    
    pipeline = build_preprocessing_pipeline()
    X_train_processed = pipeline.fit_transform(X_train)
    X_val_processed = pipeline.transform(X_val)
    
    return X_train_processed, X_val_processed, pipeline
    

