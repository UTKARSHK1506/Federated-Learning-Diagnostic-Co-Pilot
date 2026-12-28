import os
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional, List

# Canonical feature column names in exact required order
FEATURE_COLUMNS = [
    'age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo',
    'cholesterol', 'gluc', 'smoke', 'alco', 'active'
]
TARGET_COLUMN = 'cardio'

# Continuous features requiring z-score standardization
CONTINUOUS_FEATURES = ['age', 'height', 'weight', 'ap_hi', 'ap_lo']


class ClinicDataPreprocessor:
    """
    Data Preprocessor for converting raw clinic CSV records into PyTorch tensors
    suitable for DiagnosticModel training, validation, testing, and inference.
    
    Ensures that StandardScaler is fitted ONLY on the local training split of a clinic,
    eliminating data leakage across validation/test sets or other clinics.
    """
    
    def __init__(self, scaler: Optional[StandardScaler] = None):
        """
        Initializes the preprocessor. If a pre-fitted scaler is provided, it will be used.
        """
        self.scaler = scaler if scaler is not None else StandardScaler()
        self.is_fitted = scaler is not None

    def fit_transform_features(self, df_train: pd.DataFrame) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Fits the StandardScaler ONLY on the continuous features of df_train and transforms it.
        
        Args:
            df_train (pd.DataFrame): Training subset dataframe containing feature columns and optional target.
            
        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: (X_train_tensor, y_train_tensor)
        """
        # Ensure features exclude 'id' and follow exact canonical order
        features_df = df_train[FEATURE_COLUMNS].copy()
        
        # Fit scaler ONLY on continuous features of local training split
        continuous_scaled = self.scaler.fit_transform(features_df[CONTINUOUS_FEATURES])
        self.is_fitted = True
        
        processed_df = features_df.copy()
        processed_df[CONTINUOUS_FEATURES] = continuous_scaled
        
        # Convert to PyTorch float32 tensors
        X_tensor = torch.tensor(processed_df.values, dtype=torch.float32)
        y_tensor = None
        if TARGET_COLUMN in df_train.columns:
            y_tensor = torch.tensor(df_train[TARGET_COLUMN].values, dtype=torch.float32).unsqueeze(1)
            
        return X_tensor, y_tensor

    def transform_features(self, df: pd.DataFrame) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Transforms validation, test, or new inference data using the already fitted scaler.
        
        Args:
            df (pd.DataFrame): Dataframe containing feature columns and optional target.
            
        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: (X_tensor, y_tensor)
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor scaler must be fitted on training data before transform_features().")
            
        features_df = df[FEATURE_COLUMNS].copy()
        
        # Apply pre-fitted scaler WITHOUT refitting
        continuous_scaled = self.scaler.transform(features_df[CONTINUOUS_FEATURES])
        
        processed_df = features_df.copy()
        processed_df[CONTINUOUS_FEATURES] = continuous_scaled
        
        X_tensor = torch.tensor(processed_df.values, dtype=torch.float32)
        y_tensor = None
        if TARGET_COLUMN in df.columns:
            y_tensor = torch.tensor(df[TARGET_COLUMN].values, dtype=torch.float32).unsqueeze(1)
            
        return X_tensor, y_tensor


def split_clinic_dataframe(
    csv_path: str,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    random_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads a clinic CSV file and performs a reproducible stratified train/val/test split.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Clinic dataset file not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    # 1. Stratified split: Train (80%) vs Temp (20%)
    temp_ratio = val_ratio + test_ratio
    df_train, df_temp = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df[TARGET_COLUMN],
        random_state=random_seed
    )

    # 2. Stratified split: Val (10%) vs Test (10%) from Temp (20%)
    relative_test_ratio = test_ratio / temp_ratio
    df_val, df_test = train_test_split(
        df_temp,
        test_size=relative_test_ratio,
        stratify=df_temp[TARGET_COLUMN],
        random_state=random_seed
    )

    return df_train, df_val, df_test


def compute_local_scaler_stats(df_train: pd.DataFrame) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    Computes privacy-preserving sufficient statistics (count, sum, sum of squares)
    for continuous features on a clinic's local training split ONLY.
    No raw patient records are exposed or transmitted.
    """
    values = df_train[CONTINUOUS_FEATURES].to_numpy(dtype=np.float64)
    n_samples = int(values.shape[0])
    feature_sum = np.sum(values, axis=0)
    feature_sum_sq = np.sum(np.square(values), axis=0)
    return n_samples, feature_sum, feature_sum_sq


def build_global_scaler_from_stats(
    stats_list: List[Tuple[int, np.ndarray, np.ndarray]]
) -> StandardScaler:
    """
    Aggregates local sufficient statistics (n_k, sum_k, sum_sq_k) across clinics
    to construct a globally consistent StandardScaler without centralizing raw data.
    """
    if not stats_list:
        raise ValueError("stats_list must contain at least one clinic's statistics.")

    total_n = sum(n for n, _, _ in stats_list)
    if total_n <= 0:
        raise ValueError("Total sample count across clinics must be positive.")

    total_sum = np.sum([s1 for _, s1, _ in stats_list], axis=0)
    total_sum_sq = np.sum([s2 for _, _, s2 in stats_list], axis=0)

    global_mean = total_sum / total_n
    raw_var = (total_sum_sq / total_n) - np.square(global_mean)
    global_var = np.where(raw_var <= 1e-12, 0.0, raw_var)
    global_scale = np.where(global_var == 0.0, 1.0, np.sqrt(global_var))

    scaler = StandardScaler()
    scaler.mean_ = global_mean
    scaler.var_ = global_var
    scaler.scale_ = global_scale
    scaler.n_features_in_ = len(CONTINUOUS_FEATURES)
    scaler.n_samples_seen_ = int(total_n)
    scaler.feature_names_in_ = np.array(CONTINUOUS_FEATURES, dtype=object)
    return scaler


def load_and_preprocess_clinic(
    csv_path: str,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    random_seed: int = 42,
    scaler: Optional[StandardScaler] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, StandardScaler]:
    """
    Loads a clinic CSV file, performs a stratified train/val/test split (80/10/10),
    and transforms all splits into PyTorch tensors.

    If `scaler` is provided (e.g., the federated global StandardScaler), it is used
    to transform train/val/test consistently without refitting. Otherwise, a local
    StandardScaler is fitted ONLY on the local training split.
    """
    df_train, df_val, df_test = split_clinic_dataframe(
        csv_path=csv_path,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed
    )

    if scaler is not None:
        preprocessor = ClinicDataPreprocessor(scaler=scaler)
        X_train, y_train = preprocessor.transform_features(df_train)
    else:
        preprocessor = ClinicDataPreprocessor()
        X_train, y_train = preprocessor.fit_transform_features(df_train)

    X_val, y_val = preprocessor.transform_features(df_val)
    X_test, y_test = preprocessor.transform_features(df_test)

    return X_train, y_train, X_val, y_val, X_test, y_test, preprocessor.scaler


def transform_new_patient(raw_patient_data: pd.DataFrame, scaler: StandardScaler) -> torch.Tensor:
    """
    Transforms new unscaled patient feature data using an already fitted local scaler (for application inference).
    
    Args:
        raw_patient_data (pd.DataFrame): Raw patient DataFrame containing the 11 feature columns.
        scaler (StandardScaler): Fitted local clinic scaler.
        
    Returns:
        torch.Tensor: Preprocessed feature tensor of shape (N, 11) float32.
    """
    preprocessor = ClinicDataPreprocessor(scaler=scaler)
    X_tensor, _ = preprocessor.transform_features(raw_patient_data)
    return X_tensor
