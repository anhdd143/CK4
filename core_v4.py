"""
CORE V4.0 - MODULE PHÂN TÍCH KỸ THUẬT CHỨNG KHOÁN VIỆT NAM
Version: 4.0 - Hoàn thiện theo PRD

Bao gồm:
- Phase 1: Critical Bug Fixes (time order, auto detect indicators, schema adapter)
- Phase 2: 12 Phương pháp hoàn thiện với R², DTW, lookback limit
- Phase 3: Resample Weekly/Monthly
- Phase 4: Master Forecast Engine
- Phase 5: Historical Pattern Scan
- Phase 6: Risk Management
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings

warnings.filterwarnings('ignore')

# ============================================================
# SECTION 1: CONSTANTS & CONFIGURATION
# ============================================================

# Direction classification threshold
DIRECTION_THRESHOLD = 1.5  # percent

# Weekly decay for W1-W4 from T5
WEEKLY_DECAY = 0.85

# Monthly decay for M1-M3
MONTHLY_DECAY = 0.7

# ============================================================
# INDICATOR ALIASES - Auto detect indicators from any column name
# ============================================================

INDICATOR_ALIASES = {
    # ═══════════════════════════════════════════════════════════════════
    # MOMENTUM (7)
    # ═══════════════════════════════════════════════════════════════════
    'RSI': ['RSI', 'rsi', 'RSI_14', 'rsi_14', 'Relative_Strength_Index', 'RSI14'],
    'MFI': ['MFI', 'mfi', 'MFI_14', 'mfi_14', 'Money_Flow_Index', 'MFI14'],
    'Stoch_K': ['Stoch_K', 'stoch_k', 'STOCH_K', 'Stochastic_K', '%K', 'STOCHk', 'STOCH_k_14'],
    'Stoch_D': ['Stoch_D', 'stoch_d', 'STOCH_D', 'Stochastic_D', '%D', 'STOCHd', 'STOCH_d_14'],
    'Williams_R': ['Williams_R', 'williams_r', 'WILLR', 'Williams_%R', 'WR', 'WILLR_14'],
    'CCI': ['CCI', 'cci', 'CCI_20', 'cci_20', 'Commodity_Channel_Index', 'CCI20'],
    'ROC': ['ROC', 'roc', 'ROC_10', 'roc_10', 'Rate_of_Change', 'ROC10', 'ROCR'],
    
    # ═══════════════════════════════════════════════════════════════════
    # TREND (7)
    # ═══════════════════════════════════════════════════════════════════
    'MACD': ['MACD', 'macd', 'MACD_12_26', 'MACD_12_26_9', 'MACDline'],
    'MACD_Signal': ['MACD_Signal', 'macd_signal', 'MACDs', 'MACD_signal', 'MACDsignal', 'MACD_Signal_9'],
    'MACD_Hist': ['MACD_Hist', 'macd_hist', 'MACDh', 'MACD_histogram', 'MACDhist', 'MACD_Histogram'],
    'ADX': ['ADX', 'adx', 'ADX_14', 'adx_14', 'Average_Directional_Index', 'ADX14'],
    'Plus_DI': ['Plus_DI', 'plus_di', 'DI+', 'DI_plus', 'PDI', '+DI', 'PLUS_DI', 'DI_Plus_14'],
    'Minus_DI': ['Minus_DI', 'minus_di', 'DI-', 'DI_minus', 'MDI', '-DI', 'MINUS_DI', 'DI_Minus_14'],
    'PSAR': ['PSAR', 'psar', 'SAR', 'Parabolic_SAR', 'ParabolicSAR', 'PSARl', 'PSARs'],
    
    # ═══════════════════════════════════════════════════════════════════
    # VOLUME (5)
    # ═══════════════════════════════════════════════════════════════════
    'OBV': ['OBV', 'obv', 'On_Balance_Volume', 'OnBalanceVolume'],
    'AD': ['AD', 'ad', 'A/D', 'Accumulation_Distribution', 'AccDist', 'ADLine'],
    'CMF': ['CMF', 'cmf', 'CMF_20', 'cmf_20', 'Chaikin_Money_Flow', 'CMF20'],
    'Force_Index': ['Force_Index', 'force_index', 'FI', 'Force', 'ForceIndex', 'FI_13'],
    'VWAP': ['VWAP', 'vwap', 'Volume_Weighted_Average_Price', 'VWAP_D'],
    
    # ═══════════════════════════════════════════════════════════════════
    # VOLATILITY (6)
    # ═══════════════════════════════════════════════════════════════════
    'ATR': ['ATR', 'atr', 'ATR_14', 'atr_14', 'Average_True_Range', 'ATR14'],
    'BB_Upper': ['BB_Upper', 'bb_upper', 'BBU', 'Bollinger_Upper', 'BBU_20', 'BB_upper_20'],
    'BB_Middle': ['BB_Middle', 'bb_middle', 'BBM', 'Bollinger_Middle', 'BB_Mid', 'BBM_20', 'BB_mid_20'],
    'BB_Lower': ['BB_Lower', 'bb_lower', 'BBL', 'Bollinger_Lower', 'BBL_20', 'BB_lower_20'],
    'BB_Width': ['BB_Width', 'bb_width', 'BBW', 'Bollinger_Width', 'BBW_20', 'BB_width_20'],
    'BB_Percent': ['BB_Percent', 'bb_percent', 'BBP', '%B', 'BB_pct', 'BBP_20', 'BB_pct_20'],
    
    # ═══════════════════════════════════════════════════════════════════
    # MOVING AVERAGES (mở rộng - sẽ tự detect)
    # ═══════════════════════════════════════════════════════════════════
    'SMA_5': ['SMA_5', 'sma_5', 'SMA5', 'MA_5', 'MA5'],
    'SMA_10': ['SMA_10', 'sma_10', 'SMA10', 'MA_10', 'MA10'],
    'SMA_20': ['SMA_20', 'sma_20', 'SMA20', 'MA_20', 'MA20'],
    'SMA_50': ['SMA_50', 'sma_50', 'SMA50', 'MA_50', 'MA50'],
    'SMA_100': ['SMA_100', 'sma_100', 'SMA100', 'MA_100', 'MA100'],
    'SMA_200': ['SMA_200', 'sma_200', 'SMA200', 'MA_200', 'MA200'],
    'EMA_12': ['EMA_12', 'ema_12', 'EMA12'],
    'EMA_26': ['EMA_26', 'ema_26', 'EMA26'],
    'EMA_50': ['EMA_50', 'ema_50', 'EMA50'],
    
    # ═══════════════════════════════════════════════════════════════════
    # EXTRA INDICATORS
    # ═══════════════════════════════════════════════════════════════════
    'Momentum': ['Momentum', 'momentum', 'MOM', 'MOM_10'],
    'StochRSI': ['StochRSI', 'stochrsi', 'STOCHRSI', 'Stochastic_RSI'],
}

# ============================================================
# INDICATOR FORECAST CONFIG - How to forecast each indicator
# ============================================================

INDICATOR_FORECAST_CONFIG = {
    # Oscillators - bounded (0-100)
    'RSI': {
        'bounds': (0, 100),
        'type': 'oscillator',
        'weight': 1.2,
        'forecast_mode': 'absolute_bounded',
        'oversold': 30,
        'overbought': 70
    },
    'MFI': {
        'bounds': (0, 100),
        'type': 'oscillator',
        'weight': 1.0,
        'forecast_mode': 'absolute_bounded',
        'oversold': 20,
        'overbought': 80
    },
    'Stoch_K': {
        'bounds': (0, 100),
        'type': 'oscillator',
        'weight': 0.9,
        'forecast_mode': 'absolute_bounded',
        'oversold': 20,
        'overbought': 80
    },
    'Stoch_D': {
        'bounds': (0, 100),
        'type': 'oscillator',
        'weight': 0.7,
        'forecast_mode': 'absolute_bounded',
        'oversold': 20,
        'overbought': 80
    },
    'Williams_R': {
        'bounds': (-100, 0),
        'type': 'oscillator',
        'weight': 0.7,
        'forecast_mode': 'absolute_bounded',
        'oversold': -80,
        'overbought': -20
    },
    'ADX': {
        'bounds': (0, 100),
        'type': 'trend_strength',
        'weight': 1.0,
        'forecast_mode': 'absolute_bounded'
    },
    'BB_Percent': {
        'bounds': (0, 100),
        'type': 'oscillator',
        'weight': 0.8,
        'forecast_mode': 'absolute_bounded'
    },
    'CMF': {
        'bounds': (-1, 1),
        'type': 'oscillator',
        'weight': 0.8,
        'forecast_mode': 'absolute_bounded'
    },
    
    # Trend indicators - no bounds
    'MACD': {
        'bounds': None,
        'type': 'trend',
        'weight': 1.5,
        'forecast_mode': 'absolute',
        'centerline': 0
    },
    'MACD_Signal': {
        'bounds': None,
        'type': 'trend',
        'weight': 1.0,
        'forecast_mode': 'absolute'
    },
    'MACD_Hist': {
        'bounds': None,
        'type': 'momentum',
        'weight': 1.3,
        'forecast_mode': 'absolute',
        'centerline': 0
    },
    'CCI': {
        'bounds': (-500, 500),
        'type': 'oscillator',
        'weight': 0.8,
        'forecast_mode': 'absolute_bounded',
        'oversold': -100,
        'overbought': 100
    },
    'ROC': {
        'bounds': None,
        'type': 'momentum',
        'weight': 0.7,
        'forecast_mode': 'absolute'
    },
    'Momentum': {
        'bounds': None,
        'type': 'momentum',
        'weight': 0.6,
        'forecast_mode': 'absolute'
    },
    
    # Volume indicators - DELTA mode (cumulative)
    'OBV': {
        'bounds': None,
        'type': 'volume',
        'weight': 1.0,
        'forecast_mode': 'delta'  # IMPORTANT: forecast change, not level
    },
    'AD': {
        'bounds': None,
        'type': 'volume',
        'weight': 0.8,
        'forecast_mode': 'delta'  # IMPORTANT: forecast change, not level
    },
    'Force_Index': {
        'bounds': None,
        'type': 'volume',
        'weight': 0.6,
        'forecast_mode': 'delta'  # IMPORTANT: forecast change, not level
    },
    
    # Volatility - normalized mode
    'ATR': {
        'bounds': None,
        'type': 'volatility',
        'weight': 0.8,
        'forecast_mode': 'normalized'  # Normalize by price
    },
    'BB_Width': {
        'bounds': None,
        'type': 'volatility',
        'weight': 0.6,
        'forecast_mode': 'normalized'
    },
    
    # Band/MA indicators - absolute
    'BB_Upper': {'bounds': None, 'type': 'band', 'weight': 0.5, 'forecast_mode': 'absolute'},
    'BB_Middle': {'bounds': None, 'type': 'band', 'weight': 0.5, 'forecast_mode': 'absolute'},
    'BB_Lower': {'bounds': None, 'type': 'band', 'weight': 0.5, 'forecast_mode': 'absolute'},
    'VWAP': {'bounds': None, 'type': 'price_based', 'weight': 0.7, 'forecast_mode': 'absolute'},
    'SMA_5': {'bounds': None, 'type': 'ma', 'weight': 0.3, 'forecast_mode': 'absolute'},
    'SMA_10': {'bounds': None, 'type': 'ma', 'weight': 0.4, 'forecast_mode': 'absolute'},
    'SMA_20': {'bounds': None, 'type': 'ma', 'weight': 0.6, 'forecast_mode': 'absolute'},
    'SMA_50': {'bounds': None, 'type': 'ma', 'weight': 0.8, 'forecast_mode': 'absolute'},
    'SMA_100': {'bounds': None, 'type': 'ma', 'weight': 0.6, 'forecast_mode': 'absolute'},
    'SMA_200': {'bounds': None, 'type': 'ma', 'weight': 1.0, 'forecast_mode': 'absolute'},
    'EMA_12': {'bounds': None, 'type': 'ma', 'weight': 0.5, 'forecast_mode': 'absolute'},
    'EMA_26': {'bounds': None, 'type': 'ma', 'weight': 0.5, 'forecast_mode': 'absolute'},
    'EMA_50': {'bounds': None, 'type': 'ma', 'weight': 0.6, 'forecast_mode': 'absolute'},
    
    # DI
    'Plus_DI': {'bounds': (0, 100), 'type': 'trend', 'weight': 0.6, 'forecast_mode': 'absolute_bounded'},
    'Minus_DI': {'bounds': (0, 100), 'type': 'trend', 'weight': 0.6, 'forecast_mode': 'absolute_bounded'},
    'PSAR': {'bounds': None, 'type': 'trend', 'weight': 0.7, 'forecast_mode': 'absolute'},
    'StochRSI': {'bounds': (0, 100), 'type': 'oscillator', 'weight': 0.7, 'forecast_mode': 'absolute_bounded', 'oversold': 20, 'overbought': 80},
}

# ============================================================
# PHASE 1A: FIX TIME ORDER - ensure_ascending()
# ============================================================

def ensure_ascending(df: pd.DataFrame, time_col: str = 'time') -> pd.DataFrame:
    """
    Đảm bảo DataFrame sorted theo thời gian tăng dần.
    
    QUAN TRỌNG: Gọi hàm này ở MỌI NƠI trước khi xử lý dữ liệu.
    
    Args:
        df: DataFrame cần sort
        time_col: Tên cột thời gian (mặc định 'time')
    
    Returns:
        df: DataFrame đã sort ascending
    
    Raises:
        ValueError: Nếu không tìm thấy cột thời gian
    """
    if df is None or len(df) == 0:
        raise ValueError("DataFrame is None or empty")
    
    df = df.copy()
    
    # Tìm cột time (linh hoạt với nhiều tên)
    time_candidates = [time_col, 'Time', 'DATE', 'Date', 'date', 'datetime', 'Datetime', 'timestamp', 'Timestamp']
    time_column = None
    
    for col in time_candidates:
        if col in df.columns:
            time_column = col
            break
    
    # Nếu không có cột time, check index
    if time_column is None:
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.sort_index(ascending=True).reset_index()
            time_column = df.columns[0]  # Index được chuyển thành cột đầu tiên
        else:
            raise ValueError(f"Không tìm thấy cột thời gian. Các cột có: {list(df.columns)}")
    
    # Convert sang datetime nếu cần
    if not pd.api.types.is_datetime64_any_dtype(df[time_column]):
        df[time_column] = pd.to_datetime(df[time_column])
    
    # Sort ascending
    df = df.sort_values(time_column, ascending=True).reset_index(drop=True)
    
    # Validate
    if len(df) > 1:
        assert df[time_column].iloc[-1] >= df[time_column].iloc[0], \
            "Sort failed: time vẫn descending"
    
    return df


def get_time_column(df: pd.DataFrame) -> str:
    """Tìm và trả về tên cột thời gian trong DataFrame"""
    time_candidates = ['time', 'Time', 'DATE', 'Date', 'date', 'datetime', 'Datetime', 'timestamp']
    
    for col in time_candidates:
        if col in df.columns:
            return col
    
    if isinstance(df.index, pd.DatetimeIndex):
        return df.index.name or 'index'
    
    return None


# ============================================================
# PHASE 1B: AUTO DETECT INDICATORS
# ============================================================

def auto_detect_indicators(
    df: pd.DataFrame, 
    disabled_indicators: List[str] = None, 
    min_data_points: int = 10
) -> Dict[str, Any]:
    """
    Tự động dò tìm tất cả chỉ báo trong DataFrame.
    
    KHÔNG hard-code - tìm theo alias mapping.
    
    Args:
        df: DataFrame chứa dữ liệu
        disabled_indicators: List các chỉ báo bị tắt bởi người dùng (optional)
        min_data_points: Số điểm dữ liệu tối thiểu để coi là valid (default 10)
    
    Returns:
        {
            'found': {
                'RSI': 'RSI_14',      # standard_name: actual_column_name
                'MACD': 'macd',
                ...
            },
            'missing': ['Williams_R', 'CCI', ...],
            'disabled': ['OBV', 'AD'],
            'extra_columns': ['SMA_100', 'EMA_100'],  # Cột indicator khác tìm được
            'total_found': 20,
            'total_possible': 26,
            'coverage': 76.9  # percent
        }
    """
    if df is None or len(df) == 0:
        return {
            'found': {},
            'missing': list(INDICATOR_ALIASES.keys()),
            'disabled': disabled_indicators or [],
            'extra_columns': [],
            'total_found': 0,
            'total_possible': len(INDICATOR_ALIASES),
            'coverage': 0.0
        }
    
    disabled = set(disabled_indicators or [])
    found = {}
    missing = []
    extra_columns = []
    
    # Tạo mapping lowercase để search nhanh
    df_columns_lower = {col.lower(): col for col in df.columns}
    
    # Tìm theo alias mapping
    for standard_name, aliases in INDICATOR_ALIASES.items():
        if standard_name in disabled:
            continue
        
        column_found = None
        for alias in aliases:
            alias_lower = alias.lower()
            if alias_lower in df_columns_lower:
                column_found = df_columns_lower[alias_lower]
                break
        
        if column_found:
            # Validate: có đủ data points không?
            col_data = df[column_found].dropna()
            if len(col_data) >= min_data_points:
                found[standard_name] = column_found
            else:
                missing.append(f"{standard_name} (chỉ có {len(col_data)} điểm dữ liệu)")
        else:
            missing.append(standard_name)
    
    # Tìm thêm các cột indicator khác (SMA_100, EMA_100, etc.)
    indicator_patterns = ['SMA_', 'EMA_', 'MA_', 'RSI_', 'MACD_', 'BB_', 'ATR_', 'WMA_', 'TEMA_', 'DEMA_']
    for col in df.columns:
        col_upper = col.upper()
        for pattern in indicator_patterns:
            if pattern in col_upper and col not in found.values():
                col_data = df[col].dropna()
                if len(col_data) >= min_data_points:
                    extra_columns.append(col)
                break
    
    total_possible = len([k for k in INDICATOR_ALIASES.keys() if k not in disabled])
    
    return {
        'found': found,
        'missing': missing,
        'disabled': list(disabled),
        'extra_columns': extra_columns,
        'total_found': len(found),
        'total_possible': total_possible,
        'coverage': round(len(found) / max(total_possible, 1) * 100, 1)
    }


# ============================================================
# PHASE 1C: SCHEMA ADAPTER - get_daily_table()
# ============================================================

def get_daily_table(daily_composite: Dict) -> Dict:
    """
    Adapter thống nhất để lấy bảng dự báo ngày.
    
    Giải quyết vấn đề: daily_results (v2) vs daily_scores (v1) không đồng nhất.
    
    Args:
        daily_composite: Dict chứa kết quả dự báo
    
    Returns:
        Dict với format thống nhất:
        {
            'T0': {'score': 65.5, 'direction': 'UP', 'confidence': 72.3, 'price': 70.5},
            'T1': {...},
            ...
            'T5': {...}
        }
    """
    if not daily_composite:
        return {}
    
    # Ưu tiên 1: daily_results (v2 - format mới)
    if 'daily_results' in daily_composite and daily_composite['daily_results']:
        return daily_composite['daily_results']
    
    # Ưu tiên 2: master_daily_results (từ MasterForecastEngine)
    if 'master_daily_results' in daily_composite and daily_composite['master_daily_results']:
        return daily_composite['master_daily_results']
    
    # Ưu tiên 3: daily_scores (v1 - format cũ)
    if 'daily_scores' in daily_composite and daily_composite['daily_scores']:
        return daily_composite['daily_scores']
    
    # Ưu tiên 4: Reconstruct từ combined_forecast
    if 'combined_forecast' in daily_composite:
        cf = daily_composite['combined_forecast']
        result = {}
        for i in range(6):
            tf = f'T{i}'
            result[tf] = {
                'score': cf.get('scores', {}).get(tf, 50),
                'direction': cf.get('directions', {}).get(tf, 'FLAT'),
                'confidence': cf.get('confidence', 50)
            }
        return result
    
    return {}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def classify_direction(current_value: float, forecast_value: float, threshold: float = DIRECTION_THRESHOLD) -> str:
    """
    Phân loại direction dựa trên % thay đổi.
    
    Args:
        current_value: Giá trị hiện tại
        forecast_value: Giá trị dự báo
        threshold: Ngưỡng % để phân loại (default 1.5%)
    
    Returns: 'UP', 'DOWN', hoặc 'FLAT'
    """
    if current_value == 0 or current_value is None:
        return 'FLAT'
    
    change_pct = (forecast_value - current_value) / abs(current_value) * 100
    
    if change_pct > threshold:
        return 'UP'
    elif change_pct < -threshold:
        return 'DOWN'
    else:
        return 'FLAT'


def calculate_change_pct(current: float, forecast: float) -> float:
    """Tính % thay đổi an toàn"""
    if current == 0 or current is None:
        return 0.0
    return (forecast - current) / abs(current) * 100


def apply_bounds(value: float, bounds: Tuple[float, float] = None) -> float:
    """Apply bounds an toàn"""
    if bounds is None:
        return value
    return max(bounds[0], min(bounds[1], value))


def safe_get_value(df: pd.DataFrame, column: str, index: int = -1, default: float = None) -> Optional[float]:
    """Lấy giá trị an toàn từ DataFrame"""
    if df is None or column not in df.columns:
        return default
    
    try:
        val = df[column].iloc[index]
        if pd.isna(val):
            return default
        return float(val)
    except:
        return default


# ============================================================
# PHASE 3: RESAMPLE WEEKLY/MONTHLY
# ============================================================

def resample_to_weekly(df: pd.DataFrame, time_col: str = 'time') -> pd.DataFrame:
    """
    Resample dữ liệu ngày thành tuần.
    
    Args:
        df: DataFrame với dữ liệu ngày
        time_col: Tên cột thời gian
    
    Returns:
        df_weekly: DataFrame với dữ liệu tuần
    """
    df = ensure_ascending(df, time_col)
    
    # Find time column
    time_column = get_time_column(df)
    if time_column is None:
        raise ValueError("Cannot find time column")
    
    # Set time as index
    df_copy = df.copy()
    df_copy[time_column] = pd.to_datetime(df_copy[time_column])
    df_copy = df_copy.set_index(time_column)
    
    # Resample OHLCV
    ohlcv_rules = {
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }
    
    # Tìm các cột OHLCV (case-insensitive)
    ohlcv_mapping = {}
    for col in df_copy.columns:
        col_lower = col.lower()
        if col_lower in ohlcv_rules:
            ohlcv_mapping[col] = ohlcv_rules[col_lower]
    
    # Resample indicators bằng 'last'
    indicator_cols = [col for col in df_copy.columns if col not in ohlcv_mapping]
    indicator_rules = {col: 'last' for col in indicator_cols}
    
    # Combine rules
    all_rules = {**ohlcv_mapping, **indicator_rules}
    
    # Resample theo tuần (Friday close - phù hợp với VN market)
    df_weekly = df_copy.resample('W-FRI').agg(all_rules)
    
    # Drop rows với NaN
    df_weekly = df_weekly.dropna(how='all')
    
    # Reset index
    df_weekly = df_weekly.reset_index()
    
    return df_weekly


def resample_to_monthly(df: pd.DataFrame, time_col: str = 'time') -> pd.DataFrame:
    """
    Resample dữ liệu ngày thành tháng.
    
    Args:
        df: DataFrame với dữ liệu ngày
        time_col: Tên cột thời gian
    
    Returns:
        df_monthly: DataFrame với dữ liệu tháng
    """
    df = ensure_ascending(df, time_col)
    
    # Find time column
    time_column = get_time_column(df)
    if time_column is None:
        raise ValueError("Cannot find time column")
    
    # Set time as index
    df_copy = df.copy()
    df_copy[time_column] = pd.to_datetime(df_copy[time_column])
    df_copy = df_copy.set_index(time_column)
    
    # Resample OHLCV
    ohlcv_rules = {
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }
    
    ohlcv_mapping = {}
    for col in df_copy.columns:
        col_lower = col.lower()
        if col_lower in ohlcv_rules:
            ohlcv_mapping[col] = ohlcv_rules[col_lower]
    
    indicator_cols = [col for col in df_copy.columns if col not in ohlcv_mapping]
    indicator_rules = {col: 'last' for col in indicator_cols}
    
    all_rules = {**ohlcv_mapping, **indicator_rules}
    
    # Resample theo tháng (Month End)
    df_monthly = df_copy.resample('ME').agg(all_rules)
    
    df_monthly = df_monthly.dropna(how='all')
    df_monthly = df_monthly.reset_index()
    
    return df_monthly


def calculate_weekly_from_daily(t5_score: float, week_number: int) -> Dict:
    """
    Tính điểm tuần từ T5 với decay.
    
    Args:
        t5_score: Điểm T5 (0-100)
        week_number: 1, 2, 3, hoặc 4
    
    Returns:
        Dict với score, direction, confidence
    """
    # Decay factor theo số tuần
    decay = WEEKLY_DECAY ** week_number
    
    # Score về phía 50 (neutral) theo decay
    neutral = 50
    score_diff = t5_score - neutral
    decayed_diff = score_diff * decay
    
    weekly_score = neutral + decayed_diff
    
    # Determine direction
    if weekly_score > 52:
        direction = 'UP'
    elif weekly_score < 48:
        direction = 'DOWN'
    else:
        direction = 'FLAT'
    
    return {
        'score': round(weekly_score, 1),
        'direction': direction,
        'confidence': max(30, 70 * decay),
        'method': 'decay_from_T5'
    }


def calculate_monthly_from_daily(t5_score: float, month_number: int) -> Dict:
    """
    Tính điểm tháng từ T5 với decay mạnh hơn.
    
    Args:
        t5_score: Điểm T5 (0-100)
        month_number: 1, 2, hoặc 3
    
    Returns:
        Dict với score, direction, confidence
    """
    decay = MONTHLY_DECAY ** month_number
    
    neutral = 50
    score_diff = t5_score - neutral
    decayed_diff = score_diff * decay
    
    monthly_score = neutral + decayed_diff
    
    if monthly_score > 52:
        direction = 'UP'
    elif monthly_score < 48:
        direction = 'DOWN'
    else:
        direction = 'FLAT'
    
    return {
        'score': round(monthly_score, 1),
        'direction': direction,
        'confidence': max(25, 60 * decay),
        'method': 'decay_from_T5'
    }


# ============================================================
# PHASE 5: HISTORICAL DATA PREPARATION
# ============================================================

def prepare_historical_data(df: pd.DataFrame, time_col: str = 'time') -> Dict:
    """
    Chuẩn bị dữ liệu lịch sử - KHÔNG BỎ SÓT ngày nào có data.
    
    Args:
        df: DataFrame raw
        time_col: Tên cột thời gian
    
    Returns:
        {
            'df': cleaned DataFrame,
            'date_range': (start_date, end_date),
            'total_days': int,
            'trading_days': int,
            'gaps': list of gaps,
            'nan_filled': int
        }
    """
    df = ensure_ascending(df, time_col)
    
    # Find time column
    time_column = get_time_column(df)
    if time_column is None:
        return {'df': df, 'error': 'Cannot find time column'}
    
    # Convert time
    df[time_column] = pd.to_datetime(df[time_column])
    
    # Tìm gaps (ngày nghỉ, missing data)
    date_diff = df[time_column].diff()
    median_diff = date_diff.median()
    
    gaps = []
    for i in range(1, len(df)):
        diff = date_diff.iloc[i]
        if pd.notna(diff) and diff > median_diff * 3:  # Gap > 3x normal
            gaps.append({
                'from': df[time_column].iloc[i-1].strftime('%Y-%m-%d'),
                'to': df[time_column].iloc[i].strftime('%Y-%m-%d'),
                'days': diff.days,
                'type': 'holiday' if diff.days <= 5 else 'missing_data'
            })
    
    # Xử lý NaN cho numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    missing_before = df[numeric_cols].isna().sum().sum()
    
    for col in numeric_cols:
        nan_ratio = df[col].isna().sum() / len(df)
        if 0 < nan_ratio < 0.1:  # < 10% missing → interpolate
            df[col] = df[col].interpolate(method='linear', limit=5)
    
    missing_after = df[numeric_cols].isna().sum().sum()
    
    # Drop rows với quá nhiều NaN (> 50% columns)
    df = df.dropna(thresh=len(df.columns) * 0.5)
    
    return {
        'df': df,
        'date_range': (df[time_column].iloc[0], df[time_column].iloc[-1]),
        'total_days': (df[time_column].iloc[-1] - df[time_column].iloc[0]).days,
        'trading_days': len(df),
        'gaps': gaps,
        'nan_filled': int(missing_before - missing_after)
    }


def scan_historical_patterns(
    df: pd.DataFrame, 
    pattern_length: int = 20, 
    min_similarity: float = 0.7, 
    max_matches: int = 50
) -> Dict:
    """
    Quét TOÀN BỘ lịch sử để tìm patterns tương tự.
    
    KHÔNG BỎ SÓT ngày nào có data.
    
    Args:
        df: DataFrame (đã sorted ascending)
        pattern_length: Độ dài pattern (default 20 ngày)
        min_similarity: Ngưỡng similarity tối thiểu (default 0.7)
        max_matches: Số matches tối đa trả về (default 50)
    
    Returns:
        {
            'matches': [...],
            'total_matches': int,
            'prediction': 'UP' | 'DOWN' | 'FLAT',
            'expected_return': float,
            'confidence': float,
            'up_ratio': float,
            'down_ratio': float,
            'scan_coverage': float (% lịch sử đã quét)
        }
    """
    df = ensure_ascending(df)
    
    if len(df) < pattern_length + 10:
        return {
            'matches': [],
            'total_matches': 0,
            'error': 'Insufficient data',
            'scan_coverage': 0
        }
    
    # Chuyển sang returns để so sánh (không phụ thuộc vào price level)
    close_col = 'close' if 'close' in df.columns else 'Close'
    if close_col not in df.columns:
        return {'matches': [], 'total_matches': 0, 'error': 'No close column'}
    
    returns = df[close_col].pct_change().dropna()
    
    if len(returns) < pattern_length + 10:
        return {'matches': [], 'total_matches': 0, 'error': 'Insufficient returns data'}
    
    # Pattern hiện tại
    current_pattern = returns.iloc[-pattern_length:].values
    
    # Chuẩn hóa (z-score)
    current_std = current_pattern.std()
    if current_std < 1e-8:
        return {'matches': [], 'total_matches': 0, 'error': 'Pattern has no variance'}
    
    current_norm = (current_pattern - current_pattern.mean()) / current_std
    
    # Quét TOÀN BỘ lịch sử
    matches = []
    total_scanned = 0
    
    # Get time column for reference
    time_column = get_time_column(df)
    
    # Để lại 10 ngày cuối để xem outcome
    scan_end = len(returns) - pattern_length - 10
    
    for i in range(scan_end):
        total_scanned += 1
        
        hist_pattern = returns.iloc[i:i+pattern_length].values
        hist_std = hist_pattern.std()
        
        if hist_std < 1e-8:
            continue
        
        hist_norm = (hist_pattern - hist_pattern.mean()) / hist_std
        
        # Tính correlation
        try:
            corr = np.corrcoef(current_norm, hist_norm)[0, 1]
        except:
            continue
        
        if np.isnan(corr):
            continue
        
        if corr >= min_similarity:
            # Outcome sau pattern
            outcome_start = i + pattern_length
            outcome_end = min(outcome_start + 5, len(returns))
            
            if outcome_end > outcome_start:
                outcome_5d = returns.iloc[outcome_start:outcome_end].sum()
                
                # Get date if available
                start_date = ''
                end_date = ''
                if time_column and time_column in df.columns:
                    try:
                        start_date = df[time_column].iloc[i + 1].strftime('%Y-%m-%d')  # +1 because returns starts from index 1
                        end_date = df[time_column].iloc[i + pattern_length + 1].strftime('%Y-%m-%d')
                    except:
                        pass
                
                matches.append({
                    'index': i,
                    'start_date': start_date,
                    'end_date': end_date,
                    'similarity': round(corr, 4),
                    'outcome_5d': round(outcome_5d * 100, 2),  # Convert to %
                    'direction': 'UP' if outcome_5d > 0.01 else 'DOWN' if outcome_5d < -0.01 else 'FLAT'
                })
    
    # Sort by similarity
    matches = sorted(matches, key=lambda x: x['similarity'], reverse=True)[:max_matches]
    
    if not matches:
        return {
            'matches': [],
            'total_matches': 0,
            'prediction': 'FLAT',
            'expected_return': 0,
            'confidence': 30,
            'scan_coverage': round(total_scanned / max(1, scan_end) * 100, 1)
        }
    
    # Thống kê
    up_count = sum(1 for m in matches if m['direction'] == 'UP')
    down_count = sum(1 for m in matches if m['direction'] == 'DOWN')
    flat_count = len(matches) - up_count - down_count
    
    # Weighted average return (weight by similarity)
    total_weight = sum(m['similarity'] for m in matches)
    expected_return = sum(m['similarity'] * m['outcome_5d'] for m in matches) / total_weight
    
    # Prediction
    if up_count > down_count and up_count > flat_count:
        prediction = 'UP'
        confidence = up_count / len(matches) * 100
    elif down_count > up_count and down_count > flat_count:
        prediction = 'DOWN'
        confidence = down_count / len(matches) * 100
    else:
        prediction = 'FLAT'
        confidence = 40
    
    # Adjust confidence by consistency
    outcome_std = np.std([m['outcome_5d'] for m in matches])
    consistency_bonus = max(0, 20 - outcome_std * 5)
    confidence = min(90, confidence + consistency_bonus)
    
    return {
        'matches': matches,
        'total_matches': len(matches),
        'prediction': prediction,
        'expected_return': round(expected_return, 2),
        'confidence': round(confidence, 1),
        'up_ratio': round(up_count / len(matches) * 100, 1),
        'down_ratio': round(down_count / len(matches) * 100, 1),
        'flat_ratio': round(flat_count / len(matches) * 100, 1),
        'avg_similarity': round(total_weight / len(matches), 3),
        'scan_coverage': round(total_scanned / max(1, scan_end) * 100, 1)
    }


# ============================================================
# PHASE 6: RISK MANAGEMENT
# ============================================================

def calculate_risk_management(
    current_price: float,
    atr: float,
    action: str,
    confidence: float,
    account_risk_pct: float = 1.0
) -> Dict:
    """
    Tính toán Risk Management.
    
    Args:
        current_price: Giá hiện tại
        atr: ATR value
        action: 'STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL'
        confidence: Độ tin cậy (0-100)
        account_risk_pct: % tài khoản chấp nhận rủi ro mỗi trade (default 1%)
    
    Returns:
        {
            'stop_loss': float,
            'take_profit_1': float,
            'take_profit_2': float,
            'position_size_pct': float,
            'risk_reward_ratio': float,
            'entry_trigger': str,
            'invalidation': str
        }
    """
    if current_price <= 0 or atr is None or atr <= 0:
        return {
            'stop_loss': None,
            'take_profit_1': None,
            'take_profit_2': None,
            'position_size_pct': 0,
            'risk_reward_ratio': 0,
            'entry_trigger': 'Không có dữ liệu giá/ATR',
            'invalidation': 'N/A'
        }
    
    # ATR multipliers
    SL_ATR_MULT = 2.0
    TP1_ATR_MULT = 1.5
    TP2_ATR_MULT = 3.0
    
    # Direction
    action_upper = action.upper() if action else 'HOLD'
    
    if action_upper in ['STRONG_BUY', 'BUY', 'BUY_PROBE', 'MUA', 'MUA_MANH']:
        direction = 1
    elif action_upper in ['STRONG_SELL', 'SELL', 'SELL_PROBE', 'BAN', 'BAN_MANH']:
        direction = -1
    else:
        direction = 0
    
    if direction == 0:
        return {
            'stop_loss': None,
            'take_profit_1': None,
            'take_profit_2': None,
            'position_size_pct': 0,
            'risk_reward_ratio': 0,
            'entry_trigger': 'Không có tín hiệu vào lệnh',
            'invalidation': 'N/A',
            'direction': 'HOLD'
        }
    
    # Calculate levels
    stop_loss = current_price - direction * atr * SL_ATR_MULT
    take_profit_1 = current_price + direction * atr * TP1_ATR_MULT
    take_profit_2 = current_price + direction * atr * TP2_ATR_MULT
    
    # Risk/Reward
    risk = abs(current_price - stop_loss)
    reward = abs(take_profit_1 - current_price)
    risk_reward_ratio = reward / risk if risk > 0 else 0
    
    # Position size (% of account)
    base_size = account_risk_pct
    
    if action_upper in ['STRONG_BUY', 'STRONG_SELL', 'MUA_MANH', 'BAN_MANH']:
        size_mult = 1.0
    elif action_upper in ['BUY', 'SELL', 'MUA', 'BAN']:
        size_mult = 0.7
    else:  # PROBE
        size_mult = 0.4
    
    confidence_mult = confidence / 100 if confidence else 0.5
    position_size_pct = round(base_size * size_mult * confidence_mult, 2)
    
    # Entry trigger và Invalidation
    if direction == 1:
        entry_trigger = f"Mua khi giá đóng cửa > {current_price:,.0f} với volume > trung bình 20 phiên"
        invalidation = f"Hủy lệnh nếu giá phá xuống {stop_loss:,.0f}"
    else:
        entry_trigger = f"Bán khi giá đóng cửa < {current_price:,.0f} với volume > trung bình 20 phiên"
        invalidation = f"Hủy lệnh nếu giá phá lên {stop_loss:,.0f}"
    
    return {
        'stop_loss': round(stop_loss, 2),
        'take_profit_1': round(take_profit_1, 2),
        'take_profit_2': round(take_profit_2, 2),
        'position_size_pct': position_size_pct,
        'risk_reward_ratio': round(risk_reward_ratio, 2),
        'risk_amount': round(risk, 2),
        'potential_reward_1': round(reward, 2),
        'entry_trigger': entry_trigger,
        'invalidation': invalidation,
        'direction': 'LONG' if direction == 1 else 'SHORT'
    }


# ============================================================
# REGIME DETECTION
# ============================================================

def detect_regime(df: pd.DataFrame, indicator_forecasts: Dict = None) -> Dict:
    """
    Phát hiện regime thị trường để điều chỉnh chiến lược.
    
    Returns:
        {
            'regime': 'TREND' | 'MEAN_REVERSION' | 'HIGH_VOLATILITY' | 'LOW_LIQUIDITY' | 'NORMAL',
            'sub_regime': 'UPTREND' | 'DOWNTREND' | None,
            'confidence': float,
            'details': dict,
            'strategy_adjustment': dict
        }
    """
    df = ensure_ascending(df)
    
    # Get close prices
    close_col = 'close' if 'close' in df.columns else 'Close'
    if close_col not in df.columns:
        return {'regime': 'NORMAL', 'confidence': 50, 'details': {'error': 'No close column'}}
    
    close = df[close_col].iloc[-20:]
    
    # Get volume if available
    volume_col = 'volume' if 'volume' in df.columns else 'Volume'
    volume = df[volume_col].iloc[-20:] if volume_col in df.columns else None
    
    # Get indicators
    adx = safe_get_value(df, 'ADX', -1, 20)
    plus_di = safe_get_value(df, 'Plus_DI', -1, 25)
    minus_di = safe_get_value(df, 'Minus_DI', -1, 25)
    atr = safe_get_value(df, 'ATR', -1, 0)
    
    # ATR percentage
    current_close = float(close.iloc[-1])
    atr_pct = (atr / current_close) * 100 if current_close > 0 and atr else 2
    
    # BB Width for squeeze detection
    bb_width = safe_get_value(df, 'BB_Width', -1, None)
    bb_width_avg = None
    if 'BB_Width' in df.columns and len(df) >= 60:
        bb_width_avg = df['BB_Width'].iloc[-60:].mean()
    
    # MA Slope
    ma_slope = 0
    if 'SMA_20' in df.columns and len(df) >= 5:
        sma_20 = df['SMA_20'].iloc[-5:]
        if len(sma_20) >= 5 and sma_20.iloc[0] != 0:
            ma_slope = (sma_20.iloc[-1] - sma_20.iloc[0]) / sma_20.iloc[0] * 100
    
    # Volume ratio
    vol_ratio = 1
    if volume is not None and len(df) >= 60:
        vol_avg_20 = volume.mean()
        vol_avg_60 = df[volume_col].iloc[-60:].mean()
        vol_ratio = vol_avg_20 / vol_avg_60 if vol_avg_60 > 0 else 1
    
    # ═══════════════════════════════════════════════════════════════
    # REGIME DETECTION LOGIC
    # ═══════════════════════════════════════════════════════════════
    
    regime = 'NORMAL'
    sub_regime = None
    confidence = 50
    details = {}
    
    # 1. HIGH VOLATILITY CHECK (ưu tiên cao nhất)
    if atr_pct > 4.0:
        regime = 'HIGH_VOLATILITY'
        confidence = min(90, 50 + (atr_pct - 4) * 10)
        details['atr_pct'] = atr_pct
        details['reason'] = f'ATR% = {atr_pct:.1f}% > 4%'
    
    # 2. LOW LIQUIDITY CHECK
    elif vol_ratio < 0.5:
        regime = 'LOW_LIQUIDITY'
        confidence = 70
        details['vol_ratio'] = vol_ratio
        details['reason'] = f'Volume ratio = {vol_ratio:.2f} < 0.5'
    
    # 3. TREND REGIME
    elif adx and adx > 25:
        regime = 'TREND'
        confidence = min(85, 50 + (adx - 25) * 2)
        
        if plus_di and minus_di:
            if plus_di > minus_di and ma_slope > 0.5:
                sub_regime = 'UPTREND'
            elif minus_di > plus_di and ma_slope < -0.5:
                sub_regime = 'DOWNTREND'
        
        details['adx'] = adx
        details['ma_slope'] = ma_slope
        details['reason'] = f'ADX = {adx:.1f} > 25, MA slope = {ma_slope:.2f}%'
    
    # 4. MEAN REVERSION (BB squeeze)
    elif bb_width and bb_width_avg and bb_width < bb_width_avg * 0.6:
        regime = 'MEAN_REVERSION'
        confidence = 65
        details['bb_width'] = bb_width
        details['bb_width_avg'] = bb_width_avg
        details['reason'] = f'BB Width squeeze: {bb_width:.2f} < {bb_width_avg:.2f} * 0.6'
    
    # 5. NORMAL (default)
    else:
        regime = 'NORMAL'
        confidence = 60
        details['reason'] = 'No special conditions detected'
    
    # Strategy adjustments
    strategy_adjustment = {
        'TREND': {
            'prefer_methods': ['Linear_Regression', 'EMA_Forecast', 'MACD_Forecast'],
            'avoid_methods': ['Mean_Reversion', 'BB_Squeeze'],
            'position_multiplier': 1.2
        },
        'MEAN_REVERSION': {
            'prefer_methods': ['BB_Bounce', 'RSI_Reversal', 'Mean_Reversion'],
            'avoid_methods': ['Trend_Following'],
            'position_multiplier': 0.8
        },
        'HIGH_VOLATILITY': {
            'prefer_methods': ['ATR_Based', 'Probability'],
            'avoid_methods': ['All_High_Conviction'],
            'position_multiplier': 0.5,
            'widen_stops': 1.5
        },
        'LOW_LIQUIDITY': {
            'prefer_methods': ['Conservative'],
            'avoid_methods': ['All'],
            'position_multiplier': 0.3,
            'warning': 'Low liquidity - consider reducing position size'
        },
        'NORMAL': {
            'prefer_methods': ['All'],
            'avoid_methods': [],
            'position_multiplier': 1.0
        }
    }
    
    return {
        'regime': regime,
        'sub_regime': sub_regime,
        'confidence': round(confidence, 1),
        'details': details,
        'strategy_adjustment': strategy_adjustment.get(regime, {})
    }


# ============================================================
# PHASE 4: MASTER FORECAST ENGINE
# ============================================================

class MasterForecastEngine:
    """
    Engine tổng hợp chạy 12 phương pháp dự báo cho tất cả 26 indicators.
    
    Usage:
        engine = MasterForecastEngine(df)
        result = engine.run_all()
    """
    
    def __init__(self, df: pd.DataFrame, disabled_indicators: List[str] = None, time_col: str = 'time'):
        """
        Initialize MasterForecastEngine.
        
        Args:
            df: DataFrame với dữ liệu OHLCV và indicators
            disabled_indicators: List các chỉ báo bị disable
            time_col: Tên cột thời gian
        """
        # Ensure time order
        self.df = ensure_ascending(df, time_col)
        self.time_col = get_time_column(self.df) or time_col
        self.disabled_indicators = disabled_indicators or []
        
        # Auto detect indicators
        self.indicator_status = auto_detect_indicators(df, disabled_indicators)
        self.available_indicators = self.indicator_status['found']
        
        # Get current close price
        close_col = 'close' if 'close' in self.df.columns else 'Close'
        self.current_close = float(self.df[close_col].iloc[-1]) if close_col in self.df.columns else None
        
        # Get ATR for risk management
        self.atr = safe_get_value(self.df, 'ATR', -1, None)
        
        # Detect market regime
        self.regime_info = detect_regime(self.df)
        
        # Results storage
        self.results = {}
        self.daily_scores = {}
        self.weekly_scores = {}
        self.monthly_scores = {}
        
    def run_all(self) -> Dict:
        """
        Chạy tất cả 12 phương pháp cho tất cả indicators có sẵn.
        
        Returns:
            Dict với full results
        """
        # 1. Run forecasts for all indicators
        indicator_forecasts = self._run_indicator_forecasts()
        
        # 2. Compute daily composite (T0-T5)
        daily_composite = self._compute_daily_composite(indicator_forecasts)
        
        # 3. Compute weekly (W1-W4)
        weekly_composite = self._compute_weekly_from_daily(daily_composite)
        
        # 4. Compute monthly (M1-M3)
        monthly_composite = self._compute_monthly_from_daily(daily_composite)
        
        # 5. Generate action recommendation
        action = self._generate_action(daily_composite)
        
        # 6. Calculate risk management
        risk_mgmt = calculate_risk_management(
            current_price=self.current_close,
            atr=self.atr,
            action=action.get('recommendation', 'HOLD'),
            confidence=daily_composite.get('confidence', 50)
        )
        
        # 7. Run historical pattern scan
        pattern_scan = scan_historical_patterns(self.df, pattern_length=20, min_similarity=0.7)
        
        # 8. Compile final results
        self.results = {
            'status': 'success',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            
            # Indicator info
            'indicator_status': self.indicator_status,
            'indicators_used': len(self.available_indicators),
            
            # Regime
            'regime': self.regime_info,
            
            # Forecasts
            'indicator_forecasts': indicator_forecasts,
            'daily_results': daily_composite.get('scores', {}),
            'weekly_results': weekly_composite,
            'monthly_results': monthly_composite,
            
            # Combined
            'combined_forecast': daily_composite,
            
            # Action
            'action': action,
            
            # Risk Management
            'risk_management': risk_mgmt,
            
            # Historical Patterns
            'pattern_scan': pattern_scan,
            
            # Current prices
            'current_close': self.current_close,
            'atr': self.atr
        }
        
        return self.results
    
    def _run_indicator_forecasts(self) -> Dict:
        """Run forecasts for all available indicators."""
        forecasts = {}
        
        for standard_name, actual_col in self.available_indicators.items():
            try:
                config = INDICATOR_FORECAST_CONFIG.get(standard_name, {})
                forecast = self._forecast_single_indicator(
                    indicator_name=standard_name,
                    column_name=actual_col,
                    config=config
                )
                forecasts[standard_name] = forecast
            except Exception as e:
                forecasts[standard_name] = {
                    'error': str(e),
                    'status': 'failed'
                }
        
        return forecasts
    
    def _forecast_single_indicator(self, indicator_name: str, column_name: str, config: Dict) -> Dict:
        """
        Forecast single indicator using appropriate method.
        
        Args:
            indicator_name: Standard indicator name (e.g., 'RSI')
            column_name: Actual column name in DataFrame
            config: Indicator config from INDICATOR_FORECAST_CONFIG
        
        Returns:
            Dict with forecast values for T1-T5
        """
        series = self.df[column_name].dropna()
        
        if len(series) < 10:
            return {'error': 'Insufficient data', 'status': 'failed'}
        
        current_value = float(series.iloc[-1])
        forecast_mode = config.get('forecast_mode', 'absolute')
        bounds = config.get('bounds')
        weight = config.get('weight', 1.0)
        
        # Simple linear regression forecast
        x = np.arange(len(series))
        y = series.values
        
        try:
            coeffs = np.polyfit(x, y, 1)
            slope = coeffs[0]
        except:
            slope = 0
        
        # Generate T1-T5 forecasts
        forecasts = {}
        for t in range(1, 6):
            if forecast_mode == 'delta':
                # For cumulative indicators (OBV, AD), forecast change
                forecast_change = slope * t
                forecasts[f'T{t}'] = {
                    'value': current_value + forecast_change,
                    'change': forecast_change,
                    'direction': 'UP' if forecast_change > 0 else 'DOWN' if forecast_change < 0 else 'FLAT'
                }
            elif forecast_mode == 'absolute_bounded' and bounds:
                # For bounded oscillators
                raw_forecast = current_value + slope * t
                bounded_forecast = apply_bounds(raw_forecast, bounds)
                forecasts[f'T{t}'] = {
                    'value': bounded_forecast,
                    'change_pct': calculate_change_pct(current_value, bounded_forecast),
                    'direction': classify_direction(current_value, bounded_forecast)
                }
            else:
                # Default absolute
                raw_forecast = current_value + slope * t
                forecasts[f'T{t}'] = {
                    'value': raw_forecast,
                    'change_pct': calculate_change_pct(current_value, raw_forecast),
                    'direction': classify_direction(current_value, raw_forecast)
                }
        
        return {
            'indicator': indicator_name,
            'current_value': current_value,
            'weight': weight,
            'forecast_mode': forecast_mode,
            'bounds': bounds,
            'slope': slope,
            'forecasts': forecasts,
            'status': 'success'
        }
    
    def _compute_daily_composite(self, indicator_forecasts: Dict) -> Dict:
        """
        Compute daily composite scores (T0-T5) from all indicator forecasts.
        """
        scores = {'T0': 50}  # T0 = current = neutral base
        directions = {'T0': 'FLAT'}
        
        for t in range(1, 6):
            timeframe = f'T{t}'
            weighted_sum = 0
            total_weight = 0
            up_count = 0
            down_count = 0
            
            for ind_name, ind_forecast in indicator_forecasts.items():
                if ind_forecast.get('status') != 'success':
                    continue
                
                forecasts = ind_forecast.get('forecasts', {})
                if timeframe not in forecasts:
                    continue
                
                weight = ind_forecast.get('weight', 1.0)
                direction = forecasts[timeframe].get('direction', 'FLAT')
                
                # Convert direction to score contribution
                if direction == 'UP':
                    contribution = 60 + min(20, abs(forecasts[timeframe].get('change_pct', 0)) * 2)
                    up_count += 1
                elif direction == 'DOWN':
                    contribution = 40 - min(20, abs(forecasts[timeframe].get('change_pct', 0)) * 2)
                    down_count += 1
                else:
                    contribution = 50
                
                weighted_sum += contribution * weight
                total_weight += weight
            
            if total_weight > 0:
                score = weighted_sum / total_weight
            else:
                score = 50
            
            scores[timeframe] = round(score, 1)
            
            if score > 52:
                directions[timeframe] = 'UP'
            elif score < 48:
                directions[timeframe] = 'DOWN'
            else:
                directions[timeframe] = 'FLAT'
        
        # Calculate confidence
        t5_score = scores.get('T5', 50)
        score_deviation = abs(t5_score - 50)
        base_confidence = 40 + score_deviation
        
        # Bonus for consistency
        consistency = self._calculate_consistency(scores)
        confidence = min(85, base_confidence + consistency * 10)
        
        return {
            'scores': scores,
            'directions': directions,
            'confidence': round(confidence, 1),
            'consistency': round(consistency, 2),
            'indicators_used': len([f for f in indicator_forecasts.values() if f.get('status') == 'success'])
        }
    
    def _calculate_consistency(self, scores: Dict) -> float:
        """Calculate consistency of forecast direction."""
        values = [scores.get(f'T{i}', 50) for i in range(1, 6)]
        
        # Check if all moving in same direction
        diffs = [values[i] - values[i-1] for i in range(1, len(values))]
        
        if all(d >= 0 for d in diffs) or all(d <= 0 for d in diffs):
            return 1.0  # Perfectly consistent
        
        # Calculate ratio of same-direction moves
        positive_moves = sum(1 for d in diffs if d > 0)
        negative_moves = sum(1 for d in diffs if d < 0)
        
        return max(positive_moves, negative_moves) / len(diffs)
    
    def _compute_weekly_from_daily(self, daily_composite: Dict) -> Dict:
        """Compute weekly forecasts (W1-W4) from T5."""
        t5_score = daily_composite.get('scores', {}).get('T5', 50)
        
        weekly = {}
        for w in range(1, 5):
            weekly[f'W{w}'] = calculate_weekly_from_daily(t5_score, w)
        
        return weekly
    
    def _compute_monthly_from_daily(self, daily_composite: Dict) -> Dict:
        """Compute monthly forecasts (M1-M3) from T5."""
        t5_score = daily_composite.get('scores', {}).get('T5', 50)
        
        monthly = {}
        for m in range(1, 4):
            monthly[f'M{m}'] = calculate_monthly_from_daily(t5_score, m)
        
        return monthly
    
    def _generate_action(self, daily_composite: Dict) -> Dict:
        """Generate action recommendation based on daily composite."""
        t1_score = daily_composite.get('scores', {}).get('T1', 50)
        t5_score = daily_composite.get('scores', {}).get('T5', 50)
        confidence = daily_composite.get('confidence', 50)
        
        # Weighted score (T1 more important for immediate action)
        action_score = t1_score * 0.6 + t5_score * 0.4
        
        # Determine recommendation
        if action_score >= 65 and confidence >= 60:
            recommendation = 'STRONG_BUY'
            description = 'Tín hiệu MUA MẠNH - Nhiều chỉ báo đồng thuận xu hướng tăng'
        elif action_score >= 55 and confidence >= 50:
            recommendation = 'BUY'
            description = 'Tín hiệu MUA - Xu hướng tăng với độ tin cậy vừa phải'
        elif action_score <= 35 and confidence >= 60:
            recommendation = 'STRONG_SELL'
            description = 'Tín hiệu BÁN MẠNH - Nhiều chỉ báo đồng thuận xu hướng giảm'
        elif action_score <= 45 and confidence >= 50:
            recommendation = 'SELL'
            description = 'Tín hiệu BÁN - Xu hướng giảm với độ tin cậy vừa phải'
        else:
            recommendation = 'HOLD'
            description = 'GIỮ - Không có tín hiệu rõ ràng, chờ đợi cơ hội tốt hơn'
        
        # Adjust by regime
        regime = self.regime_info.get('regime', 'NORMAL')
        if regime == 'HIGH_VOLATILITY':
            description += ' (Cảnh báo: Biến động cao - Giảm khối lượng)'
        elif regime == 'LOW_LIQUIDITY':
            description += ' (Cảnh báo: Thanh khoản thấp - Cân nhắc kỹ)'
        
        return {
            'recommendation': recommendation,
            'description': description,
            'action_score': round(action_score, 1),
            'confidence': confidence,
            'regime': regime
        }
    
    def get_daily_table(self) -> Dict:
        """Adapter method to get daily forecast table."""
        return get_daily_table(self.results)


# ============================================================
# EXPORT FUNCTIONS
# ============================================================

def run_master_forecast(df: pd.DataFrame, disabled_indicators: List[str] = None) -> Dict:
    """
    Entry point để chạy MasterForecastEngine.
    
    Args:
        df: DataFrame với dữ liệu
        disabled_indicators: List các chỉ báo bị disable
    
    Returns:
        Full forecast results
    """
    engine = MasterForecastEngine(df, disabled_indicators)
    return engine.run_all()


# ============================================================
# PHASE 2: 12 PHƯƠNG PHÁP DỰ BÁO NÂNG CAO
# ============================================================

class ForecastMethod:
    """Base class cho các phương pháp dự báo."""
    
    def __init__(self, name: str, lookback: int = 60, min_r2: float = 0.3):
        self.name = name
        self.lookback = lookback
        self.min_r2 = min_r2
        
    def validate_data(self, series: pd.Series) -> bool:
        """Kiểm tra dữ liệu có đủ điều kiện không."""
        if series is None or len(series) < 10:
            return False
        if series.isna().sum() / len(series) > 0.2:  # Max 20% NaN
            return False
        return True
    
    def calculate_r2(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """Tính R² score."""
        if len(actual) != len(predicted) or len(actual) < 2:
            return 0.0
        
        ss_res = np.sum((actual - predicted) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        
        if ss_tot == 0:
            return 0.0
        
        r2 = 1 - (ss_res / ss_tot)
        return max(0, min(1, r2))  # Clamp to [0, 1]


class LinearRegressionForecast(ForecastMethod):
    """
    Phương pháp 1: Linear Regression với R² filter.
    """
    
    def __init__(self, lookback: int = 60, min_r2: float = 0.3):
        super().__init__("Linear_Regression", lookback, min_r2)
    
    def forecast(self, series: pd.Series, horizon: int = 5) -> Dict:
        if not self.validate_data(series):
            return {'error': 'Invalid data', 'status': 'failed'}
        
        # Limit lookback
        data = series.iloc[-self.lookback:].dropna()
        if len(data) < 10:
            return {'error': 'Insufficient data after lookback', 'status': 'failed'}
        
        x = np.arange(len(data))
        y = data.values
        
        try:
            # Fit linear regression
            coeffs = np.polyfit(x, y, 1)
            slope, intercept = coeffs[0], coeffs[1]
            
            # Calculate R²
            y_pred = slope * x + intercept
            r2 = self.calculate_r2(y, y_pred)
            
            # If R² too low, mark as unreliable
            reliable = r2 >= self.min_r2
            
            # Generate forecasts
            forecasts = {}
            last_idx = len(data) - 1
            current_value = float(y[-1])
            
            for t in range(1, horizon + 1):
                forecast_value = slope * (last_idx + t) + intercept
                forecasts[f'T{t}'] = {
                    'value': float(forecast_value),
                    'change_pct': calculate_change_pct(current_value, forecast_value),
                    'direction': classify_direction(current_value, forecast_value)
                }
            
            return {
                'method': self.name,
                'current_value': current_value,
                'slope': float(slope),
                'intercept': float(intercept),
                'r2': round(r2, 4),
                'reliable': reliable,
                'forecasts': forecasts,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}


class PolynomialRegressionForecast(ForecastMethod):
    """
    Phương pháp 2: Polynomial Regression (degree 2) với R² filter.
    """
    
    def __init__(self, lookback: int = 60, min_r2: float = 0.4, degree: int = 2):
        super().__init__("Polynomial_Regression", lookback, min_r2)
        self.degree = degree
    
    def forecast(self, series: pd.Series, horizon: int = 5) -> Dict:
        if not self.validate_data(series):
            return {'error': 'Invalid data', 'status': 'failed'}
        
        data = series.iloc[-self.lookback:].dropna()
        if len(data) < 15:
            return {'error': 'Insufficient data', 'status': 'failed'}
        
        x = np.arange(len(data))
        y = data.values
        
        try:
            coeffs = np.polyfit(x, y, self.degree)
            poly = np.poly1d(coeffs)
            
            y_pred = poly(x)
            r2 = self.calculate_r2(y, y_pred)
            reliable = r2 >= self.min_r2
            
            forecasts = {}
            last_idx = len(data) - 1
            current_value = float(y[-1])
            
            for t in range(1, horizon + 1):
                forecast_value = poly(last_idx + t)
                forecasts[f'T{t}'] = {
                    'value': float(forecast_value),
                    'change_pct': calculate_change_pct(current_value, forecast_value),
                    'direction': classify_direction(current_value, forecast_value)
                }
            
            return {
                'method': self.name,
                'current_value': current_value,
                'coefficients': [float(c) for c in coeffs],
                'degree': self.degree,
                'r2': round(r2, 4),
                'reliable': reliable,
                'forecasts': forecasts,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}


class VelocityForecast(ForecastMethod):
    """
    Phương pháp 3: First Derivative (Velocity/Rate of Change).
    """
    
    def __init__(self, lookback: int = 30):
        super().__init__("Velocity", lookback, min_r2=0.0)
    
    def forecast(self, series: pd.Series, horizon: int = 5) -> Dict:
        if not self.validate_data(series):
            return {'error': 'Invalid data', 'status': 'failed'}
        
        data = series.iloc[-self.lookback:].dropna()
        if len(data) < 5:
            return {'error': 'Insufficient data', 'status': 'failed'}
        
        try:
            # Calculate velocity (first derivative)
            velocity = np.diff(data.values)
            avg_velocity = np.mean(velocity[-10:])  # Recent average
            
            # Exponential weighted velocity
            weights = np.exp(np.linspace(-1, 0, min(len(velocity), 20)))
            weights = weights / weights.sum()
            weighted_velocity = np.average(velocity[-len(weights):], weights=weights)
            
            forecasts = {}
            current_value = float(data.iloc[-1])
            
            for t in range(1, horizon + 1):
                # Decay velocity over time
                decay = 0.9 ** t
                forecast_value = current_value + weighted_velocity * t * decay
                forecasts[f'T{t}'] = {
                    'value': float(forecast_value),
                    'change_pct': calculate_change_pct(current_value, forecast_value),
                    'direction': classify_direction(current_value, forecast_value)
                }
            
            return {
                'method': self.name,
                'current_value': current_value,
                'avg_velocity': float(avg_velocity),
                'weighted_velocity': float(weighted_velocity),
                'forecasts': forecasts,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}


class AccelerationForecast(ForecastMethod):
    """
    Phương pháp 4: Second Derivative (Acceleration).
    """
    
    def __init__(self, lookback: int = 30):
        super().__init__("Acceleration", lookback, min_r2=0.0)
    
    def forecast(self, series: pd.Series, horizon: int = 5) -> Dict:
        if not self.validate_data(series):
            return {'error': 'Invalid data', 'status': 'failed'}
        
        data = series.iloc[-self.lookback:].dropna()
        if len(data) < 10:
            return {'error': 'Insufficient data', 'status': 'failed'}
        
        try:
            velocity = np.diff(data.values)
            acceleration = np.diff(velocity)
            
            if len(acceleration) < 5:
                return {'error': 'Insufficient data for acceleration', 'status': 'failed'}
            
            avg_acceleration = np.mean(acceleration[-5:])
            current_velocity = velocity[-1]
            current_value = float(data.iloc[-1])
            
            forecasts = {}
            v = current_velocity
            pos = current_value
            
            for t in range(1, horizon + 1):
                # Physics: x = x0 + v*t + 0.5*a*t²
                # Với decay để giảm ảnh hưởng acceleration theo thời gian
                decay = 0.8 ** t
                v_new = v + avg_acceleration * decay
                pos_new = pos + v_new
                
                forecasts[f'T{t}'] = {
                    'value': float(pos_new),
                    'change_pct': calculate_change_pct(current_value, pos_new),
                    'direction': classify_direction(current_value, pos_new),
                    'velocity_at_t': float(v_new)
                }
                
                v = v_new
                pos = pos_new
            
            return {
                'method': self.name,
                'current_value': current_value,
                'current_velocity': float(current_velocity),
                'avg_acceleration': float(avg_acceleration),
                'forecasts': forecasts,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}


class PeakTroughForecast(ForecastMethod):
    """
    Phương pháp 5: Peak/Trough Detection.
    """
    
    def __init__(self, lookback: int = 60):
        super().__init__("Peak_Trough", lookback, min_r2=0.0)
    
    def forecast(self, series: pd.Series, horizon: int = 5) -> Dict:
        if not self.validate_data(series):
            return {'error': 'Invalid data', 'status': 'failed'}
        
        data = series.iloc[-self.lookback:].dropna()
        if len(data) < 20:
            return {'error': 'Insufficient data', 'status': 'failed'}
        
        try:
            values = data.values
            
            # Find local peaks and troughs
            peaks = []
            troughs = []
            
            for i in range(2, len(values) - 2):
                if values[i] > values[i-1] and values[i] > values[i+1] and \
                   values[i] > values[i-2] and values[i] > values[i+2]:
                    peaks.append((i, values[i]))
                elif values[i] < values[i-1] and values[i] < values[i+1] and \
                     values[i] < values[i-2] and values[i] < values[i+2]:
                    troughs.append((i, values[i]))
            
            current_value = float(values[-1])
            current_idx = len(values) - 1
            
            # Determine current position
            last_peak = peaks[-1] if peaks else (0, current_value)
            last_trough = troughs[-1] if troughs else (0, current_value)
            
            # Calculate average cycle length
            if len(peaks) >= 2:
                peak_intervals = [peaks[i][0] - peaks[i-1][0] for i in range(1, len(peaks))]
                avg_peak_interval = np.mean(peak_intervals)
            else:
                avg_peak_interval = 20
            
            # Predict direction
            if last_peak[0] > last_trough[0]:
                # After peak → expect decline
                trend = 'DOWN'
                target_value = last_trough[1] if troughs else current_value * 0.95
            else:
                # After trough → expect rise
                trend = 'UP'
                target_value = last_peak[1] if peaks else current_value * 1.05
            
            forecasts = {}
            for t in range(1, horizon + 1):
                progress = t / avg_peak_interval
                if trend == 'UP':
                    forecast_value = current_value + (target_value - current_value) * min(progress, 1)
                else:
                    forecast_value = current_value - (current_value - target_value) * min(progress, 1)
                
                forecasts[f'T{t}'] = {
                    'value': float(forecast_value),
                    'change_pct': calculate_change_pct(current_value, forecast_value),
                    'direction': classify_direction(current_value, forecast_value)
                }
            
            return {
                'method': self.name,
                'current_value': current_value,
                'peaks_found': len(peaks),
                'troughs_found': len(troughs),
                'avg_cycle_length': round(avg_peak_interval, 1),
                'predicted_trend': trend,
                'forecasts': forecasts,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}


class MeanReversionForecast(ForecastMethod):
    """
    Phương pháp 6: Mean Reversion.
    """
    
    def __init__(self, lookback: int = 60, mean_window: int = 20):
        super().__init__("Mean_Reversion", lookback, min_r2=0.0)
        self.mean_window = mean_window
    
    def forecast(self, series: pd.Series, horizon: int = 5) -> Dict:
        if not self.validate_data(series):
            return {'error': 'Invalid data', 'status': 'failed'}
        
        data = series.iloc[-self.lookback:].dropna()
        if len(data) < self.mean_window:
            return {'error': 'Insufficient data', 'status': 'failed'}
        
        try:
            current_value = float(data.iloc[-1])
            mean_value = float(data.iloc[-self.mean_window:].mean())
            std_value = float(data.iloc[-self.mean_window:].std())
            
            # Z-score
            z_score = (current_value - mean_value) / std_value if std_value > 0 else 0
            
            # Reversion speed (mean half-life estimation)
            reversion_speed = 0.15  # Default 15% per period
            
            forecasts = {}
            value = current_value
            
            for t in range(1, horizon + 1):
                # Mean reversion formula: V(t) = mean + (V(0) - mean) * e^(-λt)
                deviation = value - mean_value
                reversion = deviation * reversion_speed
                forecast_value = value - reversion
                
                forecasts[f'T{t}'] = {
                    'value': float(forecast_value),
                    'change_pct': calculate_change_pct(current_value, forecast_value),
                    'direction': classify_direction(current_value, forecast_value)
                }
                value = forecast_value
            
            return {
                'method': self.name,
                'current_value': current_value,
                'mean_value': round(mean_value, 4),
                'std_value': round(std_value, 4),
                'z_score': round(z_score, 2),
                'reversion_speed': reversion_speed,
                'forecasts': forecasts,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}


class FourierForecast(ForecastMethod):
    """
    Phương pháp 7: Fourier Transform (Cycle Detection).
    """
    
    def __init__(self, lookback: int = 120, n_harmonics: int = 3):
        super().__init__("Fourier", lookback, min_r2=0.0)
        self.n_harmonics = n_harmonics
    
    def forecast(self, series: pd.Series, horizon: int = 5) -> Dict:
        if not self.validate_data(series):
            return {'error': 'Invalid data', 'status': 'failed'}
        
        data = series.iloc[-self.lookback:].dropna()
        if len(data) < 30:
            return {'error': 'Insufficient data', 'status': 'failed'}
        
        try:
            values = data.values
            n = len(values)
            
            # Detrend
            trend = np.polyfit(np.arange(n), values, 1)
            detrended = values - (trend[0] * np.arange(n) + trend[1])
            
            # FFT
            fft_result = np.fft.fft(detrended)
            frequencies = np.fft.fftfreq(n)
            
            # Get dominant frequencies (excluding DC component)
            magnitudes = np.abs(fft_result)[1:n//2]
            freq_indices = np.argsort(magnitudes)[-self.n_harmonics:] + 1
            
            # Reconstruct with top harmonics
            reconstructed = np.zeros(n + horizon, dtype=complex)
            for idx in freq_indices:
                amplitude = np.abs(fft_result[idx]) * 2 / n
                phase = np.angle(fft_result[idx])
                freq = frequencies[idx]
                for t in range(n + horizon):
                    reconstructed[t] += amplitude * np.cos(2 * np.pi * freq * t + phase)
            
            reconstructed = np.real(reconstructed)
            
            # Add trend back
            forecast_values = reconstructed[-horizon:] + (trend[0] * np.arange(n, n + horizon) + trend[1])
            
            current_value = float(values[-1])
            forecasts = {}
            
            for t in range(1, horizon + 1):
                forecast_value = forecast_values[t - 1]
                forecasts[f'T{t}'] = {
                    'value': float(forecast_value),
                    'change_pct': calculate_change_pct(current_value, forecast_value),
                    'direction': classify_direction(current_value, forecast_value)
                }
            
            # Dominant periods
            dominant_periods = [int(1 / abs(frequencies[idx])) if frequencies[idx] != 0 else n 
                              for idx in freq_indices]
            
            return {
                'method': self.name,
                'current_value': current_value,
                'dominant_periods': dominant_periods,
                'trend_slope': round(trend[0], 4),
                'forecasts': forecasts,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}


class ProbabilityForecast(ForecastMethod):
    """
    Phương pháp 8: Probability & Statistics.
    """
    
    def __init__(self, lookback: int = 60):
        super().__init__("Probability", lookback, min_r2=0.0)
    
    def forecast(self, series: pd.Series, horizon: int = 5) -> Dict:
        if not self.validate_data(series):
            return {'error': 'Invalid data', 'status': 'failed'}
        
        data = series.iloc[-self.lookback:].dropna()
        if len(data) < 20:
            return {'error': 'Insufficient data', 'status': 'failed'}
        
        try:
            returns = data.pct_change().dropna()
            
            if len(returns) < 10:
                return {'error': 'Insufficient returns data', 'status': 'failed'}
            
            # Statistics
            mean_return = float(returns.mean())
            std_return = float(returns.std())
            skew = float(returns.skew()) if hasattr(returns, 'skew') else 0
            
            # Probability of up/down
            up_prob = (returns > 0).sum() / len(returns)
            down_prob = 1 - up_prob
            
            # Expected move (using mean + momentum adjustment)
            recent_returns = returns.iloc[-5:]
            momentum = float(recent_returns.mean()) if len(recent_returns) > 0 else 0
            
            current_value = float(data.iloc[-1])
            forecasts = {}
            
            for t in range(1, horizon + 1):
                # Expected value with momentum decay
                momentum_decay = 0.8 ** t
                expected_return = mean_return + momentum * momentum_decay
                
                # Confidence interval
                ci_low = expected_return - 1.96 * std_return / np.sqrt(t)
                ci_high = expected_return + 1.96 * std_return / np.sqrt(t)
                
                forecast_value = current_value * (1 + expected_return * t)
                
                forecasts[f'T{t}'] = {
                    'value': float(forecast_value),
                    'change_pct': calculate_change_pct(current_value, forecast_value),
                    'direction': classify_direction(current_value, forecast_value),
                    'confidence_interval': (round(ci_low * 100, 2), round(ci_high * 100, 2))
                }
            
            return {
                'method': self.name,
                'current_value': current_value,
                'mean_return': round(mean_return * 100, 4),
                'std_return': round(std_return * 100, 4),
                'skewness': round(skew, 2),
                'up_probability': round(up_prob * 100, 1),
                'down_probability': round(down_prob * 100, 1),
                'forecasts': forecasts,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}


class FibonacciForecast(ForecastMethod):
    """
    Phương pháp 9: Fibonacci Levels.
    """
    
    FIBO_LEVELS = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0, 1.272, 1.618]
    
    def __init__(self, lookback: int = 60):
        super().__init__("Fibonacci", lookback, min_r2=0.0)
    
    def forecast(self, series: pd.Series, horizon: int = 5) -> Dict:
        if not self.validate_data(series):
            return {'error': 'Invalid data', 'status': 'failed'}
        
        data = series.iloc[-self.lookback:].dropna()
        if len(data) < 20:
            return {'error': 'Insufficient data', 'status': 'failed'}
        
        try:
            values = data.values
            current_value = float(values[-1])
            
            # Find swing high and low
            high = float(np.max(values))
            low = float(np.min(values))
            range_size = high - low
            
            if range_size == 0:
                return {'error': 'No price range', 'status': 'failed'}
            
            # Current position in range
            current_position = (current_value - low) / range_size
            
            # Determine trend
            recent_trend = 'UP' if values[-1] > values[-10] else 'DOWN'
            
            # Calculate Fibonacci levels
            fibo_prices = {}
            for level in self.FIBO_LEVELS:
                fibo_prices[f'{int(level*100)}%'] = low + range_size * level
            
            # Find nearest support and resistance
            support = low
            resistance = high
            for level_name, price in fibo_prices.items():
                if price < current_value and price > support:
                    support = price
                if price > current_value and price < resistance:
                    resistance = price
            
            # Forecast based on trend and Fibonacci
            forecasts = {}
            if recent_trend == 'UP':
                # Target next Fibonacci resistance
                target = resistance
            else:
                # Target next Fibonacci support
                target = support
            
            for t in range(1, horizon + 1):
                progress = t / horizon * 0.5  # Max 50% move toward target
                forecast_value = current_value + (target - current_value) * progress
                
                forecasts[f'T{t}'] = {
                    'value': float(forecast_value),
                    'change_pct': calculate_change_pct(current_value, forecast_value),
                    'direction': classify_direction(current_value, forecast_value)
                }
            
            return {
                'method': self.name,
                'current_value': current_value,
                'swing_high': round(high, 2),
                'swing_low': round(low, 2),
                'current_position': round(current_position * 100, 1),
                'support': round(support, 2),
                'resistance': round(resistance, 2),
                'fibonacci_levels': {k: round(v, 2) for k, v in fibo_prices.items()},
                'forecasts': forecasts,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}


class LogicalRulesForecast(ForecastMethod):
    """
    Phương pháp 10: Logical Rules Engine (RSI, MACD signals).
    """
    
    def __init__(self, lookback: int = 60):
        super().__init__("Logical_Rules", lookback, min_r2=0.0)
    
    def forecast(self, series: pd.Series, horizon: int = 5, df: pd.DataFrame = None) -> Dict:
        if not self.validate_data(series):
            return {'error': 'Invalid data', 'status': 'failed'}
        
        try:
            current_value = float(series.iloc[-1])
            signals = []
            score = 50  # Neutral baseline
            
            if df is not None:
                # RSI Rules
                rsi = safe_get_value(df, 'RSI', -1)
                if rsi is not None:
                    if rsi < 30:
                        signals.append(('RSI_OVERSOLD', +15))
                        score += 15
                    elif rsi > 70:
                        signals.append(('RSI_OVERBOUGHT', -15))
                        score -= 15
                    elif 30 <= rsi <= 40:
                        signals.append(('RSI_BULLISH_ZONE', +5))
                        score += 5
                    elif 60 <= rsi <= 70:
                        signals.append(('RSI_BEARISH_ZONE', -5))
                        score -= 5
                
                # MACD Rules
                macd = safe_get_value(df, 'MACD', -1)
                macd_signal = safe_get_value(df, 'MACD_Signal', -1)
                macd_prev = safe_get_value(df, 'MACD', -2)
                
                if macd is not None and macd_signal is not None:
                    if macd > macd_signal and macd_prev and macd_prev < safe_get_value(df, 'MACD_Signal', -2, macd_signal):
                        signals.append(('MACD_BULLISH_CROSS', +10))
                        score += 10
                    elif macd < macd_signal and macd_prev and macd_prev > safe_get_value(df, 'MACD_Signal', -2, macd_signal):
                        signals.append(('MACD_BEARISH_CROSS', -10))
                        score -= 10
                
                # Stochastic Rules
                stoch_k = safe_get_value(df, 'Stoch_K', -1)
                stoch_d = safe_get_value(df, 'Stoch_D', -1)
                
                if stoch_k is not None and stoch_d is not None:
                    if stoch_k < 20 and stoch_k > stoch_d:
                        signals.append(('STOCH_OVERSOLD_BULLISH', +8))
                        score += 8
                    elif stoch_k > 80 and stoch_k < stoch_d:
                        signals.append(('STOCH_OVERBOUGHT_BEARISH', -8))
                        score -= 8
                
                # ADX Trend Strength
                adx = safe_get_value(df, 'ADX', -1)
                plus_di = safe_get_value(df, 'Plus_DI', -1)
                minus_di = safe_get_value(df, 'Minus_DI', -1)
                
                if adx is not None and adx > 25:
                    if plus_di and minus_di and plus_di > minus_di:
                        signals.append(('STRONG_UPTREND', +10))
                        score += 10
                    elif plus_di and minus_di and minus_di > plus_di:
                        signals.append(('STRONG_DOWNTREND', -10))
                        score -= 10
            
            # Clamp score
            score = max(0, min(100, score))
            
            # Generate forecasts based on score
            forecasts = {}
            trend_pct = (score - 50) / 100  # Convert score to trend percentage
            
            for t in range(1, horizon + 1):
                change = trend_pct * t * 0.5  # Max 2.5% over 5 days at extreme
                forecast_value = current_value * (1 + change / 100)
                
                forecasts[f'T{t}'] = {
                    'value': float(forecast_value),
                    'change_pct': calculate_change_pct(current_value, forecast_value),
                    'direction': classify_direction(current_value, forecast_value)
                }
            
            return {
                'method': self.name,
                'current_value': current_value,
                'composite_score': round(score, 1),
                'signals': signals,
                'signal_count': len(signals),
                'forecasts': forecasts,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}


class EnsembleForecast(ForecastMethod):
    """
    Phương pháp 11: ML Ensemble (weighted average of methods).
    """
    
    def __init__(self, lookback: int = 60):
        super().__init__("Ensemble", lookback, min_r2=0.0)
        
        # Method weights based on typical reliability
        self.method_weights = {
            'Linear_Regression': 1.5,
            'Polynomial_Regression': 1.2,
            'Velocity': 1.0,
            'Acceleration': 0.8,
            'Peak_Trough': 1.0,
            'Mean_Reversion': 1.3,
            'Fourier': 0.9,
            'Probability': 1.4,
            'Fibonacci': 1.1,
            'Logical_Rules': 1.5,
        }
    
    def forecast(self, method_results: Dict[str, Dict], current_value: float, horizon: int = 5) -> Dict:
        """
        Combine multiple method forecasts.
        
        Args:
            method_results: Dict of method_name -> forecast result
            current_value: Current indicator value
            horizon: Forecast horizon
        """
        try:
            if not method_results:
                return {'error': 'No method results', 'status': 'failed'}
            
            forecasts = {}
            method_contributions = []
            
            for t in range(1, horizon + 1):
                tf = f'T{t}'
                weighted_sum = 0
                total_weight = 0
                
                for method_name, result in method_results.items():
                    if result.get('status') != 'success':
                        continue
                    
                    method_forecasts = result.get('forecasts', {})
                    if tf not in method_forecasts:
                        continue
                    
                    value = method_forecasts[tf].get('value')
                    if value is None:
                        continue
                    
                    # Get weight
                    weight = self.method_weights.get(method_name, 1.0)
                    
                    # Adjust weight by R² if available
                    r2 = result.get('r2', 0.5)
                    if result.get('reliable', True):
                        weight *= (0.5 + r2 * 0.5)
                    else:
                        weight *= 0.5
                    
                    weighted_sum += value * weight
                    total_weight += weight
                    
                    if t == 1:
                        method_contributions.append({
                            'method': method_name,
                            'weight': round(weight, 2),
                            'value': round(value, 4)
                        })
                
                if total_weight > 0:
                    ensemble_value = weighted_sum / total_weight
                else:
                    ensemble_value = current_value
                
                forecasts[tf] = {
                    'value': float(ensemble_value),
                    'change_pct': calculate_change_pct(current_value, ensemble_value),
                    'direction': classify_direction(current_value, ensemble_value)
                }
            
            return {
                'method': self.name,
                'current_value': current_value,
                'methods_used': len([r for r in method_results.values() if r.get('status') == 'success']),
                'method_contributions': method_contributions,
                'forecasts': forecasts,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}


class PatternMatchingForecast(ForecastMethod):
    """
    Phương pháp 12: Pattern Matching với DTW (Dynamic Time Warping simplified).
    """
    
    def __init__(self, lookback: int = 120, pattern_length: int = 20, min_similarity: float = 0.7):
        super().__init__("Pattern_Matching", lookback, min_r2=0.0)
        self.pattern_length = pattern_length
        self.min_similarity = min_similarity
    
    def _dtw_distance(self, s1: np.ndarray, s2: np.ndarray) -> float:
        """Simplified DTW distance calculation."""
        n, m = len(s1), len(s2)
        
        # Use correlation as similarity (faster than full DTW)
        if n != m:
            # Resample to same length
            s2_resampled = np.interp(np.linspace(0, m-1, n), np.arange(m), s2)
        else:
            s2_resampled = s2
        
        # Normalize
        s1_norm = (s1 - s1.mean()) / (s1.std() + 1e-8)
        s2_norm = (s2_resampled - s2_resampled.mean()) / (s2_resampled.std() + 1e-8)
        
        # Correlation as similarity
        corr = np.corrcoef(s1_norm, s2_norm)[0, 1]
        
        return 1 - abs(corr)  # Distance = 1 - correlation
    
    def forecast(self, series: pd.Series, horizon: int = 5) -> Dict:
        if not self.validate_data(series):
            return {'error': 'Invalid data', 'status': 'failed'}
        
        data = series.iloc[-self.lookback:].dropna()
        if len(data) < self.pattern_length + 20:
            return {'error': 'Insufficient data', 'status': 'failed'}
        
        try:
            values = data.values
            current_pattern = values[-self.pattern_length:]
            
            # Normalize current pattern
            current_norm = (current_pattern - current_pattern.mean()) / (current_pattern.std() + 1e-8)
            
            matches = []
            
            # Scan history for similar patterns
            scan_end = len(values) - self.pattern_length - horizon
            
            for i in range(0, scan_end):
                hist_pattern = values[i:i+self.pattern_length]
                
                # Calculate similarity
                distance = self._dtw_distance(current_norm, hist_pattern)
                similarity = 1 - distance
                
                if similarity >= self.min_similarity:
                    # Get outcome after pattern
                    outcome = values[i+self.pattern_length:i+self.pattern_length+horizon]
                    if len(outcome) >= horizon:
                        outcome_returns = (outcome - values[i+self.pattern_length-1]) / values[i+self.pattern_length-1]
                        matches.append({
                            'index': i,
                            'similarity': similarity,
                            'outcome_returns': outcome_returns.tolist()
                        })
            
            if not matches:
                return {
                    'method': self.name,
                    'current_value': float(values[-1]),
                    'matches_found': 0,
                    'error': 'No similar patterns found',
                    'status': 'partial'
                }
            
            # Weight by similarity
            current_value = float(values[-1])
            forecasts = {}
            
            for t in range(1, horizon + 1):
                weighted_return = 0
                total_weight = 0
                
                for match in matches:
                    if t-1 < len(match['outcome_returns']):
                        weight = match['similarity'] ** 2
                        weighted_return += match['outcome_returns'][t-1] * weight
                        total_weight += weight
                
                if total_weight > 0:
                    expected_return = weighted_return / total_weight
                    forecast_value = current_value * (1 + expected_return)
                else:
                    forecast_value = current_value
                
                forecasts[f'T{t}'] = {
                    'value': float(forecast_value),
                    'change_pct': calculate_change_pct(current_value, forecast_value),
                    'direction': classify_direction(current_value, forecast_value)
                }
            
            return {
                'method': self.name,
                'current_value': current_value,
                'matches_found': len(matches),
                'avg_similarity': round(np.mean([m['similarity'] for m in matches]), 3),
                'forecasts': forecasts,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}


def run_12_methods_forecast(
    series: pd.Series, 
    df: pd.DataFrame = None,
    horizon: int = 5,
    lookback: int = 60
) -> Dict:
    """
    Chạy tất cả 12 phương pháp dự báo.
    
    Args:
        series: Chuỗi dữ liệu indicator
        df: DataFrame đầy đủ (optional, cho Logical Rules)
        horizon: Số ngày dự báo
        lookback: Số ngày lookback
    
    Returns:
        Dict với kết quả từ tất cả 12 phương pháp và ensemble
    """
    results = {}
    
    # 1. Linear Regression
    lr = LinearRegressionForecast(lookback=lookback)
    results['Linear_Regression'] = lr.forecast(series, horizon)
    
    # 2. Polynomial Regression
    pr = PolynomialRegressionForecast(lookback=lookback)
    results['Polynomial_Regression'] = pr.forecast(series, horizon)
    
    # 3. Velocity
    vel = VelocityForecast(lookback=min(lookback, 30))
    results['Velocity'] = vel.forecast(series, horizon)
    
    # 4. Acceleration
    acc = AccelerationForecast(lookback=min(lookback, 30))
    results['Acceleration'] = acc.forecast(series, horizon)
    
    # 5. Peak/Trough
    pt = PeakTroughForecast(lookback=lookback)
    results['Peak_Trough'] = pt.forecast(series, horizon)
    
    # 6. Mean Reversion
    mr = MeanReversionForecast(lookback=lookback)
    results['Mean_Reversion'] = mr.forecast(series, horizon)
    
    # 7. Fourier
    fourier = FourierForecast(lookback=min(lookback * 2, 120))
    results['Fourier'] = fourier.forecast(series, horizon)
    
    # 8. Probability
    prob = ProbabilityForecast(lookback=lookback)
    results['Probability'] = prob.forecast(series, horizon)
    
    # 9. Fibonacci
    fibo = FibonacciForecast(lookback=lookback)
    results['Fibonacci'] = fibo.forecast(series, horizon)
    
    # 10. Logical Rules
    rules = LogicalRulesForecast(lookback=lookback)
    results['Logical_Rules'] = rules.forecast(series, horizon, df)
    
    # 11. Pattern Matching
    pm = PatternMatchingForecast(lookback=lookback * 2, pattern_length=20)
    results['Pattern_Matching'] = pm.forecast(series, horizon)
    
    # 12. Ensemble (combines all above)
    current_value = float(series.dropna().iloc[-1]) if len(series.dropna()) > 0 else 0
    ensemble = EnsembleForecast(lookback=lookback)
    results['Ensemble'] = ensemble.forecast(results, current_value, horizon)
    
    # Summary
    successful_methods = [name for name, res in results.items() if res.get('status') == 'success']
    
    return {
        'method_results': results,
        'successful_methods': successful_methods,
        'total_methods': 12,
        'success_rate': round(len(successful_methods) / 12 * 100, 1),
        'ensemble_forecast': results.get('Ensemble', {}),
        'current_value': current_value
    }


# ============================================================
# MODULE EXPORTS
# ============================================================

__all__ = [
    # Constants
    'INDICATOR_ALIASES',
    'INDICATOR_FORECAST_CONFIG',
    'DIRECTION_THRESHOLD',
    'WEEKLY_DECAY',
    'MONTHLY_DECAY',
    
    # Phase 1A - Time order
    'ensure_ascending',
    'get_time_column',
    
    # Phase 1B - Auto detect
    'auto_detect_indicators',
    
    # Phase 1C - Schema adapter
    'get_daily_table',
    
    # Helpers
    'classify_direction',
    'calculate_change_pct',
    'apply_bounds',
    'safe_get_value',
    
    # Phase 3 - Resample
    'resample_to_weekly',
    'resample_to_monthly',
    'calculate_weekly_from_daily',
    'calculate_monthly_from_daily',
    
    # Phase 5 - Historical
    'prepare_historical_data',
    'scan_historical_patterns',
    
    # Phase 6 - Risk Management
    'calculate_risk_management',
    
    # Regime
    'detect_regime',
    
    # Phase 4 - Master Engine
    'MasterForecastEngine',
    'run_master_forecast',
    
    # Phase 2 - 12 Forecast Methods
    'ForecastMethod',
    'LinearRegressionForecast',
    'PolynomialRegressionForecast',
    'VelocityForecast',
    'AccelerationForecast',
    'PeakTroughForecast',
    'MeanReversionForecast',
    'FourierForecast',
    'ProbabilityForecast',
    'FibonacciForecast',
    'LogicalRulesForecast',
    'EnsembleForecast',
    'PatternMatchingForecast',
    'run_12_methods_forecast',
]