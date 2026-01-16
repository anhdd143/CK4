"""
INTEGRATION V4.0 - Tích hợp core_v4 với app.py
Version: 4.0

Cung cấp:
- Integration functions để kết nối core_v4 với app.py
- Export functions cho Excel/Word
- Gradio UI components
- Reporting utilities
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any

# Import core_v4
try:
    import core_v4 as c4
except ImportError:
    c4 = None
    print("Warning: core_v4 not found")

# Optional imports for export
try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils.dataframe import dataframe_to_rows
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

try:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False


# ============================================================
# INTEGRATION FUNCTIONS
# ============================================================

def run_full_analysis_v4(
    df: pd.DataFrame,
    symbol: str = "UNKNOWN",
    disabled_indicators: List[str] = None,
    include_12_methods: bool = True
) -> Dict:
    """
    Chạy phân tích đầy đủ sử dụng core_v4.
    
    Args:
        df: DataFrame với OHLCV và indicators
        symbol: Mã cổ phiếu
        disabled_indicators: List indicators bị disable
        include_12_methods: Có chạy 12 phương pháp không
    
    Returns:
        Dict với full analysis results
    """
    if c4 is None:
        return {'error': 'core_v4 not available', 'status': 'failed'}
    
    try:
        # Ensure time order
        df = c4.ensure_ascending(df)
        
        # Create engine and run
        engine = c4.MasterForecastEngine(df, disabled_indicators)
        results = engine.run_all()
        
        # Add symbol
        results['symbol'] = symbol
        
        # Run 12 methods if requested
        if include_12_methods:
            close_col = 'close' if 'close' in df.columns else 'Close'
            if close_col in df.columns:
                series = df[close_col]
                methods_results = c4.run_12_methods_forecast(series, df=df, horizon=5, lookback=60)
                results['twelve_methods'] = methods_results
        
        return results
        
    except Exception as e:
        return {
            'error': str(e),
            'status': 'failed',
            'symbol': symbol
        }


def format_daily_forecast_table(results: Dict) -> pd.DataFrame:
    """
    Format daily forecast thành DataFrame cho hiển thị.
    """
    if c4 is None:
        return pd.DataFrame()
    
    daily = c4.get_daily_table(results)
    if not daily:
        return pd.DataFrame()
    
    rows = []
    for tf in ['T0', 'T1', 'T2', 'T3', 'T4', 'T5']:
        if tf not in daily:
            continue
        
        data = daily[tf]
        if isinstance(data, dict):
            score = data.get('score', 50)
            direction = data.get('direction', 'FLAT')
            confidence = data.get('confidence', '-')
        else:
            score = data
            direction = 'UP' if score > 52 else 'DOWN' if score < 48 else 'FLAT'
            confidence = '-'
        
        # Convert direction to Vietnamese
        dir_vn = {
            'UP': '🔼 TĂNG',
            'DOWN': '🔽 GIẢM',
            'FLAT': '➡️ NGANG'
        }.get(direction, direction)
        
        rows.append({
            'Ngày': tf,
            'Điểm': f"{score:.1f}" if isinstance(score, (int, float)) else str(score),
            'Xu hướng': dir_vn,
            'Độ tin cậy': f"{confidence}%" if isinstance(confidence, (int, float)) else str(confidence)
        })
    
    return pd.DataFrame(rows)


def format_weekly_monthly_table(results: Dict) -> pd.DataFrame:
    """
    Format weekly/monthly forecast thành DataFrame.
    """
    weekly = results.get('weekly_results', {})
    monthly = results.get('monthly_results', {})
    
    rows = []
    
    # Weekly
    for w in ['W1', 'W2', 'W3', 'W4']:
        if w in weekly:
            data = weekly[w]
            dir_vn = {
                'UP': '🔼 TĂNG',
                'DOWN': '🔽 GIẢM',
                'FLAT': '➡️ NGANG'
            }.get(data.get('direction', 'FLAT'), data.get('direction', 'FLAT'))
            
            rows.append({
                'Kỳ': w,
                'Loại': 'Tuần',
                'Điểm': f"{data.get('score', 50):.1f}",
                'Xu hướng': dir_vn,
                'Độ tin cậy': f"{data.get('confidence', 50):.0f}%"
            })
    
    # Monthly
    for m in ['M1', 'M2', 'M3']:
        if m in monthly:
            data = monthly[m]
            dir_vn = {
                'UP': '🔼 TĂNG',
                'DOWN': '🔽 GIẢM',
                'FLAT': '➡️ NGANG'
            }.get(data.get('direction', 'FLAT'), data.get('direction', 'FLAT'))
            
            rows.append({
                'Kỳ': m,
                'Loại': 'Tháng',
                'Điểm': f"{data.get('score', 50):.1f}",
                'Xu hướng': dir_vn,
                'Độ tin cậy': f"{data.get('confidence', 50):.0f}%"
            })
    
    return pd.DataFrame(rows)


def format_risk_management_table(results: Dict) -> pd.DataFrame:
    """
    Format risk management info thành DataFrame.
    """
    risk = results.get('risk_management', {})
    
    if not risk or risk.get('stop_loss') is None:
        return pd.DataFrame([{
            'Thông tin': 'Không có tín hiệu giao dịch',
            'Giá trị': '-'
        }])
    
    current_price = results.get('current_close', 0)
    
    rows = [
        {'Thông tin': 'Giá hiện tại', 'Giá trị': f"{current_price:,.0f}"},
        {'Thông tin': 'Stop Loss', 'Giá trị': f"{risk.get('stop_loss', 0):,.0f}"},
        {'Thông tin': 'Take Profit 1', 'Giá trị': f"{risk.get('take_profit_1', 0):,.0f}"},
        {'Thông info': 'Take Profit 2', 'Giá trị': f"{risk.get('take_profit_2', 0):,.0f}"},
        {'Thông tin': 'Risk/Reward', 'Giá trị': f"{risk.get('risk_reward_ratio', 0):.2f}"},
        {'Thông tin': 'Khối lượng đề xuất', 'Giá trị': f"{risk.get('position_size_pct', 0)}%"},
        {'Thông tin': 'Hướng', 'Giá trị': risk.get('direction', 'N/A')},
    ]
    
    return pd.DataFrame(rows)


def format_action_recommendation(results: Dict) -> str:
    """
    Format action recommendation thành text.
    """
    action = results.get('action', {})
    
    recommendation = action.get('recommendation', 'HOLD')
    description = action.get('description', '')
    action_score = action.get('action_score', 50)
    confidence = action.get('confidence', 50)
    
    # Emoji based on recommendation
    emoji_map = {
        'STRONG_BUY': '🚀',
        'BUY': '📈',
        'HOLD': '⏸️',
        'SELL': '📉',
        'STRONG_SELL': '🔻'
    }
    
    emoji = emoji_map.get(recommendation, '❓')
    
    # Vietnamese recommendation
    vn_map = {
        'STRONG_BUY': 'MUA MẠNH',
        'BUY': 'MUA',
        'HOLD': 'GIỮ',
        'SELL': 'BÁN',
        'STRONG_SELL': 'BÁN MẠNH'
    }
    
    vn_rec = vn_map.get(recommendation, recommendation)
    
    text = f"""
## {emoji} Khuyến nghị: **{vn_rec}**

**Điểm hành động:** {action_score:.1f}/100

**Độ tin cậy:** {confidence:.0f}%

**Chi tiết:** {description}
"""
    
    # Add risk management if available
    risk = results.get('risk_management', {})
    if risk.get('stop_loss'):
        text += f"""
---
### 🎯 Quản lý rủi ro

| Chỉ số | Giá trị |
|--------|---------|
| Stop Loss | {risk.get('stop_loss', 0):,.0f} |
| Take Profit 1 | {risk.get('take_profit_1', 0):,.0f} |
| Take Profit 2 | {risk.get('take_profit_2', 0):,.0f} |
| Risk/Reward | {risk.get('risk_reward_ratio', 0):.2f} |
"""
    
    return text


def format_12_methods_summary(results: Dict) -> str:
    """
    Format 12 methods results thành markdown.
    """
    twelve = results.get('twelve_methods', {})
    if not twelve:
        return "Không có dữ liệu 12 phương pháp"
    
    successful = twelve.get('successful_methods', [])
    success_rate = twelve.get('success_rate', 0)
    
    text = f"""
## 📊 Kết quả 12 Phương pháp Dự báo

**Thành công:** {len(successful)}/12 phương pháp ({success_rate}%)

### Dự báo Ensemble (Tổng hợp)
"""
    
    ensemble = twelve.get('ensemble_forecast', {})
    if ensemble.get('forecasts'):
        text += "\n| Ngày | Giá trị | Thay đổi | Xu hướng |\n"
        text += "|------|---------|----------|----------|\n"
        
        for tf in ['T1', 'T2', 'T3', 'T4', 'T5']:
            fc = ensemble['forecasts'].get(tf, {})
            value = fc.get('value', 0)
            change = fc.get('change_pct', 0)
            direction = fc.get('direction', 'FLAT')
            
            dir_emoji = '🔼' if direction == 'UP' else '🔽' if direction == 'DOWN' else '➡️'
            
            text += f"| {tf} | {value:.2f} | {change:+.2f}% | {dir_emoji} {direction} |\n"
    
    # Add method details
    method_results = twelve.get('method_results', {})
    if method_results:
        text += "\n### Chi tiết từng phương pháp\n\n"
        
        for method_name, result in method_results.items():
            status = result.get('status', 'failed')
            if status == 'success':
                r2 = result.get('r2', '-')
                reliable = result.get('reliable', True)
                reliability = '✅' if reliable else '⚠️'
                
                if r2 != '-':
                    text += f"- **{method_name}**: R²={r2:.3f} {reliability}\n"
                else:
                    text += f"- **{method_name}**: ✅ Thành công\n"
            else:
                text += f"- **{method_name}**: ❌ {result.get('error', 'Failed')}\n"
    
    return text


# ============================================================
# EXPORT FUNCTIONS - EXCEL
# ============================================================

def export_to_excel_v4(
    results: Dict,
    output_path: str = None,
    symbol: str = "UNKNOWN"
) -> str:
    """
    Export analysis results to Excel file.
    
    Args:
        results: Analysis results from run_full_analysis_v4
        output_path: Output file path (optional)
        symbol: Stock symbol
    
    Returns:
        Path to created Excel file
    """
    if not HAS_OPENPYXL:
        return "Error: openpyxl not installed"
    
    if output_path is None:
        output_path = f"./output/{symbol}_analysis_v4_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    wb = openpyxl.Workbook()
    
    # Styles
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    
    up_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
    down_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
    
    # Sheet 1: Summary
    ws_summary = wb.active
    ws_summary.title = "Tổng quan"
    
    summary_data = [
        ["HỆ THỐNG PHÂN TÍCH KỸ THUẬT V4.0"],
        [""],
        ["Mã cổ phiếu:", symbol],
        ["Ngày phân tích:", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        [""],
        ["KẾT QUẢ PHÂN TÍCH"],
        [""],
    ]
    
    # Add action
    action = results.get('action', {})
    summary_data.append(["Khuyến nghị:", action.get('recommendation', 'HOLD')])
    summary_data.append(["Điểm hành động:", f"{action.get('action_score', 50):.1f}"])
    summary_data.append(["Độ tin cậy:", f"{action.get('confidence', 50):.0f}%"])
    summary_data.append(["Mô tả:", action.get('description', '')])
    
    # Regime
    regime = results.get('regime', {})
    summary_data.append([""])
    summary_data.append(["REGIME THỊ TRƯỜNG"])
    summary_data.append(["Regime:", regime.get('regime', 'NORMAL')])
    summary_data.append(["Sub-regime:", regime.get('sub_regime', '-')])
    
    for row in summary_data:
        ws_summary.append(row)
    
    # Sheet 2: Daily Forecast
    ws_daily = wb.create_sheet("Dự báo ngày")
    daily_df = format_daily_forecast_table(results)
    
    if not daily_df.empty:
        # Headers
        for col_idx, col_name in enumerate(daily_df.columns, 1):
            cell = ws_daily.cell(row=1, column=col_idx, value=col_name)
            cell.font = header_font
            cell.fill = header_fill
        
        # Data
        for row_idx, row in enumerate(daily_df.values, 2):
            for col_idx, value in enumerate(row, 1):
                cell = ws_daily.cell(row=row_idx, column=col_idx, value=value)
                
                # Color based on direction
                if 'TĂNG' in str(value):
                    cell.fill = up_fill
                elif 'GIẢM' in str(value):
                    cell.fill = down_fill
    
    # Sheet 3: Weekly/Monthly
    ws_wm = wb.create_sheet("Tuần-Tháng")
    wm_df = format_weekly_monthly_table(results)
    
    if not wm_df.empty:
        for col_idx, col_name in enumerate(wm_df.columns, 1):
            cell = ws_wm.cell(row=1, column=col_idx, value=col_name)
            cell.font = header_font
            cell.fill = header_fill
        
        for row_idx, row in enumerate(wm_df.values, 2):
            for col_idx, value in enumerate(row, 1):
                cell = ws_wm.cell(row=row_idx, column=col_idx, value=value)
                if 'TĂNG' in str(value):
                    cell.fill = up_fill
                elif 'GIẢM' in str(value):
                    cell.fill = down_fill
    
    # Sheet 4: Risk Management
    ws_risk = wb.create_sheet("Quản lý rủi ro")
    risk_df = format_risk_management_table(results)
    
    if not risk_df.empty:
        for col_idx, col_name in enumerate(risk_df.columns, 1):
            cell = ws_risk.cell(row=1, column=col_idx, value=col_name)
            cell.font = header_font
            cell.fill = header_fill
        
        for row_idx, row in enumerate(risk_df.values, 2):
            for col_idx, value in enumerate(row, 1):
                ws_risk.cell(row=row_idx, column=col_idx, value=value)
    
    # Sheet 5: Indicators
    ws_ind = wb.create_sheet("Chỉ báo")
    indicator_status = results.get('indicator_status', {})
    found = indicator_status.get('found', {})
    
    ws_ind.cell(row=1, column=1, value="Chỉ báo").font = header_font
    ws_ind.cell(row=1, column=2, value="Cột dữ liệu").font = header_font
    ws_ind.cell(row=1, column=3, value="Trạng thái").font = header_font
    
    row_idx = 2
    for ind_name, col_name in found.items():
        ws_ind.cell(row=row_idx, column=1, value=ind_name)
        ws_ind.cell(row=row_idx, column=2, value=col_name)
        ws_ind.cell(row=row_idx, column=3, value="✅ Có sẵn")
        row_idx += 1
    
    # Auto-adjust column widths
    for ws in wb.worksheets:
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            ws.column_dimensions[column_letter].width = adjusted_width
    
    # Save
    wb.save(output_path)
    return output_path


# ============================================================
# EXPORT FUNCTIONS - WORD
# ============================================================

def export_to_word_v4(
    results: Dict,
    output_path: str = None,
    symbol: str = "UNKNOWN"
) -> str:
    """
    Export analysis results to Word document.
    
    Args:
        results: Analysis results from run_full_analysis_v4
        output_path: Output file path (optional)
        symbol: Stock symbol
    
    Returns:
        Path to created Word file
    """
    if not HAS_DOCX:
        return "Error: python-docx not installed"
    
    if output_path is None:
        output_path = f"./output/{symbol}_analysis_v4_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    doc = Document()
    
    # Title
    title = doc.add_heading(f'BÁO CÁO PHÂN TÍCH KỸ THUẬT - {symbol}', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # Info
    doc.add_paragraph(f"Ngày phân tích: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    doc.add_paragraph(f"Phiên bản: 4.0")
    doc.add_paragraph("")
    
    # Section 1: Recommendation
    doc.add_heading('1. KHUYẾN NGHỊ HÀNH ĐỘNG', level=1)
    
    action = results.get('action', {})
    rec_para = doc.add_paragraph()
    rec_para.add_run(f"Khuyến nghị: ").bold = True
    rec_para.add_run(action.get('recommendation', 'HOLD'))
    
    doc.add_paragraph(f"Điểm hành động: {action.get('action_score', 50):.1f}/100")
    doc.add_paragraph(f"Độ tin cậy: {action.get('confidence', 50):.0f}%")
    doc.add_paragraph(f"Chi tiết: {action.get('description', '')}")
    
    # Section 2: Daily Forecast
    doc.add_heading('2. DỰ BÁO NGÀY (T0-T5)', level=1)
    
    daily_df = format_daily_forecast_table(results)
    if not daily_df.empty:
        table = doc.add_table(rows=len(daily_df)+1, cols=len(daily_df.columns))
        table.style = 'Table Grid'
        
        # Header
        for col_idx, col_name in enumerate(daily_df.columns):
            table.cell(0, col_idx).text = col_name
        
        # Data
        for row_idx, row in enumerate(daily_df.values):
            for col_idx, value in enumerate(row):
                table.cell(row_idx + 1, col_idx).text = str(value)
    
    # Section 3: Weekly/Monthly
    doc.add_heading('3. DỰ BÁO TUẦN/THÁNG', level=1)
    
    wm_df = format_weekly_monthly_table(results)
    if not wm_df.empty:
        table = doc.add_table(rows=len(wm_df)+1, cols=len(wm_df.columns))
        table.style = 'Table Grid'
        
        for col_idx, col_name in enumerate(wm_df.columns):
            table.cell(0, col_idx).text = col_name
        
        for row_idx, row in enumerate(wm_df.values):
            for col_idx, value in enumerate(row):
                table.cell(row_idx + 1, col_idx).text = str(value)
    
    # Section 4: Risk Management
    doc.add_heading('4. QUẢN LÝ RỦI RO', level=1)
    
    risk = results.get('risk_management', {})
    if risk.get('stop_loss'):
        doc.add_paragraph(f"Stop Loss: {risk.get('stop_loss', 0):,.0f}")
        doc.add_paragraph(f"Take Profit 1: {risk.get('take_profit_1', 0):,.0f}")
        doc.add_paragraph(f"Take Profit 2: {risk.get('take_profit_2', 0):,.0f}")
        doc.add_paragraph(f"Risk/Reward Ratio: {risk.get('risk_reward_ratio', 0):.2f}")
        doc.add_paragraph(f"Khối lượng đề xuất: {risk.get('position_size_pct', 0)}% tài khoản")
    else:
        doc.add_paragraph("Không có tín hiệu giao dịch cụ thể.")
    
    # Section 5: Market Regime
    doc.add_heading('5. REGIME THỊ TRƯỜNG', level=1)
    
    regime = results.get('regime', {})
    doc.add_paragraph(f"Regime: {regime.get('regime', 'NORMAL')}")
    doc.add_paragraph(f"Sub-regime: {regime.get('sub_regime', '-')}")
    doc.add_paragraph(f"Độ tin cậy: {regime.get('confidence', 50):.0f}%")
    
    details = regime.get('details', {})
    if details.get('reason'):
        doc.add_paragraph(f"Chi tiết: {details['reason']}")
    
    # Section 6: Pattern Scan
    doc.add_heading('6. PHÂN TÍCH PATTERN LỊCH SỬ', level=1)
    
    pattern = results.get('pattern_scan', {})
    if pattern.get('total_matches', 0) > 0:
        doc.add_paragraph(f"Số pattern tương tự: {pattern['total_matches']}")
        doc.add_paragraph(f"Dự đoán: {pattern.get('prediction', 'FLAT')}")
        doc.add_paragraph(f"Lợi nhuận kỳ vọng: {pattern.get('expected_return', 0)}%")
        doc.add_paragraph(f"Tỉ lệ tăng: {pattern.get('up_ratio', 0)}%")
        doc.add_paragraph(f"Tỉ lệ giảm: {pattern.get('down_ratio', 0)}%")
    else:
        doc.add_paragraph("Không tìm thấy pattern tương tự trong lịch sử.")
    
    # Section 7: Indicator Status
    doc.add_heading('7. TRẠNG THÁI CHỈ BÁO', level=1)
    
    indicator_status = results.get('indicator_status', {})
    doc.add_paragraph(f"Số chỉ báo tìm thấy: {indicator_status.get('total_found', 0)}")
    doc.add_paragraph(f"Độ phủ: {indicator_status.get('coverage', 0)}%")
    
    # Save
    doc.save(output_path)
    return output_path


# ============================================================
# GRADIO INTEGRATION
# ============================================================

def create_analysis_markdown(results: Dict, symbol: str = "UNKNOWN") -> str:
    """
    Create full analysis markdown for Gradio display.
    """
    if results.get('status') == 'failed':
        return f"## ❌ Lỗi phân tích\n\n{results.get('error', 'Unknown error')}"
    
    md = f"""
# 📊 KẾT QUẢ PHÂN TÍCH - {symbol}

**Ngày:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Phiên bản:** V4.0

---

{format_action_recommendation(results)}

---

## 📅 Dự báo theo ngày (T0-T5)

"""
    
    # Daily table
    daily_df = format_daily_forecast_table(results)
    if not daily_df.empty:
        md += daily_df.to_markdown(index=False)
    
    md += "\n\n---\n\n## 📆 Dự báo Tuần/Tháng\n\n"
    
    wm_df = format_weekly_monthly_table(results)
    if not wm_df.empty:
        md += wm_df.to_markdown(index=False)
    
    # Regime
    regime = results.get('regime', {})
    md += f"""

---

## 🌐 Regime Thị trường

| Thông tin | Giá trị |
|-----------|---------|
| Regime | {regime.get('regime', 'NORMAL')} |
| Sub-regime | {regime.get('sub_regime', '-')} |
| Độ tin cậy | {regime.get('confidence', 50):.0f}% |

"""
    
    # 12 methods
    if results.get('twelve_methods'):
        md += format_12_methods_summary(results)
    
    # Indicator status
    indicator_status = results.get('indicator_status', {})
    md += f"""

---

## 📈 Trạng thái Chỉ báo

- **Số chỉ báo tìm thấy:** {indicator_status.get('total_found', 0)}
- **Độ phủ:** {indicator_status.get('coverage', 0)}%
- **Chỉ báo có sẵn:** {', '.join(indicator_status.get('found', {}).keys())[:100]}...

"""
    
    return md


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, str]:
    """
    Validate input DataFrame.
    
    Returns:
        (is_valid, message)
    """
    if df is None:
        return False, "DataFrame is None"
    
    if len(df) == 0:
        return False, "DataFrame is empty"
    
    if len(df) < 30:
        return False, f"Cần ít nhất 30 dòng dữ liệu (hiện có {len(df)})"
    
    # Check for close column
    close_cols = ['close', 'Close', 'CLOSE']
    has_close = any(col in df.columns for col in close_cols)
    if not has_close:
        return False, "Không tìm thấy cột giá đóng cửa (close)"
    
    return True, "OK"


def get_available_indicators_list(df: pd.DataFrame) -> List[str]:
    """
    Get list of available indicators in DataFrame.
    """
    if c4 is None:
        return []
    
    status = c4.auto_detect_indicators(df)
    return list(status.get('found', {}).keys())


# ============================================================
# MODULE EXPORTS
# ============================================================

__all__ = [
    # Integration
    'run_full_analysis_v4',
    
    # Formatting
    'format_daily_forecast_table',
    'format_weekly_monthly_table',
    'format_risk_management_table',
    'format_action_recommendation',
    'format_12_methods_summary',
    'create_analysis_markdown',
    
    # Export
    'export_to_excel_v4',
    'export_to_word_v4',
    
    # Helpers
    'validate_dataframe',
    'get_available_indicators_list',
]
