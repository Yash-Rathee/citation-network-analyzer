def get_color_scheme(theme: str = 'dark') -> dict:
    """
    Get color scheme for visualizations.
    
    Args:
        theme: 'dark' or 'light'
    
    Returns:
        Dictionary with color values
    """
    if theme == 'dark':
        return {
            'primary': '#00D9FF',
            'secondary': '#FF006E',
            'accent': '#FFB703',
            'bg': '#0A0E27',
            'text': '#FFFFFF',
            'text_light': '#B0BEC5',
            'edge': '#424242',
            'node_border': '#FFFFFF',
            'colorscale': 'Viridis',
            'grid': '#1A1F36',
        }
    else:  # light
        return {
            'primary': '#1F77B4',
            'secondary': '#FF7F0E',
            'accent': '#2CA02C',
            'bg': '#F8F9FA',
            'text': '#212529',
            'text_light': '#6C757D',
            'edge': '#D3D3D3',
            'node_border': '#FFFFFF',
            'colorscale': 'Viridis',
            'grid': '#E0E0E0',
        }


def get_custom_css(theme: str = 'dark') -> str:
    """
    Get custom CSS for Streamlit app.
    
    Args:
        theme: 'dark' or 'light'
    
    Returns:
        CSS string
    """
    colors = get_color_scheme(theme)
    
    css = f"""
    <style>
    :root {{
        --primary-color: {colors['primary']};
        --secondary-color: {colors['secondary']};
        --accent-color: {colors['accent']};
        --bg-color: {colors['bg']};
        --text-color: {colors['text']};
        --text-light: {colors['text_light']};
    }}
    
    * {{
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }}
    
    body {{
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
        background-color: var(--bg-color);
        color: var(--text-color);
    }}
    
    .main-header {{
        background: linear-gradient(135deg, {colors['primary']}, {colors['secondary']});
        color: {colors['text']};
        padding: 2rem;
        border-radius: 8px;
        margin-bottom: 2rem;
    }}
    
    .main-header h1 {{
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }}
    
    .main-header p {{
        font-size: 1.1rem;
        opacity: 0.9;
    }}
    
    .card {{
        background-color: {'#1A1F36' if theme == 'dark' else '#FFFFFF'};
        border-radius: 8px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        border-left: 4px solid {colors['primary']};
        box-shadow: 0 2px 8px rgba(0, 0, 0, {'0.3' if theme == 'dark' else '0.1'});
    }}
    
    .card-title {{
        font-size: 1.3rem;
        font-weight: 600;
        color: {colors['primary']};
        margin-bottom: 0.5rem;
    }}
    
    .card-text {{
        color: {colors['text_light']};
        line-height: 1.6;
    }}
    
    .metric {{
        display: inline-block;
        background-color: {colors['primary']};
        color: {colors['text']};
        padding: 0.5rem 1rem;
        border-radius: 4px;
        margin: 0.25rem;
        font-size: 0.9rem;
    }}
    
    .metric-value {{
        font-size: 1.5rem;
        font-weight: 700;
        display: block;
    }}
    
    .metric-label {{
        font-size: 0.8rem;
        opacity: 0.8;
    }}
    
    .button {{
        background-color: {colors['primary']};
        color: {colors['text']};
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 4px;
        cursor: pointer;
        font-size: 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }}
    
    .button:hover {{
        background-color: {colors['secondary']};
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba({colors['primary']}, 0.4);
    }}
    
    .search-box {{
        background-color: {'#1A1F36' if theme == 'dark' else '#FFFFFF'};
        border: 2px solid {colors['primary']};
        padding: 0.75rem 1rem;
        border-radius: 4px;
        color: {colors['text']};
        width: 100%;
        font-size: 1rem;
        transition: border-color 0.3s ease;
    }}
    
    .search-box:focus {{
        outline: none;
        border-color: {colors['secondary']};
        box-shadow: 0 0 12px rgba({colors['primary']}, 0.3);
    }}
    
    .paper-item {{
        background-color: {'#1A1F36' if theme == 'dark' else '#F8F9FA'};
        border-radius: 4px;
        padding: 1rem;
        margin-bottom: 0.75rem;
        border-left: 3px solid {colors['accent']};
    }}
    
    .paper-title {{
        font-size: 1.1rem;
        font-weight: 600;
        color: {colors['primary']};
        margin-bottom: 0.5rem;
    }}
    
    .paper-authors {{
        font-size: 0.9rem;
        color: {colors['text_light']};
        margin-bottom: 0.3rem;
    }}
    
    .paper-meta {{
        font-size: 0.85rem;
        color: {colors['text_light']};
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
    }}
    
    .badge {{
        background-color: {colors['secondary']};
        color: {colors['text']};
        padding: 0.3rem 0.6rem;
        border-radius: 3px;
        font-size: 0.75rem;
        font-weight: 600;
    }}
    
    .divider {{
        height: 1px;
        background-color: {colors['grid']};
        margin: 1.5rem 0;
    }}
    
    .stats-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 1rem;
        margin-bottom: 1.5rem;
    }}
    
    .stat-box {{
        background-color: {'#1A1F36' if theme == 'dark' else '#FFFFFF'};
        padding: 1rem;
        border-radius: 4px;
        text-align: center;
        border-top: 3px solid {colors['primary']};
    }}
    
    .stat-value {{
        font-size: 2rem;
        font-weight: 700;
        color: {colors['primary']};
    }}
    
    .stat-label {{
        font-size: 0.9rem;
        color: {colors['text_light']};
        margin-top: 0.5rem;
    }}
    
    @media (max-width: 768px) {{
        .main-header h1 {{
            font-size: 1.8rem;
        }}
        
        .stats-grid {{
            grid-template-columns: 1fr;
        }}
    }}
    </style>
    """
    
    return css


def get_markdown_style(theme: str = 'dark') -> str:
    """Get markdown styling for display."""
    colors = get_color_scheme(theme)
    
    md = f"""
    <div style="background-color: {colors['bg']}; color: {colors['text']}; padding: 20px; border-radius: 8px;">
    """
    
    return md


def format_paper_markdown(paper: dict) -> str:
    """Format paper as markdown."""
    return f"""
    **{paper.get('title', 'Unknown')}**
    
    *{paper.get('authors', 'Unknown authors')}*
    
    📅 Published: {paper.get('published', 'N/A')}
    
    📝 {paper.get('summary', 'No summary available')[:300]}...
    
    🔗 [View on arXiv]({paper.get('url', '#')})
    """


def format_metrics_table(metrics: dict) -> str:
    """Format metrics as HTML table."""
    html = """
    <table style="width: 100%; border-collapse: collapse;">
    <tr style="background-color: #2A2F45; color: #00D9FF;">
        <th style="padding: 10px; text-align: left; border-bottom: 2px solid #00D9FF;">Metric</th>
        <th style="padding: 10px; text-align: right; border-bottom: 2px solid #00D9FF;">Value</th>
    </tr>
    """
    
    for key, value in metrics.items():
        if isinstance(value, float):
            value = f"{value:.4f}"
        
        html += f"""
        <tr style="border-bottom: 1px solid #424242;">
            <td style="padding: 10px; text-align: left;">{key.replace('_', ' ').title()}</td>
            <td style="padding: 10px; text-align: right; color: #00D9FF; font-weight: 600;">{value}</td>
        </tr>
        """
    
    html += "</table>"
    return html