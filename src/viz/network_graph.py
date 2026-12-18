import networkx as nx
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from .styles import get_color_scheme


class NetworkGraphVisualizer:
    """
    Create interactive network visualizations using Plotly.
    """
    
    def __init__(self, graph: nx.DiGraph, papers_df: pd.DataFrame, 
                 metrics_df: pd.DataFrame = None):
        """
        Initialize visualizer.
        
        Args:
            graph: NetworkX directed graph
            papers_df: Papers dataframe
            metrics_df: Paper metrics dataframe (optional)
        """
        self.graph = graph
        self.papers_df = papers_df
        self.metrics_df = metrics_df
        self.colors = get_color_scheme()
    
    def create_network_graph(self, layout: str = 'spring', 
                            k: float = 0.5,
                            node_size_metric: str = 'in_degree',
                            node_color_metric: str = 'pagerank',
                            height: int = 700) -> go.Figure:
        """
        Create interactive network graph visualization.
        
        Args:
            layout: 'spring', 'circular', 'kamada_kawai'
            k: Spring layout parameter
            node_size_metric: Metric for node size
            node_color_metric: Metric for node color
            height: Figure height in pixels
        
        Returns:
            Plotly figure
        """
        # Compute layout
        if layout == 'spring':
            pos = nx.spring_layout(self.graph, k=k, iterations=50, seed=42)
        elif layout == 'circular':
            pos = nx.circular_layout(self.graph)
        elif layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(self.graph)
        else:
            pos = nx.spring_layout(self.graph, k=k, iterations=50, seed=42)
        
        # Create edge trace
        edge_x = []
        edge_y = []
        edge_hover = []
        
        for edge in self.graph.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.append(x0)
            edge_x.append(x1)
            edge_x.append(None)
            edge_y.append(y0)
            edge_y.append(y1)
            edge_y.append(None)
            
            source_paper = self.papers_df[self.papers_df['paper_id'] == int(edge[0])]
            target_paper = self.papers_df[self.papers_df['paper_id'] == int(edge[1])]
            
            if len(source_paper) > 0 and len(target_paper) > 0:
                edge_hover.append(
                    f"{source_paper.iloc[0]['title'][:40]} → {target_paper.iloc[0]['title'][:40]}"
                )
        
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            mode='lines',
            line=dict(width=0.5, color=self.colors['edge']),
            hoverinfo='none',
            showlegend=False
        )
        
        # Create node trace
        node_x = []
        node_y = []
        node_color = []
        node_size = []
        node_text = []
        node_ids = []
        
        for node in self.graph.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            node_ids.append(node)
            
            paper_id = int(node)
            paper = self.papers_df[self.papers_df['paper_id'] == paper_id]
            
            if len(paper) == 0:
                continue
            
            paper = paper.iloc[0]
            
            # Compute metrics
            in_degree = self.graph.in_degree(node)
            
            # Size
            if node_size_metric == 'in_degree':
                size = max(10, min(50, in_degree * 2 + 10))
            else:
                size = 20
            node_size.append(size)
            
            # Color
            if self.metrics_df is not None:
                metrics = self.metrics_df[self.metrics_df['paper_id'] == paper_id]
                if len(metrics) > 0 and node_color_metric in metrics.columns:
                    node_color.append(metrics.iloc[0][node_color_metric])
                else:
                    node_color.append(in_degree)
            else:
                node_color.append(in_degree)
            
            # Hover text
            hover_text = f"<b>{paper['title'][:60]}...</b><br>"
            hover_text += f"<b>ID:</b> {paper_id}<br>"
            hover_text += f"<b>Citations:</b> {in_degree}<br>"
            hover_text += f"<b>Published:</b> {paper['published']}"
            node_text.append(hover_text)
        
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers',
            hoverinfo='text',
            text=node_text,
            marker=dict(
                showscale=True,
                color=node_color,
                size=node_size,
                colorscale=self.colors['colorscale'],
                colorbar=dict(
                    thickness=15,
                    title=dict(
                        text=node_color_metric.replace('_', '<br>'),
                        side='right',
                    ),
                    xanchor='left',
                ),
                line=dict(width=2, color=self.colors['node_border'])
            )
        )
        
        # Create figure
        fig = go.Figure(
            data=[edge_trace, node_trace],
            layout=go.Layout(
                title=dict(
                    text=f'<b>Citation Network Graph</b><br><sub>Node size: {node_size_metric} | Color: {node_color_metric}</sub>',
                    font=dict(size=16),
                ),
                showlegend=False,
                hovermode='closest',
                margin=dict(b=20, l=5, r=5, t=40),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                plot_bgcolor=self.colors['bg'],
                height=height,
            )
        )
        
        return fig
    
    def create_top_papers_chart(self, metric: str = 'pagerank', 
                                top_k: int = 15) -> go.Figure:
        """
        Create bar chart of top papers by metric.
        
        Args:
            metric: Metric to sort by ('pagerank', 'in_degree')
            top_k: Number of top papers
        
        Returns:
            Plotly figure
        """
        if self.metrics_df is None:
            raise ValueError("Metrics dataframe required")
        
        top_papers = self.metrics_df.nlargest(top_k, metric)
        
        fig = go.Figure(data=[
            go.Bar(
                x=top_papers[metric],
                y=top_papers['title'].str[:50],
                orientation='h',
                marker=dict(color=top_papers[metric], colorscale='Viridis'),
                text=top_papers[metric].round(4),
                textposition='outside',
                hovertemplate='<b>%{y}</b><br>' + metric + ': %{x:.4f}<extra></extra>'
            )
        ])
        
        fig.update_layout(
            title=f'<b>Top {top_k} Papers by {metric}</b>',
            xaxis_title=metric.replace('_', ' ').title(),
            yaxis_title='Paper Title',
            height=600,
            plot_bgcolor=self.colors['bg'],
            showlegend=False
        )
        
        return fig
    
    def create_community_graph(self, communities: Dict[int, int]) -> go.Figure:
        """
        Create network graph colored by community.
        
        Args:
            communities: Dictionary mapping paper_id -> community_id
        
        Returns:
            Plotly figure
        """
        pos = nx.spring_layout(self.graph, k=0.5, iterations=50, seed=42)
        
        # Create edge trace (gray)
        edge_x = []
        edge_y = []
        for edge in self.graph.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]
        
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            mode='lines',
            line=dict(width=0.5, color='#ccc'),
            hoverinfo='none',
            showlegend=False
        )
        
        # Create node trace colored by community
        node_x = []
        node_y = []
        node_color = []
        node_text = []
        
        color_map = {}
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F']
        
        for node in self.graph.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            
            comm_id = communities.get(int(node), -1)
            if comm_id not in color_map:
                color_map[comm_id] = colors[len(color_map) % len(colors)]
            
            node_color.append(color_map[comm_id])
            
            paper = self.papers_df[self.papers_df['paper_id'] == int(node)]
            if len(paper) > 0:
                hover_text = f"<b>{paper.iloc[0]['title'][:50]}...</b><br>Community: {comm_id}"
                node_text.append(hover_text)
        
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers',
            hoverinfo='text',
            text=node_text,
            marker=dict(
                color=node_color,
                size=12,
                line=dict(width=2, color='white')
            )
        )
        
        fig = go.Figure(data=[edge_trace, node_trace],
                       layout=go.Layout(
                           title='<b>Citation Network - Research Communities</b>',
                           showlegend=False,
                           hovermode='closest',
                           margin=dict(b=20, l=5, r=5, t=40),
                           xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           plot_bgcolor=self.colors['bg'],
                           height=700
                       ))
        
        return fig
    
    def create_citation_flow_chart(self, citation_flows: pd.DataFrame) -> go.Figure:
        """Create histogram of citation year gaps."""
        year_gaps = citation_flows['year_gap'].value_counts().sort_index()
        
        fig = go.Figure(data=[
            go.Bar(
                x=year_gaps.index,
                y=year_gaps.values,
                marker=dict(color=self.colors['primary']),
                text=year_gaps.values,
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title='<b>Citation Year Gap Distribution</b><br><sub>How old are typically cited papers?</sub>',
            xaxis_title='Year Gap (How many years apart)',
            yaxis_title='Number of Citations',
            height=500,
            plot_bgcolor=self.colors['bg'],
            showlegend=False
        )
        
        return fig