from typing import Dict, Optional

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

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

    def create_community_heatmap(self, communities: Dict[int, int]) -> go.Figure:
        """Create a community-to-community citation count heatmap."""
        comm_ids = sorted(set(communities.values()))
        idx_map = {cid: idx for idx, cid in enumerate(comm_ids)}
        mat = np.zeros((len(comm_ids), len(comm_ids)), dtype=int)

        for u, v in self.graph.edges():
            cu = communities.get(int(u))
            cv = communities.get(int(v))
            if cu is not None and cv is not None:
                mat[idx_map[cu], idx_map[cv]] += 1

        labels = [f"Community {cid}" for cid in comm_ids]
        fig = go.Figure(
            data=go.Heatmap(
                z=mat,
                x=labels,
                y=labels,
                colorscale="Viridis",
                hovertemplate="Citing: %{y}<br>Cited: %{x}<br>Citations: %{z}<extra></extra>",
            )
        )
        fig.update_layout(
            title="<b>Community-to-Community Citation Heatmap</b>",
            xaxis_title="Cited Community",
            yaxis_title="Citing Community",
            height=500,
            plot_bgcolor=self.colors["bg"],
        )
        return fig

    def create_cytoscape_html(
        self,
        communities: Optional[Dict[int, int]] = None,
        height: int = 580,
    ) -> str:
        """
        Render an interactive Cytoscape.js graph HTML snippet where clicking a node
        displays its full abstract, authors, year, and clickable arXiv link.
        """
        import json as _json

        palette = ['#00D9FF', '#FF006E', '#FFB703', '#8AC926', '#A06CD5', '#FF6B6B', '#4ECDC4']
        elements = []
        for node in self.graph.nodes():
            nid = int(node)
            match = self.papers_df[self.papers_df['paper_id'] == nid]
            if len(match) == 0:
                continue
            row = match.iloc[0]
            cid = communities.get(nid, 0) if communities else 0
            color = palette[cid % len(palette)]
            in_deg = self.graph.in_degree(node)
            elements.append({
                "data": {
                    "id": str(nid),
                    "label": str(row['title'])[:32] + ("..." if len(str(row['title'])) > 32 else ""),
                    "title": str(row['title']),
                    "authors": str(row.get('authors', 'Unknown')),
                    "published": str(row.get('published', '')),
                    "summary": str(row.get('summary', '')),
                    "url": str(row.get('url', '')),
                    "community": cid,
                    "citations": in_deg,
                    "size": max(22, min(60, 22 + in_deg * 5)),
                    "color": color,
                }
            })

        for u, v, data in self.graph.edges(data=True):
            stance = data.get("nli_label", "neutral")
            edge_color = "#FF4D6D" if stance == "contrasting" else "#6C757D"
            elements.append({
                "data": {
                    "id": f"e_{u}_{v}",
                    "source": str(int(u)),
                    "target": str(int(v)),
                    "intent": str(data.get("primary_intent", "background")),
                    "stance": stance,
                    "color": edge_color,
                }
            })

        elements_json = _json.dumps(elements).replace("</", "<\\/")
        return f"""
        <div style="display:flex; gap:12px; font-family:sans-serif; color:#fff; background:#0A0E27; padding:10px; border-radius:8px;">
          <div id="cy" style="flex:2; height:{height}px; border:1px solid #1A1F36; border-radius:6px; background:#0D1333;"></div>
          <div id="node-panel" style="flex:1; height:{height}px; overflow-y:auto; padding:12px; border:1px solid #1A1F36; border-radius:6px; background:#12183B;">
            <h4 style="margin-top:0; color:#00D9FF;">Click a node to inspect</h4>
            <p style="color:#B0BEC5; font-size:0.9rem;">Select any paper node in the graph to read its abstract, community, citation count, and arXiv link. Red edges indicate contrasting/disagreeing citations.</p>
          </div>
        </div>
        <script src="https://unpkg.com/cytoscape@3.28.1/dist/cytoscape.min.js"></script>
        <script>
          const elements = {elements_json};
          const cy = cytoscape({{
            container: document.getElementById('cy'),
            elements: elements,
            style: [
              {{
                selector: 'node',
                style: {{
                  'label': 'data(label)',
                  'background-color': 'data(color)',
                  'width': 'data(size)',
                  'height': 'data(size)',
                  'color': '#E2E8F0',
                  'font-size': '10px',
                  'text-wrap': 'wrap',
                  'text-max-width': '90px'
                }}
              }},
              {{
                selector: 'edge',
                style: {{
                  'width': 1.8,
                  'line-color': 'data(color)',
                  'target-arrow-color': 'data(color)',
                  'target-arrow-shape': 'triangle',
                  'curve-style': 'bezier'
                }}
              }}
            ],
            layout: {{ name: 'cose', animate: false }}
          }});
          cy.on('tap', 'node', function(evt) {{
            const d = evt.target.data();
            const panel = document.getElementById('node-panel');
            panel.innerHTML = `
              <h4 style="margin-top:0; color:#00D9FF;">${{d.title}}</h4>
              <p style="font-size:0.85rem; color:#B0BEC5;"><b>Authors:</b> ${{d.authors}}</p>
              <p style="font-size:0.85rem; color:#B0BEC5;"><b>Published:</b> ${{d.published}} | <b>Community:</b> ${{d.community}} | <b>In-Citations:</b> ${{d.citations}}</p>
              <p style="font-size:0.9rem; line-height:1.45; color:#F1F5F9;">${{d.summary}}</p>
              ${{d.url ? `<p><a href="${{d.url}}" target="_blank" style="color:#00D9FF; font-weight:bold;">Open on arXiv &rarr;</a></p>` : ''}}
            `;
          }});
        </script>
        """