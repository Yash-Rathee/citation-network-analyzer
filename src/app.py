import io

import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import config
from agents.citation_extractor import CitationExtractorAgent
from agents.genealogy_analyzer import GenealogySynthesizerAgent
from agents.graph_builder import GraphBuilderAgent
from agents.orchestrator import CitationWorkflowOrchestrator
from agents.planner import PlannerAgent
from agents.searcher import SearcherAgent
from agents.visualizer import VisualizerAgent
from core.analytics import (
    compute_bridge_papers,
    compute_disruption_index,
    compute_field_growth,
    detect_contrasting_edges,
    detect_emerging_clusters,
    detect_hybrid_communities,
    generate_reading_path,
)
from core.utils import clean_authors, format_date
from viz.network_graph import NetworkGraphVisualizer
from viz.styles import get_color_scheme, get_custom_css

# Page config
st.set_page_config(
    page_title="Citation Network Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply custom CSS
colors = get_color_scheme('dark')
st.markdown(get_custom_css('dark'), unsafe_allow_html=True)

# Initialize agents and LangGraph orchestrator (automatically falls back to data/prebuilt/)
@st.cache_resource
def init_agents():
    p_csv = str(config.PAPERS_CSV)
    e_csv = str(config.CITATION_EDGES_CSV)
    g_path = str(config.GRAPHML_PATH)
    c_path = str(config.ALL_CITATIONS_CSV)
    m_path = str(config.PAPER_METRICS_CSV)
    f_path = str(config.FAISS_INDEX_PATH)

    planner = PlannerAgent()
    searcher = SearcherAgent(papers_csv=p_csv, model_name=config.EMBEDDING_MODEL, faiss_index_path=f_path)
    citation_extractor = CitationExtractorAgent()
    graph_builder = GraphBuilderAgent(papers_csv=p_csv, edges_csv=e_csv, graphml_path=g_path)
    genealogy_analyzer = GenealogySynthesizerAgent(
        papers_csv=p_csv, edges_csv=e_csv, graphml_path=g_path, citations_csv=c_path
    )
    visualizer = VisualizerAgent(
        papers_csv=p_csv, edges_csv=e_csv, graphml_path=g_path, metrics_csv=m_path
    )
    orchestrator = CitationWorkflowOrchestrator(
        planner=planner,
        searcher=searcher,
        citation_extractor=citation_extractor,
        graph_builder=graph_builder,
        genealogy_analyzer=genealogy_analyzer,
        visualizer=visualizer,
    )
    return {
        'planner': planner,
        'searcher': searcher,
        'citation_extractor': citation_extractor,
        'graph_builder': graph_builder,
        'genealogy_analyzer': genealogy_analyzer,
        'visualizer': visualizer,
        'orchestrator': orchestrator,
    }

agents = init_agents()

def _render_genealogy_result(gen_result: dict):
    """Render grounded genealogy output and AURA-style verification details."""
    st.markdown(f"### {gen_result['paper']['title']}")
    st.caption(f"By {gen_result['paper']['authors']}")

    st.markdown("#### 📖 Grounded Genealogy Narrative")
    st.info(gen_result['narrative'])

    verification = gen_result.get('verification')
    if verification:
        score = verification.get('grounding_score', 0.0)
        is_verified = verification.get('verified', False)
        badge = "✅ Verified" if is_verified else "⚠️ Partially Verified"
        st.caption(
            f"{badge} • Grounding Score: {score:.0%} "
            f"({len(verification.get('supported_claims', []))}/{verification.get('total_claims', 0)} claims supported, "
            f"method: {verification.get('method', 'deterministic')})"
        )
        with st.expander("View AURA Claim Verification Details"):
            for item in verification.get('supported_claims', []):
                refs = ", ".join(item.get('evidence_refs', []))
                st.markdown(f"- ✅ **Supported** ({item.get('overlap', 0):.0%} overlap): {item['claim']}")
                if refs:
                    st.caption(f"  Evidence: {refs}")
            for item in verification.get('unsupported_claims', []):
                st.markdown(f"- ❌ **Filtered/Unsupported** ({item.get('reason', '')}): {item['claim']}")

    if gen_result.get('ancestors'):
        st.markdown(f"#### 👨‍👩‍👧 Cited Papers ({len(gen_result['ancestors'])})")
        for anc in gen_result['ancestors']:
            with st.container(border=True):
                st.markdown(f"**{anc['title']}**")
                st.caption(f"{anc['authors'][:60]} • {anc['published']}")
                if anc.get('citation_sentences'):
                    st.caption(f"Citation context: \"{anc['citation_sentences'][0]}\"")

    if gen_result.get('descendants'):
        st.markdown(f"#### 👶 Citing Papers ({len(gen_result['descendants'])})")
        for desc in gen_result['descendants']:
            with st.container(border=True):
                st.markdown(f"**{desc['title']}**")
                st.caption(f"{desc['authors'][:60]} • {desc['published']}")
                if desc.get('citation_sentences'):
                    st.caption(f"Citation context: \"{desc['citation_sentences'][0]}\"")

# Header
st.markdown("""
    <div style="background: linear-gradient(135deg, #00D9FF, #FF006E); padding: 2rem; border-radius: 8px; margin-bottom: 2rem;">
        <h1 style="color: white; margin: 0;">🔗 Citation Network Analyzer</h1>
        <p style="color: rgba(255,255,255,0.9); margin-top: 0.5rem;">
            Visualize research paper genealogies, trace citations, and discover research communities
        </p>
    </div>
""", unsafe_allow_html=True)

# Sidebar navigation
with st.sidebar:
    st.markdown("### 📋 Navigation")
    page = st.radio(
        "Select a feature:",
        [
            "🔍 Search Papers",
            "🧬 Paper Genealogy",
            "📊 Network Analysis",
            "📚 Reading Path & Disruption",
            "⏳ Temporal Analysis",
            "👥 Research Communities",
            "📈 Metrics Dashboard",
        ],
        key="nav"
    )
    
    st.markdown("---")
    
    st.markdown("### ⚙️ Settings & Filters")
    layout_type = st.selectbox(
        "Graph Layout",
        ["spring", "circular", "kamada_kawai"],
        help="Choose network layout algorithm"
    )
    
    top_k = st.slider(
        "Top Papers to Show",
        1, 20, 10,
        help="Number of top papers to display"
    )

    papers_all_df = agents['graph_builder'].graph.papers_df
    years_series = pd.to_datetime(papers_all_df['published'], errors='coerce').dt.year.dropna()
    min_yr = int(years_series.min()) if len(years_series) else 2014
    max_yr = int(years_series.max()) if len(years_series) else 2026
    if min_yr < max_yr:
        year_range = st.slider("Year Range", min_yr, max_yr, (min_yr, max_yr))
    else:
        year_range = (min_yr, max_yr)

    edge_filter = st.selectbox(
        "Edge Type / Stance",
        ["all", "methodology", "result", "background", "contrasting"],
        help="Filter graph edges by citation intent or NLI contrasting stance",
    )

    buf = io.BytesIO()
    nx.write_graphml(agents['graph_builder'].graph.G, buf)
    st.download_button(
        "⬇️ Export GraphML (Gephi)",
        data=buf.getvalue(),
        file_name="citation_network.graphml",
        mime="application/xml",
        use_container_width=True,
    )


# Page: Search Papers
if page == "🔍 Search Papers":
    st.markdown("### Search & Multi-Agent Workflow")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input(
            "Enter search or analysis query:",
            placeholder="e.g., transformer attention mechanism, trace genealogy of attention, detect communities",
            key="search_query"
        )
    with col2:
        search_button = st.button("🔍 Run Workflow", use_container_width=True)
    
    if search_button and query:
        with st.spinner("🔄 Running planner-driven LangGraph workflow..."):
            workflow_state = agents['orchestrator'].run(
                query,
                top_k=top_k,
                layout=layout_type,
            )

            plan = workflow_state.get('plan', {})
            trace = workflow_state.get('execution_trace', [])
            st.caption(
                f"🧭 **Strategy:** `{plan.get('strategy', 'search')}` | "
                f"**LangGraph Execution Trace:** `{' → '.join(trace)}`"
            )

            search_result = workflow_state.get('search_result', {})
            if search_result.get('status') == 'success':
                st.success(f"Found {search_result['num_results']} papers")

                # Display papers
                for i, paper in enumerate(search_result['papers'], 1):
                    with st.container(border=True):
                        col1, col2 = st.columns([3, 1])
                        
                        with col1:
                            st.markdown(f"**{i}. {paper['title']}**")
                            st.caption(f"By {clean_authors(paper['authors'])}")
                            st.caption(f"📅 {format_date(paper['published'])} | 📂 {paper['categories']}")
                            
                            with st.expander("View summary"):
                                st.write(paper['summary'])
                        
                        with col2:
                            similarity = paper.get('similarity_score', 0)
                            st.metric("Relevance", f"{similarity:.2%}")
                            if st.button("View genealogy", key=f"gen_{i}"):
                                st.session_state.selected_paper_id = paper['paper_id']
                                st.session_state.nav = "🧬 Paper Genealogy"
                                st.rerun()
            elif 'searcher' in trace:
                st.warning("No papers found. Try a different query.")

            citation_result = workflow_state.get('citation_result')
            if citation_result and citation_result.get('status') == 'success':
                st.info(
                    f"📑 Citation Extractor: {citation_result['total_citations']} mentions "
                    f"across {citation_result['num_papers']} papers "
                    f"({citation_result['unique_cited_authors']} unique cited authors)"
                )

            graph_result = workflow_state.get('graph_result')
            if graph_result and graph_result.get('status') == 'success':
                stats = graph_result.get('graph_stats') or graph_result.get('stats') or {}
                if stats:
                    st.caption(
                        f"🕸️ Graph Stats: {stats.get('num_nodes', 0)} nodes, "
                        f"{stats.get('num_edges', 0)} edges, density {stats.get('density', 0):.4f}"
                    )

            genealogy_result = workflow_state.get('genealogy_result')
            if genealogy_result and genealogy_result.get('status') == 'success':
                with st.expander("🧬 Genealogy & Verification Output", expanded=True):
                    _render_genealogy_result(genealogy_result)

            visualizer_result = workflow_state.get('visualizer_result')
            if visualizer_result and visualizer_result.get('status') == 'success':
                with st.expander("📊 Workflow Visualization", expanded=(plan.get('strategy') in {'community', 'metrics'})):
                    st.plotly_chart(visualizer_result['figure'], use_container_width=True)


# Page: Paper Genealogy
elif page == "🧬 Paper Genealogy":
    st.markdown("### Trace Paper Genealogy")

    selected_id = st.session_state.get('selected_paper_id')
    if selected_id is not None:
        with st.spinner("Analyzing selected paper genealogy..."):
            gen_result = agents['genealogy_analyzer'].execute(selected_id, depth=3)
            if gen_result['status'] == 'success':
                _render_genealogy_result(gen_result)
            else:
                st.error("Could not analyze genealogy for selected paper.")
        st.markdown("---")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input(
            "Search for a paper:",
            placeholder="Enter paper title or keywords",
            key="genealogy_query_input"
        )
    with col2:
        if st.button("Search", use_container_width=True, key="genealogy_search_btn"):
            st.session_state.genealogy_search_active = True
    
    if query and st.session_state.get('genealogy_search_active'):
        with st.spinner("Searching papers..."):
            search_result = agents['searcher'].execute(query, k=5)
            
            if search_result['status'] == 'success':
                # Select paper
                papers = search_result['papers']
                selected_paper = st.selectbox(
                    "Select a paper:",
                    range(len(papers)),
                    format_func=lambda i: papers[i]['title'][:60]
                )
                
                if st.button("Analyze genealogy"):
                    paper_id = papers[selected_paper]['paper_id']
                    
                    with st.spinner("Analyzing genealogy..."):
                        gen_result = agents['genealogy_analyzer'].execute(paper_id, depth=3)
                        
                        if gen_result['status'] == 'success':
                            _render_genealogy_result(gen_result)
                        else:
                            st.error("Could not analyze genealogy")


# Page: Network Analysis
elif page == "📊 Network Analysis":
    st.markdown("### Interactive Citation Network")

    base_graph = agents['graph_builder'].graph.G.copy()
    detect_contrasting_edges(base_graph)
    papers_df = agents['graph_builder'].graph.papers_df.copy()
    papers_df['_year'] = pd.to_datetime(papers_df['published'], errors='coerce').dt.year
    allowed_nodes = set(
        papers_df[
            (papers_df['_year'].isna())
            | ((papers_df['_year'] >= year_range[0]) & (papers_df['_year'] <= year_range[1]))
        ]['paper_id'].astype(int).tolist()
    )

    filtered_G = base_graph.subgraph(allowed_nodes).copy()
    if edge_filter != "all":
        to_remove = []
        for u, v, data in filtered_G.edges(data=True):
            if edge_filter == "contrasting":
                if data.get("nli_label") != "contrasting":
                    to_remove.append((u, v))
            elif data.get("primary_intent") != edge_filter:
                to_remove.append((u, v))
        filtered_G.remove_edges_from(to_remove)

    comm_map, modularity, comm_summaries = detect_hybrid_communities(filtered_G, papers_df)
    local_viz = NetworkGraphVisualizer(filtered_G, papers_df, agents['visualizer'].metrics_df)

    viz_option = st.tabs(["Interactive Graph (Click Nodes)", "Plotly Network", "Community Heatmap", "Top Papers", "Citation Flow"])

    with viz_option[0]:
        st.caption(f"Showing {filtered_G.number_of_nodes()} papers and {filtered_G.number_of_edges()} edges (Modularity: {modularity:.3f})")
        cy_html = local_viz.create_cytoscape_html(communities=comm_map)
        components.html(cy_html, height=620, scrolling=False)

    with viz_option[1]:
        with st.spinner("Generating network graph..."):
            fig = local_viz.create_network_graph(layout=layout_type, node_color_metric='pagerank')
            st.plotly_chart(fig, use_container_width=True)

    with viz_option[2]:
        heatmap_fig = local_viz.create_community_heatmap(comm_map)
        st.plotly_chart(heatmap_fig, use_container_width=True)

    with viz_option[3]:
        with st.spinner("Generating top papers chart..."):
            viz_result = agents['visualizer'].create_top_papers_chart(
                metric='pagerank',
                top_k=top_k
            )
            if viz_result['status'] == 'success':
                st.plotly_chart(viz_result['figure'], use_container_width=True)
            else:
                st.error(f"Error: {viz_result.get('error', 'Unknown error')}")

    with viz_option[4]:
        with st.spinner("Generating citation flow chart..."):
            viz_result = agents['visualizer'].create_citation_flow_chart()
            if viz_result['status'] == 'success':
                st.plotly_chart(viz_result['figure'], use_container_width=True)
            else:
                st.error(f"Error: {viz_result.get('error', 'Unknown error')}")


# Page: Reading Path & Disruption
elif page == "📚 Reading Path & Disruption":
    st.markdown("### Reading Path, Disruption Index (CD), & Map of Disagreement")

    topic_query = st.text_input(
        "Optional topic focus for reading path:",
        placeholder="e.g., retrieval augmented generation, self-attention",
        key="reading_path_topic",
    )
    gb = agents['graph_builder'].graph
    seed_ids = None
    if topic_query:
        s_res = agents['searcher'].execute(topic_query, k=8)
        seed_ids = [int(p['paper_id']) for p in s_res.get('papers', [])]

    path_items = generate_reading_path(gb.G, gb.papers_df, seed_paper_ids=seed_ids, k=8)
    st.markdown("#### 🧭 Recommended 8-Paper Reading Order")
    for item in path_items:
        with st.container(border=True):
            st.markdown(f"**Step {item.step}. {item.title}** ({item.published})")
            st.caption(f"{clean_authors(item.authors)} • PageRank: {item.pagerank:.4f} • Betweenness: {item.betweenness:.4f}")
            st.write(item.rationale)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 💥 Top Disruptive vs Consolidating Papers (CD Index)")
        cd = compute_disruption_index(gb.G)
        cd_rows = []
        for pid, score in sorted(cd.items(), key=lambda x: x[1], reverse=True)[:10]:
            title = gb.papers_df.loc[gb.papers_df['paper_id'] == pid, 'title'].iloc[0]
            cd_rows.append({"paper_id": pid, "title": title[:55], "CD_index": round(score, 3)})
        st.dataframe(pd.DataFrame(cd_rows), use_container_width=True, hide_index=True)

    with col_b:
        st.markdown("#### 🌉 Cross-Community Bridge Papers")
        comm_map, _, _ = detect_hybrid_communities(gb.G, gb.papers_df)
        bridges = compute_bridge_papers(gb.G, comm_map, gb.papers_df, top_k=8)
        st.dataframe(
            pd.DataFrame([
                {
                    "title": b["title"][:50],
                    "community": b["community"],
                    "linked_comms": b["connected_communities"],
                    "bridge_score": round(b["bridge_score"], 4),
                }
                for b in bridges
            ]),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### ⚡ Map of Disagreement (Contrasting Citation Edges)")
    contrasting = detect_contrasting_edges(gb.G)
    if contrasting:
        for edge in contrasting[:10]:
            src_title = gb.papers_df.loc[gb.papers_df['paper_id'] == edge['source'], 'title'].iloc[0]
            tgt_title = gb.papers_df.loc[gb.papers_df['paper_id'] == edge['target'], 'title'].iloc[0]
            st.warning(f"**{src_title}** → *{tgt_title}*: \"{edge['citation_sentence']}\"")
    else:
        st.info("No contrasting citation edges detected in the current corpus.")


# Page: Temporal Analysis
elif page == "⏳ Temporal Analysis":
    st.markdown("### Field Growth & Emerging Clusters")
    gb = agents['graph_builder'].graph
    recent_n = st.slider("Recent Window (years)", 1, 5, 2, key="temporal_recent_years")
    growth = compute_field_growth(gb.papers_df)
    if growth:
        import plotly.express as px

        gdf = pd.DataFrame(growth)
        fig_g = px.bar(gdf, x="year", y="papers", title="Papers Published per Year")
        fig_c = px.line(gdf, x="year", y="cumulative", markers=True, title="Cumulative Field Growth")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(fig_g, use_container_width=True)
        with c2:
            st.plotly_chart(fig_c, use_container_width=True)

    comm_map, _, summaries = detect_hybrid_communities(gb.G, gb.papers_df)
    emerging = detect_emerging_clusters(gb.papers_df, comm_map, recent_years=recent_n, summaries=summaries)
    if emerging:
        st.markdown("#### 🚀 Emerging Clusters (Share Growth & Burst Score)")
        st.dataframe(pd.DataFrame(emerging), use_container_width=True, hide_index=True)


# Page: Research Communities
elif page == "👥 Research Communities":
    st.markdown("### Research Communities")
    
    with st.spinner("Detecting communities..."):
        comm_result = agents['graph_builder'].get_communities()
        
        if comm_result['status'] == 'success':
            st.metric("Number of Communities", comm_result['num_communities'])
            
            # Community visualization
            with st.spinner("Generating community graph..."):
                viz_result = agents['visualizer'].create_community_graph()
                
                if viz_result['status'] == 'success':
                    st.plotly_chart(viz_result['figure'], use_container_width=True)
            
            # Community details
            communities = comm_result['communities']
            community_sizes = {}
            for paper_id, comm_id in communities.items():
                community_sizes[comm_id] = community_sizes.get(comm_id, 0) + 1
            
            st.markdown("#### Community Sizes")
            for comm_id, size in sorted(community_sizes.items(), key=lambda x: x[1], reverse=True):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(f"Community {comm_id}")
                with col2:
                    st.metric("Papers", size)
        else:
            st.error("Could not detect communities")


# Page: Metrics Dashboard
elif page == "📈 Metrics Dashboard":
    st.markdown("### Network Metrics Dashboard")
    
    with st.spinner("Computing metrics..."):
        stats = agents['graph_builder'].get_graph_stats()
        
        if stats['status'] == 'success':
            # Key metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Papers", stats['stats']['num_nodes'])
            with col2:
                st.metric("Citation Links", stats['stats']['num_edges'])
            with col3:
                st.metric("Network Density", f"{stats['stats']['density']:.4f}")
            with col4:
                is_dag = "Yes" if stats['stats']['is_dag'] else "No"
                st.metric("Is DAG", is_dag)
            
            st.markdown("---")
            
            # Top papers by metric
            tab1, tab2, tab3 = st.tabs(["PageRank", "Citation Count", "Betweenness"])
            
            with tab1:
                top_papers = agents['graph_builder'].get_top_papers('pagerank', top_k)
                if top_papers['status'] == 'success':
                    for i, paper in enumerate(top_papers['top_papers'][:5], 1):
                        st.markdown(f"**{i}. {paper['title'][:60]}...**")
                        st.caption(f"PageRank: {paper['score']:.6f}")
            
            with tab2:
                top_papers = agents['graph_builder'].get_top_papers('in_degree', top_k)
                if top_papers['status'] == 'success':
                    for i, paper in enumerate(top_papers['top_papers'][:5], 1):
                        st.markdown(f"**{i}. {paper['title'][:60]}...**")
                        st.caption(f"Citations: {int(paper['score'])}")
            
            with tab3:
                top_papers = agents['graph_builder'].get_top_papers('betweenness', top_k)
                if top_papers['status'] == 'success':
                    for i, paper in enumerate(top_papers['top_papers'][:5], 1):
                        st.markdown(f"**{i}. {paper['title'][:60]}...**")
                        st.caption(f"Betweenness: {paper['score']:.6f}")
        else:
            st.error("Could not compute metrics")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #888; font-size: 0.9rem;">
    🔗 Citation Network Analyzer | Built with Streamlit, Plotly, and NetworkX
    </div>
    """,
    unsafe_allow_html=True
)