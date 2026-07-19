import streamlit as st
import pandas as pd
from agents.planner import PlannerAgent
from agents.searcher import SearcherAgent
from agents.citation_extractor import CitationExtractorAgent
from agents.graph_builder import GraphBuilderAgent
from agents.genealogy_analyzer import GenealogySynthesizerAgent
from agents.visualizer import VisualizerAgent
from core.utils import clean_title, clean_authors, format_date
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

# Initialize agents
@st.cache_resource
def init_agents():
    return {
        'planner': PlannerAgent(),
        'searcher': SearcherAgent(),
        'citation_extractor': CitationExtractorAgent(),
        'graph_builder': GraphBuilderAgent(),
        'genealogy_analyzer': GenealogySynthesizerAgent(),
        'visualizer': VisualizerAgent(),
    }

agents = init_agents()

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
        ["🔍 Search Papers", "🧬 Paper Genealogy", "📊 Network Analysis", "👥 Research Communities", "📈 Metrics Dashboard"],
        key="nav"
    )
    
    st.markdown("---")
    
    st.markdown("### ⚙️ Settings")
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


# Page: Search Papers
if page == "🔍 Search Papers":
    st.markdown("### Search for Papers")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input(
            "Enter search query:",
            placeholder="e.g., transformer attention mechanism, neural networks",
            key="search_query"
        )
    with col2:
        search_button = st.button("🔍 Search", use_container_width=True)
    
    if search_button and query:
        with st.spinner("🔄 Searching papers..."):
            # Plan workflow
            plan = agents['planner'].plan(query)
            
            # Execute search
            search_result = agents['searcher'].execute(query, k=top_k)
            
            if search_result['status'] == 'success':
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
                                st.rerun()
            else:
                st.warning("No papers found. Try a different query.")


# Page: Paper Genealogy
elif page == "🧬 Paper Genealogy":
    st.markdown("### Trace Paper Genealogy")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input(
            "Search for a paper:",
            placeholder="Enter paper title or keywords",
            key="genealogy_search"
        )
    with col2:
        if st.button("Search", use_container_width=True):
            st.session_state.genealogy_search = True
    
    if query and st.session_state.get('genealogy_search'):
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
                            st.markdown(f"### {gen_result['paper']['title']}")
                            st.caption(f"By {gen_result['paper']['authors']}")
                            
                            # Narrative
                            st.markdown("#### 📖 Genealogy Narrative")
                            st.info(gen_result['narrative'])
                            
                            # Ancestors
                            if gen_result['ancestors']:
                                st.markdown(f"#### 👨‍👩‍👧 Cited Papers ({len(gen_result['ancestors'])})")
                                for anc in gen_result['ancestors']:
                                    with st.container(border=True):
                                        st.markdown(f"**{anc['title']}**")
                                        st.caption(f"{anc['authors'][:60]} • {anc['published']}")
                            
                            # Descendants
                            if gen_result['descendants']:
                                st.markdown(f"#### 👶 Citing Papers ({len(gen_result['descendants'])})")
                                for desc in gen_result['descendants']:
                                    with st.container(border=True):
                                        st.markdown(f"**{desc['title']}**")
                                        st.caption(f"{desc['authors'][:60]} • {desc['published']}")
                        else:
                            st.error("Could not analyze genealogy")


# Page: Network Analysis
elif page == "📊 Network Analysis":
    st.markdown("### Citation Network Visualization")
    
    viz_option = st.tabs(["Network Graph", "Top Papers", "Citation Flow"])
    
    with viz_option[0]:
        with st.spinner("Generating network graph..."):
            viz_result = agents['visualizer'].create_network_graph(
                layout=layout_type,
                node_color_metric='pagerank'
            )
            
            if viz_result['status'] == 'success':
                st.plotly_chart(viz_result['figure'], use_container_width=True)
            else:
                st.error(f"Error: {viz_result.get('error', 'Unknown error')}")
    
    with viz_option[1]:
        with st.spinner("Generating top papers chart..."):
            viz_result = agents['visualizer'].create_top_papers_chart(
                metric='pagerank',
                top_k=top_k
            )
            
            if viz_result['status'] == 'success':
                st.plotly_chart(viz_result['figure'], use_container_width=True)
            else:
                st.error(f"Error: {viz_result.get('error', 'Unknown error')}")
    
    with viz_option[2]:
        with st.spinner("Generating citation flow chart..."):
            viz_result = agents['visualizer'].create_citation_flow_chart()
            
            if viz_result['status'] == 'success':
                st.plotly_chart(viz_result['figure'], use_container_width=True)
            else:
                st.error(f"Error: {viz_result.get('error', 'Unknown error')}")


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