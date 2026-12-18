"""
LangGraph-based workflow orchestrator driven by PlannerAgent.
"""

from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.planner import PlannerAgent


class WorkflowState(TypedDict, total=False):
    """Shared state passed through the LangGraph citation workflow."""

    query: str
    top_k: int
    layout: str
    paper_id: Optional[int]
    plan: Dict[str, Any]
    strategy: str
    planned_agents: List[str]
    step_index: int
    execution_trace: List[str]
    papers: List[Dict[str, Any]]
    search_result: Dict[str, Any]
    citation_result: Dict[str, Any]
    graph_result: Dict[str, Any]
    genealogy_result: Dict[str, Any]
    visualizer_result: Dict[str, Any]
    errors: List[str]


class CitationWorkflowOrchestrator:
    """
    Compiles and runs a LangGraph StateGraph whose transitions are driven
    dynamically by PlannerAgent's execution plan.
    """

    VALID_NODES = {
        "searcher",
        "citation_extractor",
        "graph_builder",
        "genealogy_analyzer",
        "visualizer",
    }

    def __init__(
        self,
        planner: Optional[PlannerAgent] = None,
        searcher: Any = None,
        citation_extractor: Any = None,
        graph_builder: Any = None,
        genealogy_analyzer: Any = None,
        visualizer: Any = None,
    ):
        self.planner = planner or PlannerAgent()
        self.searcher = searcher
        self.citation_extractor = citation_extractor
        self.graph_builder = graph_builder
        self.genealogy_analyzer = genealogy_analyzer
        self.visualizer = visualizer
        self.graph = self._build_graph()

    def _planner_node(self, state: WorkflowState) -> WorkflowState:
        """Compute and validate the execution plan."""
        query = state.get("query", "")
        plan = self.planner.plan(query)
        if not self.planner.validate_plan(plan):
            raise ValueError(f"Invalid plan produced by PlannerAgent: {plan}")

        planned_agents = [a for a in plan["agents"] if a in self.VALID_NODES]
        metadata = plan.get("metadata", {})
        if not metadata.get("include_visualization", True):
            planned_agents = [a for a in planned_agents if a != "visualizer"]

        return {
            "plan": plan,
            "strategy": plan["strategy"],
            "planned_agents": planned_agents,
            "step_index": 0,
            "execution_trace": ["planner"],
            "errors": list(state.get("errors", [])),
        }

    def _searcher_node(self, state: WorkflowState) -> WorkflowState:
        """Execute semantic paper search."""
        trace = list(state.get("execution_trace", [])) + ["searcher"]
        step_index = state.get("step_index", 0) + 1
        errors = list(state.get("errors", []))

        if self.searcher is None:
            errors.append("searcher agent not configured")
            return {
                "step_index": step_index,
                "execution_trace": trace,
                "errors": errors,
            }

        res = self.searcher.execute(state.get("query", ""), k=state.get("top_k", 10))
        papers = res.get("papers", []) if res.get("status") == "success" else []
        return {
            "search_result": res,
            "papers": papers,
            "step_index": step_index,
            "execution_trace": trace,
            "errors": errors,
        }

    def _citation_extractor_node(self, state: WorkflowState) -> WorkflowState:
        """Extract citation mentions from retrieved papers."""
        trace = list(state.get("execution_trace", [])) + ["citation_extractor"]
        step_index = state.get("step_index", 0) + 1
        errors = list(state.get("errors", []))

        if self.citation_extractor is None:
            errors.append("citation_extractor agent not configured")
            return {
                "step_index": step_index,
                "execution_trace": trace,
                "errors": errors,
            }

        papers = state.get("papers", [])
        if not papers:
            return {
                "citation_result": {
                    "agent": "citation_extractor",
                    "num_papers": 0,
                    "total_citations": 0,
                    "unique_cited_authors": 0,
                    "papers": [],
                    "status": "skipped_no_papers",
                },
                "step_index": step_index,
                "execution_trace": trace,
                "errors": errors,
            }

        res = self.citation_extractor.execute([dict(p) for p in papers])
        return {
            "citation_result": res,
            "papers": res.get("papers", papers),
            "step_index": step_index,
            "execution_trace": trace,
            "errors": errors,
        }

    def _graph_builder_node(self, state: WorkflowState) -> WorkflowState:
        """Run graph analysis aligned with the planner's strategy."""
        trace = list(state.get("execution_trace", [])) + ["graph_builder"]
        step_index = state.get("step_index", 0) + 1
        errors = list(state.get("errors", []))

        if self.graph_builder is None:
            errors.append("graph_builder agent not configured")
            return {
                "step_index": step_index,
                "execution_trace": trace,
                "errors": errors,
            }

        strategy = state.get("strategy", "search")
        if strategy == "community":
            res = self.graph_builder.get_communities()
            res["graph_stats"] = self.graph_builder.get_graph_stats().get("stats", {})
        elif strategy == "metrics":
            res = self.graph_builder.execute()
            res["top_in_degree"] = self.graph_builder.get_top_papers(
                "in_degree", top_k=state.get("top_k", 10)
            ).get("top_papers", [])
        else:
            res = self.graph_builder.execute()

        return {
            "graph_result": res,
            "step_index": step_index,
            "execution_trace": trace,
            "errors": errors,
        }

    def _genealogy_analyzer_node(self, state: WorkflowState) -> WorkflowState:
        """Trace and verify paper genealogy for the focal paper."""
        trace = list(state.get("execution_trace", [])) + ["genealogy_analyzer"]
        step_index = state.get("step_index", 0) + 1
        errors = list(state.get("errors", []))

        if self.genealogy_analyzer is None:
            errors.append("genealogy_analyzer agent not configured")
            return {
                "step_index": step_index,
                "execution_trace": trace,
                "errors": errors,
            }

        papers = state.get("papers", [])
        target_id = state.get("paper_id")
        if target_id is None and papers:
            target_id = papers[0].get("paper_id")

        if target_id is None:
            return {
                "genealogy_result": {
                    "agent": "genealogy_analyzer",
                    "status": "skipped_no_paper_id",
                },
                "step_index": step_index,
                "execution_trace": trace,
                "errors": errors,
            }

        depth = state.get("plan", {}).get("metadata", {}).get("depth", 3)
        res = self.genealogy_analyzer.execute(int(target_id), depth=depth)
        return {
            "genealogy_result": res,
            "step_index": step_index,
            "execution_trace": trace,
            "errors": errors,
        }

    def _visualizer_node(self, state: WorkflowState) -> WorkflowState:
        """Create visualization matching the planner's strategy."""
        trace = list(state.get("execution_trace", [])) + ["visualizer"]
        step_index = state.get("step_index", 0) + 1
        errors = list(state.get("errors", []))

        if self.visualizer is None:
            errors.append("visualizer agent not configured")
            return {
                "step_index": step_index,
                "execution_trace": trace,
                "errors": errors,
            }

        strategy = state.get("strategy", "search")
        if strategy == "community":
            res = self.visualizer.create_community_graph()
        elif strategy == "metrics":
            res = self.visualizer.create_top_papers_chart(
                metric="pagerank", top_k=state.get("top_k", 10)
            )
        else:
            res = self.visualizer.create_network_graph(
                layout=state.get("layout", "spring"),
                node_color_metric="pagerank",
            )

        return {
            "visualizer_result": res,
            "step_index": step_index,
            "execution_trace": trace,
            "errors": errors,
        }

    def _route_next(self, state: WorkflowState) -> str:
        """Select the next node from the planner's ordered agent list."""
        planned = state.get("planned_agents", [])
        idx = state.get("step_index", 0)
        if idx >= len(planned):
            return END
        next_agent = planned[idx]
        if next_agent not in self.VALID_NODES:
            return END
        return next_agent

    def _build_graph(self):
        """Construct and compile the LangGraph StateGraph."""
        builder = StateGraph(WorkflowState)

        builder.add_node("planner", self._planner_node)
        builder.add_node("searcher", self._searcher_node)
        builder.add_node("citation_extractor", self._citation_extractor_node)
        builder.add_node("graph_builder", self._graph_builder_node)
        builder.add_node("genealogy_analyzer", self._genealogy_analyzer_node)
        builder.add_node("visualizer", self._visualizer_node)

        route_map = {name: name for name in self.VALID_NODES}
        route_map[END] = END

        builder.add_edge(START, "planner")
        builder.add_conditional_edges("planner", self._route_next, route_map)
        for node_name in self.VALID_NODES:
            builder.add_conditional_edges(node_name, self._route_next, route_map)

        return builder.compile()

    def run(
        self,
        query: str,
        top_k: int = 10,
        layout: str = "spring",
        paper_id: Optional[int] = None,
    ) -> WorkflowState:
        """Run the planner-driven LangGraph workflow for a query."""
        initial_state: WorkflowState = {
            "query": query,
            "top_k": top_k,
            "layout": layout,
            "paper_id": paper_id,
        }
        return self.graph.invoke(initial_state)
