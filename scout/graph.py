from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from . import nodes as n
from .state import ScoutState


def build_graph():
    g = StateGraph(ScoutState)
    for name, fn in [("intake", n.intake), ("check_clarity", n.check_clarity), ("clarify", n.clarify),
                     ("plan_search", n.plan_search), ("approve_plan", n.approve_plan),
                     ("fetch_postings", n.fetch_postings), ("dedupe_filter", n.dedupe_filter),
                     ("broaden", n.broaden), ("analyse_batch", n.analyse_batch),
                     ("merge_stats", n.merge_stats), ("write_brief", n.write_brief)]:
        g.add_node(name, fn)

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    g.add_conditional_edges("check_clarity", n.route_clarity, {"clarify": "clarify", "plan_search": "plan_search"})
    g.add_edge("clarify", "check_clarity")               # re-check the answers (vague answer -> ask again, capped)
    g.add_edge("plan_search", "approve_plan")
    g.add_edge("approve_plan", "fetch_postings")
    g.add_edge("fetch_postings", "dedupe_filter")
    g.add_conditional_edges("dedupe_filter", n.route_after_fetch)   # -> "broaden" | "write_brief" | [Send(...)]
    g.add_edge("broaden", "fetch_postings")
    g.add_edge("analyse_batch", "merge_stats")
    g.add_edge("merge_stats", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=MemorySaver(), store=InMemoryStore())
