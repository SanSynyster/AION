from unittest.mock import Mock

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from aion.agent import AGENT_POLICY
from aion.graph_agent import initialize_agent_question
from aion.research_agent import RESEARCH_AGENT_POLICY, build_research_agent
from aion.retrieval import RetrievalNetworkError, SearchResponse, SearchResult


class FakeProvider:
    def __init__(self, provider, results=None, error=None):
        self.provider = provider
        self.results = results or []
        self.error = error
        self.calls = []
        self.closed = False

    def search(self, request):
        self.calls.append(request)
        if self.error:
            raise self.error
        return SearchResponse(
            provider=self.provider,
            query=request.query,
            requested_limit=request.limit,
            results=tuple(self.results),
        )

    def close(self):
        self.closed = True


def sr(provider, source_id, title):
    return SearchResult(
        provider=provider,
        source_id=source_id,
        title=title,
        source_url=f"https://example.org/{source_id}",
        excerpt="retrieved summary",
        excerpt_type="search_snippet" if provider == "wikipedia" else "abstract",
        provider_metadata={"private_marker": "synthetic-secret"},
    )


def call(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def scripted(*responses):
    seen = {"contexts": [], "tools": []}
    iterator = iter(responses)
    model = Mock(spec=BaseChatModel)

    def bind(tools):
        seen["tools"] = list(tools)

        def respond(context):
            seen["contexts"].append(list(context))
            return next(iterator)

        return RunnableLambda(respond)

    model.bind_tools.side_effect = bind
    return model, seen


def execute(question, providers, *responses, tool_budget=10):
    model, seen = scripted(*responses)
    runtime = build_research_agent(
        model, wikipedia_provider=providers[0], scholarly_provider=providers[1]
    )
    result = runtime.graph.invoke({"question": question, "max_tool_calls": tool_budget})
    return result, seen, runtime


def test_original_policy_default_is_unchanged_and_research_policy_is_separate():
    assert (
        initialize_agent_question({"question": "q"})["messages"][0].content
        == AGENT_POLICY
    )
    assert RESEARCH_AGENT_POLICY.startswith(AGENT_POLICY.strip())
    assert "candidate" in RESEARCH_AGENT_POLICY
    assert (
        initialize_agent_question(
            {"question": "q"}, system_policy=RESEARCH_AGENT_POLICY
        )["messages"][0].content
        == RESEARCH_AGENT_POLICY
    )


def test_direct_answer_and_numerical_tool_still_work():
    wiki, oa = FakeProvider("wikipedia"), FakeProvider("openalex")
    direct, direct_seen, runtime = execute(
        "explain", (wiki, oa), AIMessage(content="Direct answer.")
    )
    assert direct["status"] == "completed" and direct["tool_calls"] == 0
    assert direct_seen["contexts"][0][0].content == RESEARCH_AGENT_POLICY
    runtime.close()
    numerical, _seen, runtime = execute(
        "mean",
        (wiki, oa),
        AIMessage(
            content="",
            tool_calls=[call("calculate_mean", {"values": [12, 18, 24, 30]}, "num")],
        ),
        AIMessage(content="21"),
    )
    assert numerical["status"] == "completed" and numerical["tool_calls"] == 1
    assert (
        next(m for m in numerical["messages"] if isinstance(m, ToolMessage)).content
        == "21.0"
    )
    assert not wiki.calls and not oa.calls
    runtime.close()


def test_wikipedia_retrieval_artifact_and_chatollama_content_conversion():
    wiki = FakeProvider("wikipedia", [sr("wikipedia", "p1", "Process mining")])
    result, seen, runtime = execute(
        "search",
        (wiki, FakeProvider("openalex")),
        AIMessage(
            content="",
            tool_calls=[
                call("search_wikipedia", {"query": "process mining"}, "wiki-id")
            ],
        ),
        AIMessage(content="Found Process mining at https://example.org/p1."),
    )
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_msg.tool_call_id == "wiki-id" and tool_msg.status == "success"
    assert tool_msg.artifact["results"][0]["source_id"] == "p1"
    from langchain_ollama import ChatOllama

    converted = ChatOllama(model="qwen3:4b")._convert_messages_to_ollama_messages(
        [tool_msg]
    )
    assert converted[0]["content"] == tool_msg.content
    assert "p1" in converted[0]["content"]
    assert "synthetic-secret" not in converted[0]["content"]
    assert "search_scholarly_literature" in [t.name for t in seen["tools"]]
    assert result["status"] == "completed" and wiki.calls[0].limit == 3
    runtime.close()


def test_scholarly_retrieval_and_both_providers_in_one_batch():
    wiki = FakeProvider("wikipedia", [sr("wikipedia", "p", "Reinforcement learning")])
    oa = FakeProvider("openalex", [sr("openalex", "W1", "RL paper")])
    result, _, runtime = execute(
        "both",
        (wiki, oa),
        AIMessage(
            content="",
            tool_calls=[
                call("search_wikipedia", {"query": "reinforcement learning"}, "w-call"),
                call(
                    "search_scholarly_literature",
                    {"query": "reinforcement learning"},
                    "o-call",
                ),
            ],
        ),
        AIMessage(content="One source from each."),
    )
    msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in msgs] == ["w-call", "o-call"]
    assert [m.name for m in msgs] == ["search_wikipedia", "search_scholarly_literature"]
    assert result["tool_calls"] == 2 and result["tool_errors"] == 0
    assert len(wiki.calls) == len(oa.calls) == 1
    runtime.close()


def test_sequential_retrieval_and_empty_result_followup():
    wiki, oa = FakeProvider("wikipedia", []), FakeProvider("openalex")
    result, seen, runtime = execute(
        "search",
        (wiki, oa),
        AIMessage(
            content="",
            tool_calls=[call("search_wikipedia", {"query": "absent"}, "empty")],
        ),
        AIMessage(
            content="",
            tool_calls=[
                call("search_scholarly_literature", {"query": "follow-up"}, "next")
            ],
        ),
        AIMessage(content="The first search returned no sources."),
    )
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["empty", "next"]
    assert tool_msgs[0].status == "success" and tool_msgs[0].artifact["results"] == []
    assert result["model_calls"] == 3 and result["tool_calls"] == 2
    assert len(seen["contexts"]) == 3
    runtime.close()


def test_expected_provider_failure_recovers_without_fabrication():
    wiki = FakeProvider(
        "wikipedia", error=RetrievalNetworkError("wikipedia", "network request failed")
    )
    result, seen, runtime = execute(
        "search",
        (wiki, FakeProvider("openalex")),
        AIMessage(
            content="", tool_calls=[call("search_wikipedia", {"query": "q"}, "fail-id")]
        ),
        AIMessage(
            content="Wikipedia search was unavailable; I have no retrieved results."
        ),
    )
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_msg.status == "error" and tool_msg.tool_call_id == "fail-id"
    assert "wikipedia" in tool_msg.content and result["tool_errors"] == 1
    assert (
        result["status"] == "completed"
        and result["trace_complete"]
        and result["history_protocol_valid"]
    )
    assert seen["contexts"][1][-1].tool_call_id == "fail-id"
    runtime.close()


def test_existing_budgets_and_atomic_over_budget_batch():
    wiki, oa = FakeProvider("wikipedia"), FakeProvider("openalex")
    result, _, runtime = execute(
        "q",
        (wiki, oa),
        AIMessage(
            content="",
            tool_calls=[
                call("search_wikipedia", {"query": "a"}, "a"),
                call("search_scholarly_literature", {"query": "b"}, "b"),
            ],
        ),
        tool_budget=1,
    )
    assert result["status"] == "tool_limit"
    assert result["tool_calls"] == 0 and result["rejected_tool_calls"] == 2
    assert not wiki.calls and not oa.calls
    runtime.close()


def test_research_graph_preserves_model_call_budget_boundary():
    wiki, oa = FakeProvider("wikipedia"), FakeProvider("openalex")
    model, _ = scripted(
        AIMessage(
            content="",
            tool_calls=[call("search_wikipedia", {"query": "q"}, "model-limit")],
        )
    )
    runtime = build_research_agent(
        model, wikipedia_provider=wiki, scholarly_provider=oa
    )
    limited = runtime.graph.invoke({"question": "q", "max_model_calls": 1})
    assert limited["status"] == "model_limit"
    assert limited["model_calls"] == 1 and limited["tool_calls"] == 1
    assert limited["trace_complete"] and limited["history_protocol_valid"]
    runtime.close()


def test_injected_providers_remain_caller_owned_when_runtime_closes():
    wiki, oa = FakeProvider("wikipedia"), FakeProvider("openalex")
    model, _ = scripted(AIMessage(content="done"))
    runtime = build_research_agent(
        model, wikipedia_provider=wiki, scholarly_provider=oa
    )
    runtime.close()
    assert not wiki.closed and not oa.closed
