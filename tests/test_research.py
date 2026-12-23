from langchain_core.language_models.fake_chat_models import FakeListChatModel

from aion.research import ask_research_question


def test_ask_research_question_with_fake_model():
    model = FakeListChatModel(responses=["State helps agents track progress."])

    answer = ask_research_question(model, "Why does state matter?")

    assert answer == "State helps agents track progress."
