from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import LLM_MODEL_NAME


class Summarizer:
    def __init__(self):
        self.llm = ChatOllama(model=LLM_MODEL_NAME, temperature=0)

        # Prompt for extracting facts
        self.prompt = ChatPromptTemplate.from_template(
            "Analyze the following interaction and extract key facts about the user or the context. "
            "Output ONLY the fact as a concise sentence. If no useful fact exists, output 'skip'.\n\n"
            "User: {user_input}\n"
            "AI: {ai_response}\n\n"
            "Fact:"
        )
        self.chain = self.prompt | self.llm | StrOutputParser()

    def summarize_interaction(self, user_input: str, ai_response: str) -> str:
        return self.chain.invoke({"user_input": user_input, "ai_response": ai_response})