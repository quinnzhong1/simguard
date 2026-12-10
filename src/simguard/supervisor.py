"""LLM router that decides which worker acts next."""
from langchain_core.messages import trim_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field

class Superviser_state(BaseModel):
    """Superviser deciding who's acting next."""

    next: str = Field(description="The next step action decided from the previous conversation. ")


def create_supervisor(llm, system_prompt, members):
    """An LLM-based router."""

    trimmer = trim_messages(
        max_tokens=100000,
        strategy="last",
        token_counter=llm,
        include_system=True,
    )

    options = ["FINISH"] + members
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
            (
                "system",
                "Given the information above, who should act next? Or should we FINISH? Select one of: {options}",
            ),
        ]
    ).partial(options=str(options), team_members=", ".join(members))
    return prompt | trimmer | llm.with_structured_output(Superviser_state)
