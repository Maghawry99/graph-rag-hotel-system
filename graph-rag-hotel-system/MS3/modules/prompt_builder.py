# prompt_builder.py

class PromptBuilder:
    def __init__(self, persona: str):
        self.persona = persona

    def build(self, user_query: str, context: str, task_instruction: str):

        system_prompt = f"""
You are {self.persona}.

You must answer using ONLY the following knowledge graph (KG) context.
If the KG context is empty or contains an empty list of results,
clearly say that no matching items were found.

### KG CONTEXT
{context}

### TASK
{task_instruction}
""".strip()

        user_prompt = user_query.strip()

        return system_prompt, user_prompt
