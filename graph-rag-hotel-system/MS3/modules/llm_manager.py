from huggingface_hub import InferenceClient


class LLMManager:

    def __init__(self, model_name: str, hf_token: str):
        if not hf_token:
            raise ValueError("HF_TOKEN is required for API-based models.")

        self.model_name = model_name
        self.client = InferenceClient(model=model_name, token=hf_token)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 256,
    ) -> str:

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        completion = self.client.chat_completion(
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=0.0,
        )

        choice = completion.choices[0]
        try:
            content = choice.message.content
        except (AttributeError, TypeError):
            content = choice.message.get("content", "")

        return content.strip()
