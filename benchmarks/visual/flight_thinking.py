"""Generate a Qwen3.5 thought, then complete the same short flight answer."""
from functools import lru_cache
from urllib.parse import unquote, urlsplit

from PIL import Image

END_THOUGHT = "</think>"
ANSWER_NOW = "\n\nConsidering the limited time, I have to give the solution based on the thinking directly now."


@lru_cache(maxsize=128)
def read_image(uri):
    location = urlsplit(uri)
    if location.scheme != "file" or location.netloc:
        raise ValueError(f"Expected a local flight card, got {uri}")
    with Image.open(unquote(location.path)) as image:
        return image.convert("RGB")


class ThinkingGenerator:
    def __init__(self, llm, sampling_class, answer_sampling, prefill, budget, thinking_sampling):
        self.llm = llm
        self.tokenizer = llm.get_tokenizer()
        vocab = self.tokenizer.get_vocab()
        if END_THOUGHT not in vocab:
            raise ValueError("The selected tokenizer has no Qwen end-of-thinking token.")
        self.end_id = vocab[END_THOUGHT]
        self.thinking_sampling = sampling_class(
            max_tokens=budget, stop_token_ids=[self.end_id], **thinking_sampling,
        )
        self.answer_sampling = answer_sampling
        self.prefill = prefill
        self.stats = {"responses": 0, "truncated": 0, "thinking_tokens": 0}

    def prompt(self, conversation):
        text = self.tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        request = {"prompt_token_ids": self.tokenizer.encode(text, add_special_tokens=False)}
        images = [
            read_image(part["image_url"]["url"])
            for message in conversation if isinstance(message["content"], list)
            for part in message["content"] if part["type"] == "image_url"
        ]
        if images:
            request["multi_modal_data"] = {"image": images}
        return request

    def __call__(self, conversations):
        prompts = [self.prompt(conversation) for conversation in conversations]
        thoughts = self.llm.generate(prompts, self.thinking_sampling, use_tqdm=False)
        continuations = []
        for request, response in zip(prompts, thoughts, strict=True):
            thought = response.outputs[0]
            tokens = list(thought.token_ids)
            if tokens and tokens[-1] == self.end_id:
                tokens.pop()
            truncated = thought.finish_reason == "length"
            suffix = (ANSWER_NOW if truncated else "") + "\n</think>\n\n" + self.prefill
            answer_prompt = request["prompt_token_ids"] + tokens
            answer_prompt += self.tokenizer.encode(suffix, add_special_tokens=False)
            continuations.append(dict(request, prompt_token_ids=answer_prompt))
            self.stats["responses"] += 1
            self.stats["truncated"] += truncated
            self.stats["thinking_tokens"] += len(tokens)
        answers = self.llm.generate(continuations, self.answer_sampling, use_tqdm=False)
        return [(self.prefill + output.outputs[0].text).strip() for output in answers]
