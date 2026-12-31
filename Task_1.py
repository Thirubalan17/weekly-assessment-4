import json
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

texts = {
    "Sentence": "Artificial intelligence is transforming modern software development workflows.",
    "Paragraph": (
        "Foundation models are large neural networks trained on vast amounts of unlabeled data "
        "using self-supervised learning. Once pre-trained, these models can be adapted to a wide "
        "range of downstream tasks such as text summarization, code generation, question answering, "
        "and language translation with minimal fine-tuning or simple prompt engineering."
    ),
    "Page": (
        "Chapter 1: Introduction to Tokenization and Context Windows\n\n"
        "In natural language processing, large language models do not read raw text the way humans do. "
        "Instead, input text is broken down into smaller units called tokens. A token can represent a whole word, "
        "part of a word, a single character, or punctuation marks. Subword tokenization algorithms such as Byte-Pair "
        "Encoding (BPE) strike a balance between vocabulary size and sequence length. Common words like 'the' or 'apple' "
        "are typically stored as single tokens, whereas rare words or complex morphological forms are split into multiple "
        "subword pieces. This design ensures that the model never encounters an out-of-vocabulary word, because any "
        "arbitrary string can at least be represented by its constituent bytes.\n\n"
        "Understanding token counts is critical for two practical reasons: context window limits and API pricing. "
        "Every model has a fixed maximum context window, which defines the total number of input and output tokens "
        "it can process in a single pass. If a prompt combined with the expected completion exceeds this limit, the "
        "request will fail or earlier parts of the conversation will be truncated. Furthermore, commercial API providers "
        "bill users based on the exact number of input and output tokens consumed. Non-English scripts, structured data "
        "formats like JSON, and source code often require more tokens per word than standard English prose, directly "
        "impacting both latency and operational expenditure when scaling applications to thousands of daily users."
    ),
    "JSON": json.dumps({
        "user_id": "usr_98421",
        "model": "gpt-6.2-sol",
        "parameters": {"temperature": 0.2, "max_tokens": 400},
        "messages": [
            {"role": "system", "content": "You are a helpful support assistant."},
            {"role": "user", "content": "How do I reset my API key?"}
        ]
    }),
    "Tamil Sentence": "செயற்கை நுண்ணறிவு நவீன தொழில்நுட்ப உலகில் பெரும் மாற்றங்களை ஏற்படுத்தி வருகிறது."
}


for label, content in texts.items():
    token_count = len(enc.encode(content))
    word_count = len(content.split())
    words_per_token = round(word_count / token_count, 3)
    print(f"{label}: {word_count} words | {token_count} tokens | {words_per_token} words/token")


## Cost Calculation

def estimate_cost(input_tokens, output_tokens, price_in, price_out):
    """Calculates total API cost given token counts and prices per 1M tokens."""
    input_cost = (input_tokens / 1_000_000) * price_in
    output_cost = (output_tokens / 1_000_000) * price_out
    return round(input_cost + output_cost, 2)

## Monthly volume: 1,000 chats/day * 30 days = 30,000 chats/month
monthly_chats = 1000 * 30
total_input_tokens = monthly_chats * 1500    
total_output_tokens = monthly_chats * 400    

# Example 1: Claude Haiku 5.5 ($0.10 / 1M input, $0.50 / 1M output)
haiku_cost = estimate_cost(total_input_tokens, total_output_tokens, 0.10, 0.50)

# Example 2: GPT-6.2 Sol ($2.00 / 1M input, $10.00 / 1M output)
gpt_sol_cost = estimate_cost(total_input_tokens, total_output_tokens, 2.00, 10.00)

print(f"Claude Haiku 5.5 Monthly Cost: ${haiku_cost}")  # $10.50
print(f"GPT-6.2 Sol Monthly Cost: ${gpt_sol_cost}")     # $210.00
