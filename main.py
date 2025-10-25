from huggingface_hub import InferenceClient
import os

client = InferenceClient("meta-llama/Llama-3.2-3B-Instruct")


# output = client.text_generation("what is the capital of Germany", max_new_tokens=100)
# print(output)

# -----------------------
output = client.chat_completion(
    messages=[
        {"role": "user", "content": "The capital of France is"},
    ],
    # If the Stream argument set to true it will show result token by token otherwise it only shows after generation has been completed
    stream=False,
    max_tokens=1024,
)
# First run this one then go for second one
# print(output)
print(output.choices[0].message.content)
