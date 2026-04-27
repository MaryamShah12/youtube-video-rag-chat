# peek.py
from First import initialize_brain, retervier
import First

initialize_brain("aircAruvnKk")

questions = [
    "What is a neuron in a neural network?",
    "How do weights and biases work?",
    "What is the purpose of activation functions?",
    "How does a neural network recognize handwritten digits?",
]

for q in questions:
    print(f"\nQuestion: {q}")
    docs = First.retervier.invoke(q)
    for doc in docs:
        print(f"\n  {doc.page_content[:300]}")
        print("  ---")