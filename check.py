import First
from First import initialize_brain, llm, embeddings, format_docs, prompt
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from datasets import Dataset
from langchain_core.output_parsers import StrOutputParser

ragas_llm = LangchainLLMWrapper(llm)
ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

# 3Blue1Brown - "But what is a neural network?" (aircAruvnKk)
test_cases = [
    {
        "question": "How do weights and biases work in a neural network?",
        "ground_truth": "Weights are associated with connections between neurons. A weighted sum is computed and can produce any number. The first layer to second layer connections have 784 times 16 weights along with 16 biases. All said and done the network has almost exactly 13000 total weights and biases."
    },
    {
        "question": "What activation function is used and why?",
        "ground_truth": "ReLU activation function is used because using sigmoids did not help training and was very difficult to train. People tried ReLU and it happened to work very well for deep neural networks."
    },
    {
        "question": "What are the hidden layers in the digit recognition network?",
        "ground_truth": "There are two hidden layers each with 16 neurons. They are in between the input and output layers and handle the process of recognizing digits. The last layer has a neuron corresponding with each given digit."
    },
    {
        "question": "What role does linear algebra play in machine learning?",
        "ground_truth": "So much of machine learning just comes down to having a good grasp of linear algebra. The computations involve matrix vector products of the weights and inputs."
    },
    {
        "question": "How are negative weights used in the network?",
        "ground_truth": "Negative weights are associated with surrounding pixels. The weighted sum is largest when the middle pixels are bright but the surrounding pixels are darker."
    },
]


def evaluate_my_rag(video_id: str, test_cases: list) -> dict:
    initialize_brain(video_id)
    

    questions, answers, contexts_list, ground_truths = [], [], [], []

    for i, case in enumerate(test_cases):
        q = case["question"]
        gt = case["ground_truth"]
        

        docs = First.retervier.invoke(q)
        ctx = [doc.page_content for doc in docs]
        formatted = format_docs(docs)

        answer = (prompt | llm | StrOutputParser()).invoke({
            "context": formatted,
            "question": q,
            "history": []
        })

        questions.append(q)
        answers.append(answer)
        contexts_list.append(ctx)
        ground_truths.append(gt)

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths
    })

    
    results = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ragas_llm,
        embeddings=ragas_embeddings
    )
    return results


scores = evaluate_my_rag("aircAruvnKk", test_cases)

print("\n" + "="*40)
print("         RAGAS EVALUATION RESULTS")
print("="*40)
print(f"  Faithfulness      : {sum(scores['faithfulness']) / len(scores['faithfulness']):.4f}")
print(f"  Answer Relevancy  : {sum(scores['answer_relevancy']) / len(scores['answer_relevancy']):.4f}")
print(f"  Context Precision : {sum(scores['context_precision']) / len(scores['context_precision']):.4f}")
print(f"  Context Recall    : {sum(scores['context_recall']) / len(scores['context_recall']):.4f}")
