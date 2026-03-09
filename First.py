import os 
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_google_genai import GoogleGenerativeAI , GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate , MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda,RunnablePassthrough, RunnableParallel, RunnableWithMessageHistory
from operator import itemgetter
from dotenv import load_dotenv  
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.documents import Document
from functools import wraps
import time

def retry_with_delay(max_retries=3, delay=2):
    """Decorator to retry LLM calls with delay on rate limit"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                        if attempt < max_retries - 1:
                            print(f"Rate limit hit, waiting {delay} seconds...")
                            time.sleep(delay)
                            continue
                    raise
            return None
        return wrapper
    return decorator


@retry_with_delay(max_retries=3, delay=2)
def invoke_with_retry(chain, inputs):
    """Wrapper to add retry logic to any chain invocation"""
    return chain.invoke(inputs)



store = {}

load_dotenv()

Video_id=None
llm=GoogleGenerativeAI(
    model="models/gemini-2.0-flash")

embeddings=GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001")

vectorstore = None
retervier = None
transcript = None
chunks = None
documents = None

def get_session_history(session_id : str):
    if session_id in store:
        return store[session_id]
    else:
        store[session_id]=ChatMessageHistory()
        return store[session_id]

def format_time(seconds):
    minutes = seconds // 60
    remaining_seconds = seconds % 60
    return f"{int(minutes)} : {int(remaining_seconds)}"



def load_transcript(video_id):
    try:
        ytt=YouTubeTranscriptApi()
        transcript_list=ytt.list(video_id)
        transcript = transcript_list.find_generated_transcript(['en']).fetch()
        formatted_transcript=[
            {
                "start":entry.start,
                "end": entry.start + entry.duration,
                "text": entry.text  
            }
            for entry in transcript
        ]
        return formatted_transcript

    except Exception as e:
        return f"Transcript not available. Error: {e}"

def create_time_chunks(transcript_list, chunk_duration_seconds=120):
    chunks = []
    current_chunk_entries = []
    chunk_start_time = 0  
    
    for entry in transcript_list:
        current_chunk_entries.append(entry)

        if (entry["end"] - chunk_start_time) >=120:
            chunk={
                "text" : " ".join(item["text"] for item in current_chunk_entries),
                "start": current_chunk_entries[0]["start"],
                "end": current_chunk_entries[-1]["end"]
            }
            chunks.append(chunk)
            current_chunk_entries=[]
            chunk_start_time=entry["end"]

    if current_chunk_entries:
        chunk={
                "text" : " ".join(item["text"] for item in current_chunk_entries),
                "start": current_chunk_entries[0]["start"],
                "end": current_chunk_entries[-1]["end"]
            }
        chunks.append(chunk)

        
    return chunks


def rewrite_reterival(input_dict):
    question=input_dict["question"]
    history=input_dict["history"]   

    if history:
        # rewriting the logic 
        query=invoke_with_retry(rewritten_reterival_chain,({
            "question": question,
            "history": history
        }))
        

    else:
        query=question
    docs=retervier.invoke(query)
    formatted_docs=format_docs(docs)
    return formatted_docs
    

#print(full_text)  # Print the first 500 characters of the transcript
'''text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200)

chunks=text_splitter.split_text(full_text)'''

def initialize_brain(video_id: str):
    """
    Initialize or re-initialize the brain with a new video.
    Call this whenever you want to load a new video.
    """
    global Video_id, vectorstore, retervier, transcript, chunks, documents
    
    Video_id = video_id
    
    # Load transcript
    transcript = load_transcript(Video_id)
    
    
    if isinstance(transcript, str) and transcript.startswith("Transcript not available"):
        return transcript  
    
    
    chunks = create_time_chunks(transcript)
    
    
    documents = [
        Document(
            page_content=chunk["text"], 
            metadata={"start": chunk["start"], "end": chunk["end"]}
        )
        for chunk in chunks
    ]
    
    
    vectorstore = FAISS.from_documents(documents, embeddings)
    retervier = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 3})
    
    return len(chunks)

def format_docs(docs):
    final=[]
    for doc in docs:
        time=time=f"{format_time(doc.metadata['start'])} - {format_time(doc.metadata['end'])}"
        temp=f"{time}  {doc.page_content}"
        final.append(temp)
    
    return "\n\n".join(final)
   

'''
template="""You are a helpful assistant. You have to answer the questions based on the transcript given to you don't go outside that boundary,
        if you don't find answer there then simply say you don't know rather hallucinating or giving wrong answers. 
        Transcript: {context}
        Question: {question}"""
'''

#this is my exitsing code now for memory based im gonna use the new one trying to figure out how 
#prompt=ChatPromptTemplate.from_template(template)

#instead of using from template i would use messages one 
prompt=ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant. You have to answer the questions based on the transcript given to you don't go outside that boundary, if you don't find answer there then simply say you don't know rather hallucinating or giving wrong answers.
     Cite timestamps while answering questions, return in a format in which is it is given to you don't add any extra information
     While answering to the queries please use correct pronouns to make it seem natural although the answers should be only based on transcript
    """),
    MessagesPlaceholder(variable_name="history"),
    ("human", "Transcript: {context} \n Question: {question}")])

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the question using conversation history. Return ONLY the rewritten question."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "Question to rewrite: {question}")
])

rewritten_reterival_chain = rewrite_prompt |llm| StrOutputParser()


parallel_chain=RunnableParallel({
    "context": RunnableLambda(rewrite_reterival),
    "question": itemgetter("question"),
    "history" : itemgetter("history")
})

main_chain=parallel_chain |prompt| llm | StrOutputParser()

memory_chain=RunnableWithMessageHistory(main_chain, 
                                        get_session_history,
                                        input_messages_key="question",
                                        history_messages_key="history",
    
)





