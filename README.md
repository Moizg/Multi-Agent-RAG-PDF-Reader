# Multi Agent RAG powered PDF Reader

Uses Recursive Chunking Strategy to create vectors using local huggingface embedding model and stores them locally in ChromaDB. The embeddings, prompt, and query are fed to the local Llama3 LLM which then generates the output. 

The output is fed to another agent called the Validator Agent which checks the output for any hallucinations or if the model tried to add outside knowledge. It then outputs PASS or FAIL. 

Technologies Used: 
                - ChromaDb
                - Llama3
                - Langchain