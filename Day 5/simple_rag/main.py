from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

text = '''
Artificial Intelligence is transforming education by providing personalized learning experiences.
Machine Learning enables computers to learn patterns from data without explicit programming.
Deep Learning uses neural networks with multiple layers to solve complex problems.
Natural Language Processing helps machines understand and generate human language.
Large Language Models can answer questions, summarize documents, and generate content.
Retrieval Augmented Generation combines information retrieval with text generation.
RAG helps reduce hallucinations by grounding responses in external knowledge sources.
Embeddings convert text into numerical vectors that capture semantic meaning.
Vector databases store embeddings and enable efficient similarity search.
Semantic search retrieves documents based on meaning rather than exact keyword matches.
Transformers have become the foundation of modern language models.
Attention mechanisms allow models to focus on important parts of the input.
Fine-tuning adapts pre-trained models for specific tasks and domains.
Prompt engineering improves model outputs through carefully designed instructions.
Generative AI can create text, images, audio, and code from user prompts.
Computer Vision enables machines to analyze and understand visual information.
Image classification identifies objects present in an image.
Object detection locates and classifies multiple objects within a scene.
Speech recognition converts spoken language into text.
Recommendation systems suggest products, movies, and content to users.
Data preprocessing improves the quality of datasets before training.
Feature engineering extracts meaningful information from raw data.
Supervised learning uses labeled datasets to train predictive models.
Unsupervised learning discovers hidden patterns in unlabeled data.
Reinforcement learning trains agents through rewards and penalties.
Cloud computing provides scalable infrastructure for AI applications.
Edge computing processes data closer to where it is generated.
Big Data technologies handle massive volumes of structured and unstructured data.
Cybersecurity protects systems and networks from digital attacks.
Blockchain provides decentralized and tamper-resistant record keeping.
The Internet of Things connects physical devices through the internet.
Smart cities use technology to improve urban services and sustainability.
Healthcare applications of AI assist in diagnosis and treatment planning.
Predictive analytics helps organizations make data-driven decisions.
Chatbots automate customer support and improve user engagement.
Software engineering involves designing, developing, and maintaining applications.
DevOps practices improve collaboration between development and operations teams.
Containerization enables consistent application deployment across environments.
Docker is a popular platform for building and managing containers.
Kubernetes automates the deployment and scaling of containerized applications.
Database management systems store and organize data efficiently.
SQL is widely used for querying relational databases.
NoSQL databases provide flexibility for handling diverse data types.
Data visualization helps communicate insights through charts and graphs.
Python is one of the most popular programming languages for AI development.
JavaScript powers interactive web applications.
Version control systems track changes in software projects.
Git is the most widely used version control tool.
Open-source software encourages collaboration and innovation.
Ethical AI focuses on fairness, transparency, and accountability.
Responsible AI development considers privacy and societal impact.
Quantum computing has the potential to solve certain problems much faster than classical computers.
'''
chunks=text.split('.')

chunks=[chunk.strip() for chunk in chunks if chunk.strip()]

model= SentenceTransformer('all-MiniLM-L6-v2')
embeddings=model.encode(chunks)

query=input("Enter your Query : ")
print(query)

query_embedding=model.encode(query)

similarity=cosine_similarity(
    [query_embedding],
    embeddings
)

best_match_index=similarity.argmax()

retrieved_chunk=chunks[best_match_index]

answer=f'''
Based on the context ,
the answer to the question {query} is :
{retrieved_chunk}
'''
print(answer)