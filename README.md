# Bakery Intelligence System: A Multi-Agent Framework for Modern Pastry

The field of pastry is perfect for illustrating multi-agent collaboration because it mixes creativity, stock management, and technical rigor. This system is developed with inspiration from this domain, focusing on the well-executed work of our specialized AI agents.

This project deploys a collaborative AI ecosystem where each agent plays a key role: a **Chef (RAG)** designs custom recipes, a **Manager (Tavily)** analyzes real-time costs and market prices, and a **Quality Expert** ensures food safety. Powered by **LangGraph** for state management and **ChromaDB** for document memory, the system transforms a simple idea into a complete, ready-to-use business report. A concrete demonstration of the power of autonomous agents serving craftsmanship.

## Target Audience

I had the opportunity to realize this project to validate my first module in my learning journey with Ready Tensor AI: https://www.readytensor.ai/

This project is aimed at other students striving to become the best in this field. It is also intended for recruiters, as I am currently looking for an internship to complete my degree.

## What are we developing?

By realizing this project, we are designing an AI assistant specialized for bakery management capable of:

- 📄 **Loading business documents** (Recipe sheets, HACCP hygiene protocols, supplier catalogs, inventories).
- 🔍 **Exploring the knowledge base** to instantly retrieve specific information (e.g., cooking times, allergens, specific dosages).
- 💬 **Answering questions** relying exclusively on the company's internal data.
- 🧠 **Synthesizing multiple sources** to provide complete answers (e.g., adjusting a recipe based on available stock or material costs).

## Tools & Frameworks

### 🛠️ Orchestration Core
- **LangChain**: The main framework connecting Large Language Models (LLM) to external data and tools. It manages the chain logic between components.
- **LangGraph**: An extension of LangChain used to create cyclic agent flows and manage "State". This allows agents to pass structured information to each other.

### 🧠 Intelligence & Models
- **Groq**: The inference engine (LLM) powering the agents. Groq provides extremely fast responses, which is crucial for a multi-agent system where multiple calls are chained.
- **ChromaDB**: Our vector database. It stores technical bakery documents and enables the Chef agent to perform RAG (Retrieval-Augmented Generation) to find reliable information instead of hallucinating.

### 🌐 Tools & Monitoring
- **Tavily Search**: A search engine optimized for AI. Unlike Google, it returns structured data that the Manager agent can directly analyze to find real market prices.
- **LangSmith**: The monitoring platform. It traces every message passed between agents, debugs errors, and visualizes exactly how long each task took.

## How it works

The project follows a rigorous workflow, from knowledge indexing to multi-agent execution:

1. **Document Preparation** – Storing your pastry manuals and technical sheets in the `data` directory.
2. **Vector Indexing (RAG)** – Splitting texts into chunks and transforming them into vectors stored in ChromaDB for fast semantic search.
3. **StateGraph Initialization** – Configuring LangGraph to define the shared state (`BakeryState`) and the sequence of agents.
4. **Chef Orchestration** – The Chef agent queries the vector database to extract business context and generate a technically accurate recipe.
5. **Market Research (Tooling)** – The Manager agent uses Tavily to browse the web, retrieve real ingredient prices, and calculate economic viability.
6. **Safety Audit (Reasoning)** – The Quality agent analyzes the combined output of the Chef and Manager to validate allergens and compliance.
7. **Final Synthesis & Monitoring** – Consolidating all analyses into a single report, with full tracking of every step via LangSmith to guarantee process transparency.

## Repository Structure

```
bakery-multiagentic-ai-system
├── src/
│   ├── app.py                          # Main RAG application
│   ├── streamlit_app.py                # Streamlit Frontend
│   ├── vectordb.py                     # Vector database wrapper
│   ├── state.py
│   ├── agents/                         # List of agents
│       ├── chef.py
│       ├── inventorymanager.py
│       └── quality.py
├── data/                               # Sample publications
│   ├── recette_brownies_chocolat.txt
│   ├── recette_flan_patissier.txt
│   ├── recette_gateau_vanille.txt
├── .gitignore
├── LICENSE
├── README.md                           # This guide
└── requirements.txt                    # All dependencies included
```

## Installation & Setup

1. **Clone the repository:**

   ```bash
   git clone https://github.com/waywill14/bakery-multiagentic-ai-system.git
   cd bakery-multiagentic-ai-system
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   
   # Optional: For GPU support if needed
   # pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

3. **Prepare your Groq API key:**

   Create a `.env` file at the root of the project and store your API key in it:

   ```
   GROQ_API_KEY=the-api-key-here
   ```

   [Generate a Groq API key here](https://console.groq.com/).

4. **Prepare your Tavily API key:**

   In the `.env` file, add:

   ```
   TAVILY_API_KEY=your_tavily_api_key
   ```

   [Generate a Tavily API key here](https://tavily.com/).

5. **Prepare your LangSmith key:**

   In the `.env` file, add:

   ```
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_ENDPOINT="https://api.smith.langchain.com"
   LANGCHAIN_API_KEY=your_langsmith_api_key
   LANGCHAIN_PROJECT="Bakery-Agentic-RAG"
   ```

   [Generate a LangSmith API key here](https://smith.langchain.com/).

---

## Running the Application

You can run the application in two ways:

1. **Backend only (CLI):**
   ```bash
   python src/app.py
   ```

2. **Streamlit Interface (GUI):**
   ```bash
   streamlit run streamlit_app.py
   ```

## Conclusion and Perspectives

This project demonstrates how artificial intelligence can move beyond purely conversational frameworks to become a true operational tool. By orchestrating specialized agents capable of handling business data (RAG) and interacting with the real world (Tavily), we transition from an AI that "chats" to an AI that "executes".

The Bakery Intelligence System is just a first step towards the intelligent automation of craftsmanship. Several avenues for evolution are possible:

- **Marketing Expansion**: Adding an agent capable of generating product visuals (via DALL-E) and social media posts.
- **Inventory Management**: Connecting to supplier APIs to automatically place orders as soon as a recipe is validated.
- **Energy Optimization**: Analyzing cooking times to reduce carbon footprint and electricity costs.

By combining LangGraph and the power of LLMs, this project paves the way for a new generation of assistants capable of understanding the complexity of a trade while ensuring technical and financial precision.

## License and usage rights

This project is published under the MIT License, offering maximum flexibility for use, modification, and distribution.

- **Permissions**: The MIT license grants users the right to commercial use without restrictions or royalties, modification and creation of derivative works, distribution of original or modified versions, private use for internal purposes, and patent use for implementations. Organizations of any size can adopt this project, integrate it into commercial products, modify it to meet specific needs, and deploy it in any business context without legal constraints or licensing fees.

- **Limitations**: The software is provided "as is", without warranty of any kind. No liability is accepted for damages or losses arising from its use. No trademark rights are granted beyond those explicitly stated. These standard limitations protect the project while maintaining broad usability.

- **Conditions**: Users must include the original copyright notice in distributions as well as the license text with copies of the software. These minimal requirements ensure proper attribution while allowing maximum flexibility for deployment and modification.

The full text of the license can be found in the LICENSE file at the root of the repository. This permissive approach maximizes the potential impact of the project on the accessibility of Business Intelligence for diverse organizational contexts, from startups to large enterprises.

## Author

Original concept by Ibrahima Sory DIALLO.
Forked and maintained by Waywill14.