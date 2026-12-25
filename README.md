# GraphRAG with Neo4j, LangChain, and LLMs

> **Learning project and revision handbook.** Build a movie knowledge graph from short documents, store it in Neo4j, retrieve connected facts with Cypher, and use an LLM to answer natural-language questions.

## Contents

1. [What this project demonstrates](#what-this-project-demonstrates)
2. [Traditional RAG vs GraphRAG](#traditional-rag-vs-graphrag)
3. [Architecture and two phases](#architecture-and-two-phases)
4. [Project stack and setup](#project-stack-and-setup)
5. [Dataset and graph schema](#dataset-and-graph-schema)
6. [Notebook walkthrough](#notebook-walkthrough)
7. [Cypher revision guide](#cypher-revision-guide)
8. [How graph retrieval and generation work](#how-graph-retrieval-and-generation-work)
9. [Common errors and troubleshooting](#common-errors-and-troubleshooting)
10. [Production considerations](#production-considerations)
11. [Revision questions](#revision-questions)
12. [Next steps](#next-steps)

## What this project demonstrates

This repository explores **Graph-enhanced Retrieval-Augmented Generation (GraphRAG)**. Instead of retrieving only semantically similar text chunks, it represents entities and their relationships in a graph database. This makes connected and multi-hop questions easier to express and retrieve.

**Example:** “Which movie did Christopher Nolan direct in 2010, and who acted in it?” A graph can traverse `Person -[:DIRECTED]-> Movie <-[:ACTED_IN]- Person` and filter the movie by release year, provided the release-year property was extracted and stored.

The included notebook, `Graph_RAG_Neo4j.ipynb`, demonstrates a **graph-first** workflow; it does **not** implement embeddings, vector similarity search, hybrid search, or Microsoft GraphRAG's community summarization. Those are potential extensions, not features already implemented.

## Traditional RAG vs GraphRAG

| Topic | Traditional vector RAG | This GraphRAG demo |
|---|---|---|
| Knowledge representation | Text chunks and embeddings | Nodes, relationships, properties |
| Typical retrieval | Vector similarity / keyword | Cypher pattern matching and graph traversal |
| Best suited to | Finding relevant passages | Following explicit entity connections |
| Multi-hop queries | May require several retrieved passages | Can traverse several relationships |
| Main risks | Missing context, irrelevant chunks | Extraction errors, incomplete graph, wrong Cypher |
| LLM role | Answer using retrieved passages | Extract graph facts and/or generate Cypher and answer |

**Important:** GraphRAG is not automatically more accurate or faster. Its effectiveness depends on extraction quality, entity resolution, graph completeness, query design, and evaluation. Hybrid graph + vector retrieval is often useful in larger systems.

## Architecture and two phases

### Phase A — Build / ingestion

```text
Movie text documents
        |
        v
LangChain Document objects
        |
        v
RecursiveCharacterTextSplitter
        |
        v
LLMGraphTransformer + LLM
        |
        v
GraphDocument objects (nodes + relationships)
        |
        v
Neo4jGraph.add_graph_documents(...)
        |
        v
Neo4j knowledge graph
```

### Phase B — Query / answer

```text
User question
     |
     v
GraphCypherQAChain + graph schema + LLM
     |
     v
Generated Cypher query
     |
     v
Neo4j graph query
     |
     v
Retrieved connected facts
     |
     v
LLM-generated answer
```

The presentation supplied with this project also explains this as an eight-step pipeline: documents → chunk → extract graph → Neo4j → question → text-to-Cypher → graph retrieval → answer.

## Project stack and setup

**Notebook dependencies observed:** `langchain`, `langchain-community`, `langchain-experimental`, `langchain-groq`, `langchain-neo4j`, `neo4j`, `langchain-core`, `langchain-text-splitters`, and `python-dotenv`. The original notebook uses **Groq** (`ChatGroq`, model `openai/gpt-oss-120b`). An OpenAI alternative is shown below; it is not the original notebook configuration.

### Suggested repository layout

```text
Graph_Rag/
├── README.md
├── Graph_RAG_Neo4j.ipynb
├── GraphRAG_Neo4j_DSwithBappy.pptx.pdf
├── .env.example
├── .gitignore
└── requirements.txt                  # optional: create/pin for reproducibility
```

### Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U langchain langchain-community langchain-experimental langchain-neo4j langchain-text-splitters langchain-core neo4j python-dotenv langchain-groq
```

For the **OpenAI alternative**, also install:

```powershell
python -m pip install -U langchain-openai
```

### Environment variables

Create `.env` locally (never commit real secrets):

```dotenv
NEO4J_URI=neo4j+s://YOUR_INSTANCE.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=YOUR_NEO4J_PASSWORD
NEO4J_DATABASE=neo4j
GROQ_API_KEY=YOUR_GROQ_API_KEY
OPENAI_API_KEY=YOUR_OPENAI_API_KEY
```

Only the key for your selected provider is needed. The original notebook hardcodes a Groq key placeholder; change that cell to read `GROQ_API_KEY` from the environment.

```python
import os
from dotenv import load_dotenv

load_dotenv()  # If needed: load_dotenv('../.env')
```

`.gitignore` should contain at least:

```gitignore
.env
**/.env
.venv/
**/.venv/
__pycache__/
.ipynb_checkpoints/
```

**Security:** A key previously committed to Git remains in historical commits even after `git rm --cached .env`. Revoke exposed keys, remove the secret from history before pushing, and do not bypass GitHub push protection.

### Neo4j connection

```python
from langchain_neo4j import Neo4jGraph

graph = Neo4jGraph(
    url=os.environ['NEO4J_URI'],
    username=os.environ['NEO4J_USERNAME'],
    password=os.environ['NEO4J_PASSWORD'],
    database=os.getenv('NEO4J_DATABASE', 'neo4j'),
)
print('Connected to Neo4j')
```

### Choose an LLM

**Option A — Groq (the notebook's original provider):**

```python
from langchain_groq import ChatGroq

llm = ChatGroq(
    model='openai/gpt-oss-120b',
    temperature=0,
    groq_api_key=os.environ['GROQ_API_KEY'],
)
```

**Option B — OpenAI (alternative):**

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model='gpt-4.1',
    temperature=0,
    api_key=os.environ['OPENAI_API_KEY'],
)
```

Use **one** provider configuration at a time. Structured-output compatibility depends on model and installed package versions. If an API returns a `parallel_tool_calls` error, remove any explicitly configured unsupported `parallel_tool_calls` parameter, then inspect the full error if it persists.

## Dataset and graph schema

The notebook uses three short movie documents:

| Movie | Released | Director | Actor | Genre |
|---|---:|---|---|---|
| Inception | 2010 | Christopher Nolan | Leonardo DiCaprio | Science Fiction |
| Interstellar | 2014 | Christopher Nolan | Matthew McConaughey | Science Fiction |
| The Dark Knight | 2008 | Christopher Nolan | Christian Bale | Action |

### Intended conceptual schema

```text
(:Person)-[:DIRECTED]->(:Movie)
(:Person)-[:ACTED_IN]->(:Movie)
(:Movie)-[:IN_GENRE]->(:Genre)
```

- **Node**: an entity, such as a person, movie, or genre.
- **Label**: a category such as `:Person`, `:Movie`, or `:Genre`. A node can have multiple labels, e.g. `:Person:Human`.
- **Property**: an attribute such as `name`, `title`, or `released`.
- **Relationship**: a typed, directed connection such as `:DIRECTED`.
- **Direction**: `(director)-[:DIRECTED]->(movie)` is not the same pattern as `(movie)-[:DIRECTED]->(director)`.

**Schema nuance:** The slide deck illustrates `HAS_GENRE`, while the notebook's `LLMGraphTransformer` allows `IN_GENRE`. These are different relationship types. Standardize on one before mixing manually created graph data with LLM-extracted data. This README follows the **notebook's `IN_GENRE`** convention.

**Property nuance:** Handwritten Cypher examples use `name`, `title`, and `born`; the notebook's `GraphDocument` ingestion and retrieval use entity `id` fields. Don't assume `Movie.title` exists just because the entity's `id` is `Inception`. Inspect the actual stored graph schema and node properties.

## Notebook walkthrough

### 1. Create documents

```python
from langchain_core.documents import Document

movie_texts = [
    'Christopher Nolan directed Inception. Leonardo DiCaprio acted in Inception. Inception is a Science Fiction movie released in 2010.',
    'Christopher Nolan directed Interstellar. Matthew McConaughey acted in Interstellar. Interstellar is a Science Fiction movie released in 2014.',
    'Christopher Nolan directed The Dark Knight. Christian Bale acted in The Dark Knight. The Dark Knight is an Action movie released in 2008.',
]
documents = [Document(page_content=t) for t in movie_texts]
```

**Revision:** `Document` contains `page_content` and optional `metadata`. The LLM sees the text; source metadata can support provenance if retained.

### 2. Split into chunks

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20,
)
chunks = splitter.split_documents(documents)
```

- `chunk_size=200`: target maximum chunk length (characters under the default length function).
- `chunk_overlap=20`: repeated characters between adjacent chunks where splitting permits.
- **Tradeoff:** Small chunks lower per-call context size but can split a relationship across chunks; large chunks cost more and may contain unrelated entities.
- The three short documents are a teaching dataset, not a chunk-size benchmark.

### 3. Extract nodes and edges

```python
from langchain_experimental.graph_transformers import LLMGraphTransformer

transformer = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=['Person', 'Movie', 'Genre'],
    allowed_relationships=['DIRECTED', 'ACTED_IN', 'IN_GENRE'],
)

graph_documents = transformer.convert_to_graph_documents(chunks)

for graph_doc in graph_documents:
    print('Nodes:', graph_doc.nodes)
    print('Relationships:', graph_doc.relationships)
```

**Revision:** The transformer asks an LLM to infer structured entities and relations. `allowed_nodes` and `allowed_relationships` restrict the schema; they do not guarantee that the extracted facts are correct. Check entity IDs, relationship direction, omissions, duplicates, and unsupported claims before ingestion.

### 4. Store the graph

```python
graph.add_graph_documents(
    graph_documents,
    baseEntityLabel=True,
    include_source=True,
)
```

- `baseEntityLabel=True`: adds a shared base label to imported entity nodes (commonly `__Entity__`, depending on package implementation).
- `include_source=True`: stores source-document provenance and links it to graph entities.
- The ingestion API's node identity conventions may differ from manually authored `:Person {name: ...}` Cypher.

### 5. Inspect schema

```python
graph.refresh_schema()
print(graph.schema)
```

Always inspect actual labels, relationship types, and properties **after ingestion**. This is especially important before asking an LLM to generate Cypher.

### 6. Retrieve connected facts

The notebook's retrieval query:

```python
result = graph.query('''
MATCH (director:Person)-[:DIRECTED]->(movie:Movie)
OPTIONAL MATCH (actor:Person)-[:ACTED_IN]->(movie)
RETURN director.id AS director,
       movie.id AS movie,
       collect(actor.id) AS actors
''')
print(result)
```

**How it works:**
1. `MATCH` finds directors connected to movies.
2. `OPTIONAL MATCH` includes movies even when no actor relationship is found.
3. `collect()` aggregates actor IDs into a list for each director/movie group.

### 7. Natural language → Cypher → answer

```python
from langchain_neo4j import GraphCypherQAChain

chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    verbose=True,
    allow_dangerous_requests=True,  # DEMO ONLY; see security note below
)

response = chain.invoke({'query': 'Who acted in Inception?'})
print(response['result'])
```

`GraphCypherQAChain` uses the schema and LLM to produce Cypher, executes it against Neo4j, then uses the returned facts to formulate an answer. **`allow_dangerous_requests=True` is present in the uploaded notebook, but is not safe as a general production default.** Use a least-privilege, read-only Neo4j account for question-answering; constrain and validate generated queries. Treat LLM-generated Cypher as untrusted.

## Cypher revision guide

### Create a node with multiple labels

```cypher
CREATE (n:Person:Human {name: 'Christopher Nolan', born: 1970})
RETURN n;
```

### Match existing nodes and connect them

```cypher
MATCH (n:Person {name: 'Christopher Nolan'})
MATCH (m:Movie {title: 'Inception'})
MERGE (n)-[:DIRECTED]->(m)
RETURN n, m;
```

**Note:** This property-based query applies to manually created nodes with `name` and `title` properties. For the notebook's imported entities, inspect `id` fields and adapt accordingly.

### Actor relationships

```cypher
MATCH (leo:Person {name: 'Leonardo DiCaprio'})
MATCH (movie:Movie {title: 'Inception'})
MERGE (leo)-[:ACTED_IN]->(movie);

MATCH (matthew:Person {name: 'Matthew McConaughey'})
MATCH (movie:Movie {title: 'Interstellar'})
MERGE (matthew)-[:ACTED_IN]->(movie);
```

### Traverse the graph

```cypher
MATCH (director:Person)-[:DIRECTED]->(movie:Movie)
OPTIONAL MATCH (actor:Person)-[:ACTED_IN]->(movie)
RETURN director, movie, collect(actor) AS actors;
```

### Inspect nodes, edges, and properties

```cypher
MATCH (n) RETURN labels(n), properties(n) LIMIT 20;
MATCH ()-[r]->() RETURN type(r), count(*) AS total;
MATCH (n:Person) RETURN n, elementId(n) LIMIT 20;
```

### Delete one specific node (destructive)

```cypher
MATCH (n:Person)
WHERE elementId(n) = $element_id
DETACH DELETE n;
```

`DETACH DELETE` removes the selected node **and its relationships**, not neighboring nodes. Prefer a stable application-level ID for long-lived identification; Neo4j element IDs are not a substitute for durable domain identifiers.

### `CREATE` vs `MERGE` vs `MATCH`

| Clause | Meaning | Watch out |
|---|---|---|
| `CREATE` | Always creates new pattern elements | Re-running can duplicate nodes/edges |
| `MATCH` | Finds existing graph patterns | No match means no rows |
| `MERGE` | Matches or creates a specified pattern | Doesn't automatically deduplicate semantically identical people |
| `OPTIONAL MATCH` | Keeps rows if optional pattern is absent | Missing values become `null` |
| `DETACH DELETE` | Deletes node and attached edges | Destructive |

### Cartesian product warning (`03N90`)

```cypher
MATCH (n:Person {name: 'Christopher Nolan'}),
      (m:Movie {title: 'Inception'})
RETURN n, m;
```

These patterns are disconnected. If two people and three movies match, there are **2 × 3 = 6** combinations. Separate `MATCH` clauses can change the planner warning but **do not remove the underlying cross-product semantics**. Use unique entity keys/constraints, selective lookups, and inspect `EXPLAIN` / `PROFILE` for expensive plans.

## How graph retrieval and generation work

A question like **“Who acted in movies directed by Christopher Nolan?”** can be represented as:

```cypher
MATCH (director:Person)-[:DIRECTED]->(movie:Movie)
MATCH (actor:Person)-[:ACTED_IN]->(movie)
WHERE director.id = 'Christopher Nolan'
RETURN movie.id AS movie, collect(DISTINCT actor.id) AS actors;
```

The graph traversal retrieves facts. The LLM then writes a natural-language answer from those facts. **Retrieval is not generation:** Cypher determines what graph data is fetched; the final LLM response can still hallucinate, so evaluate answers against the returned rows.

## Common errors and troubleshooting

| Symptom | Likely cause | Recommended action |
|---|---|---|
| `400 Invalid value for parallel_tool_calls` | Unsupported model/API parameter combination | Remove explicitly set `parallel_tool_calls`; verify model and package compatibility |
| `03N90 Cartesian product` | Independent `MATCH` patterns | Check expected multiplicity, unique IDs, and query plan |
| `MATCH` returns no rows | Node absent, label/property mismatch, or wrong database | `MATCH (n) RETURN labels(n), properties(n) LIMIT 20` |
| Duplicate nodes or relationships | Repeated `CREATE` or weak entity resolution | Use stable IDs, constraints, and appropriate `MERGE` patterns |
| `GraphRAG/ does not have a commit checked out` | Nested Git repository/submodule issue | Inspect the nested `.git`; decide whether it should be a separate repo |
| GitHub `GH013` | API key committed in Git history | Revoke key and rewrite secret-containing history; `.gitignore` alone is insufficient |
| `.git/index.lock` exists | Another active/interrupted Git operation | Check Git processes; remove stale lock only when no operation is running |
| Cypher chain produces unsafe statements | LLM can generate write operations | Use read-only credentials, query validation, and limited permissions |

## Production considerations

This is an **educational demo**, not a production-ready GraphRAG service. For a production system, add:

1. **Entity resolution:** canonical IDs, alias handling, deduplication, and uniqueness constraints.
2. **Extraction validation:** enforce node/edge schemas and check relationship direction and source support.
3. **Provenance:** retain source document IDs and chunk references for citations and debugging.
4. **Query security:** read-only Neo4j role for QA, restricted query patterns, limits, and timeouts.
5. **Evaluation:** entity/relationship extraction precision and recall, Cypher execution accuracy, retrieval recall, grounded answer accuracy, latency, and cost.
6. **Observability:** log ingestion failures, extraction outputs, query plans, token usage, and model errors without logging credentials.
7. **Scale:** batch ingestion, indexes, transaction sizing, and optional graph + vector hybrid retrieval.
8. **Reproducibility:** pinned dependency versions, tests, `.env.example`, and automated checks for leaked secrets.

## Revision questions

Try answering these without looking at the notebook:

1. Why can a graph answer multi-hop relationship questions more naturally than a chunk-only vector index?
2. What is the difference between a **node**, **label**, **property**, and **relationship**?
3. Why do relationship directions matter in Cypher?
4. What does `chunk_overlap` protect against? What can it not guarantee?
5. What does `LLMGraphTransformer` produce? What can go wrong during extraction?
6. Why are `allowed_nodes` and `allowed_relationships` useful but insufficient for factual correctness?
7. What does `include_source=True` do, and why does provenance matter?
8. How does `OPTIONAL MATCH` differ from `MATCH`?
9. Why can a disconnected pattern cause a Cartesian product even if you write two `MATCH` clauses?
10. Why is `MERGE` not a complete entity-deduplication solution?
11. How does `GraphCypherQAChain` use the schema and LLM?
12. Why must text-to-Cypher systems use restricted database credentials?
13. How would you evaluate extraction accuracy separately from answer accuracy?
14. What would you change to add hybrid vector + graph retrieval?

### Quick memory sheet

```text
GraphRAG = graph-structured knowledge + retrieval + LLM answer
Node = entity | Label = type | Property = attribute | Edge = relationship
CREATE = insert | MATCH = find | MERGE = match-or-create
OPTIONAL MATCH = preserve row without optional edge
GraphDocument = extracted nodes + relationships + source
Ingestion: Documents → Chunks → LLMGraphTransformer → Neo4j
QA: Question → Cypher → Neo4j results → LLM answer
Biggest risks: bad extraction, duplicate entities, unsafe Cypher, weak evaluation
```

## Next steps

- [ ] Move the Groq API key placeholder to `os.environ['GROQ_API_KEY']`.
- [ ] Standardize `IN_GENRE` versus `HAS_GENRE` across code and slides.
- [ ] Confirm imported entity property names (`id` versus `name` / `title`).
- [ ] Add stable IDs and uniqueness constraints before repeat ingestion.
- [ ] Add source-aware, testable extraction validation.
- [ ] Replace dangerous QA credentials with a read-only Neo4j account.
- [ ] Add evaluation cases for the three movie documents.
- [ ] Experiment with graph + vector hybrid retrieval as a separate feature.

---

**Reference material:** `Graph_RAG_Neo4j.ipynb` (the implementation) and `GraphRAG_Neo4j_DSwithBappy.pptx.pdf` (14-page conceptual walkthrough). The README describes the uploaded notebook's code and explicitly labels optional improvements rather than presenting them as implemented features.
