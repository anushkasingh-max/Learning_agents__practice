import os
import re
from typing import TypedDict, List
from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain.tools import tool
from langgraph.graph import MessagesState

# LangSmith config
os.environ["LANGCHAIN_API_KEY"]="api_key"
os.environ["LANGCHAIN_PROJECT"]="project_name"
os.environ["LANGCHAIN_TRACING_V2"]="true"

os.environ["GROQ_API_KEY"]="api_key"
llm = ChatGroq(model="openai/gpt-oss-120b", reasoning_format="hidden")


def normalize_text(value):
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            elif item:
                parts.append(str(item))
        value = " ".join(parts)
    if not isinstance(value, str):
        value = str(value)
    return value.strip()

def detect_intent_and_entities(question):
    question = normalize_text(question)
    
    q = question.lower().strip()

    # "what is X and what are its components"
    def_components = re.search(
        r'^what\s+is\s+(.+?)\s+and\s+what\s+are\s+(?:its|their)\s+components(?:\?|$)',
        q,
    )
    if def_components:
        entity = def_components.group(1).strip()
        if entity and len(entity) > 1:
            return "DEFINITION_COMPONENTS", entity, None
    
    # Check for definition first (most specific) - "what is/are X"
    def_match = re.search(r'^what\s+(?:is|are)\s+(.+?)(?:\?|$)', q)
    if def_match:
        entity = def_match.group(1).strip()
        if entity and len(entity) > 2:
            return "DEFINITION", entity, None
    
    # Check for difference/different (before similarity)
    # Pattern: "how is X different from Y" or "differences between X and Y"
    diff_match = re.search(r'(?:how\s+)?(?:is\s+)?(.+?)\s+different\s+from\s+(.+?)(?:\?|$)', q)
    if diff_match:
        return "DIFFERENCE", diff_match.group(1).strip(), diff_match.group(2).strip()
    
    diff_match2 = re.search(r'differenc(?:e|es)\s+(?:between|from)\s+(.+?)\s+and\s+(.+?)(?:\?|$)', q)
    if diff_match2:
        return "DIFFERENCE", diff_match2.group(1).strip(), diff_match2.group(2).strip()
    
    # Check for similarity - support phrasing like "similarity btw X and Y"
    sim_match = re.search(
        r'similarit(?:y|ies)?\s*(?:btw|between|b/w|bw|of|for)?\s+(.+?)\s+(?:and|vs\.?|with)\s+(.+?)(?:\?|$)',
        q,
    )
    if sim_match:
        return "SIMILARITY", sim_match.group(1).strip(), sim_match.group(2).strip()

    sim_match2 = re.search(r'how\s+are\s+(.+?)\s+and\s+(.+?)\s+similar(?:\?|$)', q)
    if sim_match2:
        return "SIMILARITY", sim_match2.group(1).strip(), sim_match2.group(2).strip()
    
    return "GENERAL", None, None


def filter_definition_components_table(table: str) -> str:
    lines = [line for line in table.split("\n") if line.strip()]
    if len(lines) < 2:
        return table

    header = lines[0]
    separator = lines[1] if len(lines) > 1 else ""
    body = lines[2:] if len(lines) > 2 else []

    kept_rows = []
    for row in body:
        cells = [c.strip() for c in row.strip("|").split("|")]
        if not cells:
            continue
        aspect = cells[0].lower()
        if "definition" in aspect or "component" in aspect:
            kept_rows.append(row)

    if not kept_rows:
        return table

    return "\n".join([header, separator] + kept_rows)


def extract_section_citations(context: str) -> List[str]:
    sections = re.findall(r'\|\|\|CITATION_MARKER\|\|(.*?)\|\|CITATION_MARKER\|\|\|', context)
    unique = []
    for section in sections:
        normalized = section.strip() if section else "General"
        if normalized and normalized not in unique:
            unique.append(normalized)
    return unique


def extract_definition_and_components_from_text(content: str, entity: str):
    plain = normalize_text(content)
    plain = re.sub(r'^Reasoning\s*[:\-]?\s*', '', plain, flags=re.IGNORECASE)

    sentences = re.split(r'(?<=[.!?])\s+', plain)
    definition = sentences[0].strip() if sentences and sentences[0].strip() else f"{entity} is defined in the source context."

    components = ""
    comp_match = re.search(r'components?\s*(?:are|:)?\s*(.+)', plain, re.IGNORECASE | re.DOTALL)
    if comp_match:
        components = comp_match.group(1).strip()
        components = re.split(r'\n\n|These components|This component', components, maxsplit=1, flags=re.IGNORECASE)[0].strip()

    if not components:
        bullets = []
        for line in content.split("\n"):
            line = line.strip()
            if not line:
                continue
            if line.startswith("-") or line.startswith("•") or re.match(r'^\d+[.)]\s+', line):
                bullets.append(line.lstrip("-• "))
        if bullets:
            components = "; ".join(bullets[:4])

    if not components:
        components = f"Core components are described in the source sections for {entity}."

    return definition, components


def build_fallback_table(intent: str, entity1: str, content: str, context: str) -> str:
    sections = extract_section_citations(context)
    citation_1 = sections[0] if sections else "General"
    citation_2 = sections[1] if len(sections) > 1 else citation_1

    if intent == "DEFINITION_COMPONENTS":
        definition, components = extract_definition_and_components_from_text(content, entity1)
        definition = definition.replace("|", " ")
        components = components.replace("|", " ")
        return "\n".join([
            "| Aspect | Details | Citation |",
            "|--------|---------|----------|",
            f"| Definition | {definition} | \"{citation_1}\" |",
            f"| Components | {components} | \"{citation_2}\" |",
        ])

    if intent == "DEFINITION":
        definition, _ = extract_definition_and_components_from_text(content, entity1)
        definition = definition.replace("|", " ")
        return "\n".join([
            "| Aspect | Details | Citation |",
            "|--------|---------|----------|",
            f"| Definition | {definition} | \"{citation_1}\" |",
        ])

    if intent == "SIMILARITY":
        return "\n".join([
            "| Aspect | Similarity | Citation |",
            "|--------|-----------|----------|",
            f"| Summary | {normalize_text(content).replace('|', ' ')} | \"{citation_1}\" |",
        ])

    if intent == "DIFFERENCE":
        return "\n".join([
            "| Aspect | Difference | Citation |",
            "|--------|-----------|----------|",
            f"| Summary | {normalize_text(content).replace('|', ' ')} | \"{citation_1}\" |",
        ])

    return "\n".join([
        "| Key Point | Description | Citation |",
        "|-----------|-------------|----------|",
        f"| Summary | {normalize_text(content).replace('|', ' ')} | \"{citation_1}\" |",
    ])


def select_single_table(content: str, intent: str) -> str:
    lines = content.split("\n")
    tables = []
    current_table = []

    for line in lines:
        if line.strip().startswith("|"):
            current_table.append(line)
        elif current_table:
            tables.append("\n".join(current_table))
            current_table = []

    if current_table:
        tables.append("\n".join(current_table))

    cleaned_tables = []
    for table in tables:
        cleaned_table = re.sub(r'Chunk\s+[A-Za-z0-9\s]+\s*\|\s*Page\s+\d+\s*\|\s*', '', table)
        cleaned_table = re.sub(r'Page\s+\d+\s*\|\s*Chunk\s+[A-Za-z0-9\s]+\s*\|\s*', '', cleaned_table)
        cleaned_tables.append(cleaned_table)

    if not cleaned_tables:
        return ""

    if intent == "SIMILARITY":
        for table in cleaned_tables:
            if "| Aspect | Similarity | Citation |" in table or "Similarity" in table:
                return table
        return cleaned_tables[0]

    if intent == "DIFFERENCE":
        for table in cleaned_tables:
            if "| Aspect | Difference | Citation |" in table or "Difference" in table:
                return table
        return cleaned_tables[0]

    return cleaned_tables[0]


def get_retriever(k=10):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore.as_retriever(search_kwargs={"k": k})


@tool
def retrieve_context(query: str) -> str:
    """Retrieve relevant documents from FAISS vector store based on the query."""
    if isinstance(query, list):
        query = " ".join([str(q) for q in query if q])
    if not isinstance(query, str):
        query = str(query)
    
    intent, entity1, entity2 = detect_intent_and_entities(query)
    
    search_queries = [query]
    
    if intent == "SIMILARITY":
        reformulated_query = f"similarities between {entity1} and {entity2}"
        search_queries = [
            reformulated_query,
            f"{entity1} vs {entity2}",
            f"comparison {entity1} {entity2}",
            f"{entity1} features",
            f"{entity2} features"
        ]
    elif intent == "DIFFERENCE":
        reformulated_query = f"differences between {entity1} and {entity2}"
        search_queries = [
            reformulated_query,
            f"how is {entity1} different from {entity2}",
            f"{entity1} unique features",
            f"{entity2} unique features",
            f"{entity1} vs {entity2}"
        ]
    elif intent == "DEFINITION" or intent == "DEFINITION_COMPONENTS":
        reformulated_query = f"{entity1} definition"
        search_queries = [
            reformulated_query,
            f"what is {entity1}",
            f"{entity1} overview",
            f"{entity1} explanation",
            f"{entity1} basics",
            f"{entity1} components"
        ]
    
    all_docs = {}
    retriever = get_retriever(k=15)
    
    for search_query in search_queries:
        docs = retriever.invoke(search_query)
        for doc in docs:
            doc_key = (doc.metadata.get("page_number"), doc.metadata.get("section_name"))
            if doc_key not in all_docs:
                all_docs[doc_key] = doc

    if not all_docs:
        return "NO_CONTEXT_FOUND"

    context_lines = []
    for doc in all_docs.values():
        section = doc.metadata.get("section_name", "General")
        
        # Format: ONLY section name, no page or chunk
        citation_info = f"{section}"
        
        context_lines.append(f"{doc.page_content}|||CITATION_MARKER||{citation_info}||CITATION_MARKER|||")

    return "\n\n".join(context_lines)


tools=[retrieve_context]
llm_with_tools=llm.bind_tools(tools)

from langchain_core.messages import SystemMessage
from langchain_core.messages import AIMessage

def agent(state: MessagesState):
    system_prompt = """You are a helpful assistant. Answer the user's question directly using the retrieve_context tool. Do not provide any explanation or reasoning. Only call the tool and get the information."""
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def reason(state: MessagesState):
    messages = state["messages"]
    user_messages = [m for m in messages if getattr(m, "type", "") == "user"]
    if user_messages:
        question = normalize_text(user_messages[-1].content)
    else:
        question = normalize_text(messages[0].content)
    
    tool_messages = [m for m in messages if m.type == "tool"]
    context = "\n\n".join(m.content for m in tool_messages) if tool_messages else ""

    if context.strip() == "NO_CONTEXT_FOUND":
        no_data_table = "\n".join([
            "| Aspect | Details | Citation |",
            "|--------|---------|----------|",
            "| Result | No relevant context found for the question. | \"General\" |",
        ])
        return {"messages": messages + [AIMessage(content=no_data_table)]}
    
    intent, entity1, entity2 = detect_intent_and_entities(question)
    
    # Clean up context by removing citation markers for display
    # Keep the markers for extraction, but format better for LLM
    clean_context = context
    
    # Create strict prompts based on intent
    if intent == "SIMILARITY":
        prompt = f"""RESPOND WITH ONLY A MARKDOWN TABLE. ABSOLUTE FINAL OUTPUT MUST BE ONLY ONE TABLE.

Question: {question}

You MUST:
1. Only include SIMILARITIES between {entity1} and {entity2}
2. DO NOT include differences, unique features, or distinguishing factors
3. DO NOT generate multiple tables
4. DO NOT add any text before or after the table
5. Extract ONLY the section name from citations (ignore page and chunk numbers)
6. Format citations as: "Section Name" ONLY (e.g., "Introduction", "Architectural Differences")
7. Only answer what is explicitly asked: similarities
8. FORBIDDEN: do not mention or create any differences table
9. FORBIDDEN: do not contrast {entity1} with {entity2}

| Aspect | Similarity | Citation |
|--------|-----------|----------|

Context:
{clean_context}
"""
    elif intent == "DIFFERENCE":
        prompt = f"""RESPOND WITH ONLY A MARKDOWN TABLE. ABSOLUTE FINAL OUTPUT MUST BE ONLY ONE TABLE.

Question: {question}

You MUST:
1. Only include DIFFERENCES between {entity1} and {entity2}
2. DO NOT include similarities, common features, or shared characteristics
3. DO NOT generate multiple tables
4. DO NOT add any text before or after the table
5. Extract ONLY the section name from citations (ignore page and chunk numbers)
6. Format citations as: "Section Name" ONLY (e.g., "Introduction", "Architectural Differences")
7. Only answer what is explicitly asked: differences
8. FORBIDDEN: Do not create any similarity table

| Aspect | Difference | Citation |
|--------|-----------|----------|

Context:
{clean_context}
"""
    elif intent == "DEFINITION_COMPONENTS":
        prompt = f"""RESPOND WITH ONLY A MARKDOWN TABLE. ABSOLUTE FINAL OUTPUT MUST BE ONLY ONE TABLE.

Question: {question}

You MUST:
1. Define {entity1} briefly in one row with Aspect as Definition
2. List ONLY the components of {entity1} in one row with Aspect as Components
3. Do not include any other aspects (e.g., integration, architecture, comparison, history)
4. DO NOT generate multiple tables
5. DO NOT add any text before or after the table
6. Extract ONLY the section name from citations (ignore page and chunk numbers)
7. Format citations as: "Section Name" ONLY (e.g., "Introduction", "Core Components")

| Aspect | Details | Citation |
|--------|---------|----------|

Context:
{clean_context}
"""
    elif intent == "DEFINITION":
        prompt = f"""RESPOND WITH ONLY A MARKDOWN TABLE. ABSOLUTE FINAL OUTPUT MUST BE ONLY ONE TABLE.

Question: {question}

You MUST:
1. Define {entity1} based ONLY on what is asked in the question
2. Answer ONLY what is asked - do not add extra information
3. DO NOT generate multiple tables
4. DO NOT add any text before or after the table
5. Extract ONLY the section name from citations (ignore page and chunk numbers)
6. Format citations as: "Section Name" ONLY (e.g., "Introduction", "Core Components")
7. Include components, features, definitions as mentioned in the question
8. FORBIDDEN: Do not create any similarity table or comparison table
9. FORBIDDEN: Do not create a table about similarities between {entity1} and any other tool
10. FORBIDDEN: Do not add any second table about comparisons

| Aspect | Details | Citation |
|--------|---------|----------|

Context:
{clean_context}
"""
    else:
        prompt = f"""RESPOND WITH ONLY A MARKDOWN TABLE. ABSOLUTE FINAL OUTPUT MUST BE ONLY ONE TABLE.

Question: {question}

You MUST:
1. Answer ONLY what is explicitly asked in the question
2. Do not add extra information
3. DO NOT generate multiple tables
4. DO NOT add any text before or after the table
5. Extract ONLY the section name from citations (ignore page and chunk numbers)
6. Format citations as: "Section Name" ONLY
7. FORBIDDEN: Do not create any similarity table

| Key Point | Description | Citation |
|-----------|-------------|----------|

Context:
{clean_context}
"""

    response = llm.invoke(prompt)
    content = response.content

    final_content = select_single_table(content, intent)

    if intent == "SIMILARITY" and "| Aspect | Similarity | Citation |" not in final_content:
        final_content = ""
    if intent == "DEFINITION" and "| Aspect | Details | Citation |" not in final_content:
        final_content = ""
    if intent == "DEFINITION_COMPONENTS":
        if "| Aspect | Details | Citation |" not in final_content:
            final_content = ""
        else:
            final_content = filter_definition_components_table(final_content)

    if not final_content.strip():
        final_content = build_fallback_table(intent, entity1 or "Entity", content, context)
    
    return {"messages": messages + [AIMessage(content=final_content)]}


def should_continue(state: MessagesState):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "reason"


builder = StateGraph(MessagesState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))
builder.add_node("reason", reason)

builder.set_entry_point("agent")

builder.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", "reason": "reason"}
)

builder.add_edge("tools", "reason")
builder.add_edge("reason", END)

graph = builder.compile()