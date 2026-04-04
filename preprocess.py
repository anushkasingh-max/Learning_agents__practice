import re
from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# Load and convert PDF
convertor = DocumentConverter()
result = convertor.convert("pdf_path")
doc = result.document

# Clean text - HANDLE LIST INPUT
def clean_text(text):
    # Convert list to string if needed
    if isinstance(text, list):
        text = " ".join([str(t) for t in text if t])
    # Convert to string if not already
    if not isinstance(text, str):
        text = str(text)
    return re.sub(r'\s+', ' ', text).strip()

# Process documents with metadata
documents = []
chunk_id = 0
current_page = 1
current_section = "General"

cleaned_texts = []
for item in doc.texts:
    if not hasattr(item, 'text') or not item.text:
        continue
    
    # Clean text immediately
    text_content = clean_text(item.text)
    
    if not text_content.strip():
        continue
    
    # Update section and page info
    if hasattr(item, 'label') and hasattr(item.label, 'name'):
        label_name = item.label.name
        if label_name == "PAGE_HEADER":
            page_match = re.search(r'\d+', text_content)
            if page_match:
                current_page = int(page_match.group())
        elif label_name in ["SECTION_HEADER", "HEADING"]:
            current_section = text_content
        elif label_name != "PAGE_HEADER":
            cleaned_texts.append((text_content, current_page, current_section))
    else:
        cleaned_texts.append((text_content, current_page, current_section))

# Split documents
splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=100)

for text, page_num, section_name in cleaned_texts:
    chunks = splitter.split_text(text)
    for chunk_text in chunks:
        docu = Document(
            page_content=chunk_text,
            metadata={
                "chunk_id": chunk_id,
                "page_number": page_num,
                "section_name": section_name,
                "source": "document.pdf"
            }
        )
        documents.append(docu)
        chunk_id += 1

# Embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Create vectorstore
vectorstore = FAISS.from_documents(documents, embeddings)

# Save locally 
vectorstore.save_local("faiss_index")

print(f"Preprocessing complete. Created {chunk_id} chunks with metadata.")
print("FAISS index saved.")