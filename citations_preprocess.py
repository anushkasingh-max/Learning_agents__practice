import re
from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document as LC_Document

# Load and convert PDF
convertor = DocumentConverter()
result = convertor.convert("pdf_path")
doc = result.document

processed_documents = []
current_section = "Introduction"

# Fixed Preprocessing logic
for item in doc.texts:
    text = item.text.strip()
    if not text: continue
    
    # Use re.search instead of re.match to find headers anywhere in the line
    section_match = re.search(r'([IVXLC]+)\.\s+(.*)', text)
    if section_match:
       roman = section_match.group(1)
       title = section_match.group(2).strip()
       current_section = f"{roman}. {title}"  # always store Roman numeral + title
    # Adjust page numbering to match the PDF's internal numbering (starts at 16)
    page_no = "Unknown"
    if item.prov:
        # Docling 0-index + 16 (The first page of this specific journal article)
        page_no = item.prov[0].page_no + 16 

    processed_documents.append(
        LC_Document(
            page_content=text,
            metadata={"section": current_section, "page": page_no}
        )
    )
splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=450)
documents = splitter.split_documents(processed_documents)


embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vectorstore = FAISS.from_documents(documents, embeddings)

# Save locally 
vectorstore.save_local("faiss_index")

print("Preprocessing complete. FAISS index saved.")
