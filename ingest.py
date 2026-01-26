from .loader import load_pdf
from .process_chunks import process_chunks
from .vector_store import ingest_into_vectorstore

pdf_path = r"C:\Users\rahul\Desktop\vscode_files\ali_ask\data\1_ATW-MM-029 AM050FS Maintance manual -EN-1.0 (1).pdf"

chunks = load_pdf(pdf_path)

texts, images, tables = process_chunks(chunks)

ingest_into_vectorstore(
    texts=texts,
    images=images,
    tables=tables,
)

print("✅ Ingestion complete")
