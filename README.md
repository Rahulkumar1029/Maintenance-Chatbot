# Maintenance-Chatbot
Multimodal RAG system that understands industrial manuals where critical knowledge lives inside images and tables, not just text, and delivers maintenance answers with the exact machine visuals technicians need.”
<img width="501" height="488" alt="Screenshot 2026-01-20 115838" src="https://github.com/user-attachments/assets/eeaf37b6-d65c-415a-8a9b-fd5268d93a0a" />

<img width="501" height="488" alt="Screenshot 2026-01-20 115838" src="https://github.com/user-attachments/assets/3e868ed8-0692-4c56-b128-2d4592175354" />

Project Overview

Industrial machine manuals are highly unstructured. Important information such as alarm codes, troubleshooting steps, wiring diagrams, and maintenance procedures often appear inside scanned tables or images rather than clean text.

Traditional RAG systems fail in this environment because they only work well on text.

This project implements a true multimodal RAG pipeline capable of understanding and retrieving knowledge from:

Text paragraphs

Structured and semi-structured tables

Scanned tables stored as images

Machine UI / HMI screenshots

Excel-based maintenance and breakdown data

The system allows maintenance teams to ask simple questions and receive accurate answers with relevant images and tables.

Why This Is Not a “Simple RAG”

Typical RAG systems:

  Only embed text
  
  Ignore images or treat them as attachments
  
  Fail on scanned manuals
  
  Cannot answer questions from image-based tables

This system:

  Retrieves text, tables, and images together
  
  Extracts text from image-based tables using OCR
  
  Uses contextual grounding around images
  
  Applies vision-based relevance scoring before displaying images
  
  Is designed for real factory usage, not demos

High-Level Architecture

<img width="770" height="542" alt="image" src="https://github.com/user-attachments/assets/51460dca-f5f5-41a6-90f0-21d9b0287c89" />

Input sources:

PDFs (digital and scanned)

Images and HMI screenshots

Excel files

Parsing and preprocessing:

Document partitioning using Unstructured

Separation of text, tables, and images

OCR extraction for image-based tables

Context collection around images

Storage:

Text and tables stored as embeddings in a vector store

Image knowledge stored using OCR + contextual text

Original images stored separately in a document store

Query flow:

User query is embedded and searched against the vector store

Relevant text, tables, and images are retrieved

Images are re-ranked using a vision-capable LLM

Only images above a relevance threshold are shown

Final answer is generated using grounded context

Key Features

Multimodal retrieval across text, tables, and images

OCR-based understanding of scanned tables

Context-aware image grounding

Vision-based relevance filtering for images

Designed specifically for maintenance and troubleshooting workflows

Supports Excel-based operational and breakdown data
