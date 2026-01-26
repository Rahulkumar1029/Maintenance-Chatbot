# Maintenance-Chatbot
Multimodal RAG system that understands industrial manuals where critical knowledge lives inside images and tables, not just text, and delivers maintenance answers with the exact machine visuals technicians need.”
<img width="1367" height="915" alt="Screenshot 2026-01-26 122905" src="https://github.com/user-attachments/assets/d74edea2-856f-49ac-9af4-4f385fdf71de" />
Industrial machine manuals are highly unstructured:

critical information is scattered across text, tables, scanned images, and HMI screenshots

many alarm codes and troubleshooting steps exist only inside images or scanned tables

traditional RAG systems fail because they only work well on clean text

This project implements a true multimodal Retrieval-Augmented Generation (RAG) pipeline that can understand and retrieve knowledge from PDFs, images, tables, and Excel files, enabling maintenance teams to ask simple questions and get accurate, actionable answers.

🚀 What Makes This Project Different from a “Simple RAG”

This is not a basic text-only RAG built from tutorials.

❌ Typical RAG Systems

Only embed text

Ignore images or treat them as attachments

Fail on scanned manuals and alarm tables

Break when documents are highly unstructured

✅ This System

Retrieves text, tables, and images together

Extracts knowledge from image-based tables using OCR

Understands alarm codes, machine screens, and maintenance procedures

Uses vision models only when needed, not blindly

Designed for real factory usage, not demos

<img width="742" height="488" alt="image" src="https://github.com/user-attachments/assets/b50b07e6-b3e7-48da-b1c2-ee454ea357e3" />


🔍 Key Features
📄 Multimodal Document Understanding

Processes PDFs, scanned documents, images, tables, and Excel files

Handles manuals with mixed layouts and broken structure

🖼️ Image-Aware Retrieval

Extracts OCR text from image-based tables and screens

Grounds each image with nearby contextual text

Stores image knowledge semantically for retrieval

👁️ Vision-Based Relevance Verification

Retrieved images are re-ranked using a vision LLM

Only images above a confidence threshold are shown

Prevents irrelevant image noise in responses

🧰 Maintenance-Focused Design

Optimized for alarm codes, troubleshooting tables, SOPs

Reduces dependency on manual document search

Helps engineers diagnose issues faster

🛠️ Tech Stack

Python

LangChain

Chroma Vector Store

Tesseract OCR

LLMs (Chat-based & Vision-based)

Pandas / SQL (for Excel & structured data)

Streamlit (UI layer)
