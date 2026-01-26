# Maintenance-Chatbot
Multimodal RAG system that understands industrial manuals where critical knowledge lives inside images and tables, not just text, and delivers maintenance answers with the exact machine visuals technicians need.”

<img width="501" height="419" alt="Screenshot 2026-01-20 115838" src="https://github.com/user-attachments/assets/7d970fa2-93c8-4d12-ab97-fde5a13fa846" />

## Project Overview

Industrial machine manuals are highly unstructured. Important information such as alarm codes, troubleshooting steps, wiring diagrams, and maintenance procedures often appear inside scanned tables or images rather than clean text.

Traditional RAG systems fail in this environment because they only work well on text.

This project implements a true multimodal RAG pipeline capable of understanding and retrieving knowledge from:

* Text paragraphs
* Structured and semi-structured tables
* Scanned tables stored as images
* Machine UI / HMI screenshots
* Excel-based maintenance and breakdown data

The system allows maintenance teams to ask simple questions and receive accurate answers with relevant images and tables.

## Why This Is Not a “Simple RAG”

Typical RAG systems:

* Only embed text
* Ignore images or treat them as attachments
* Fail on scanned manuals
* Cannot answer questions from image-based tables

This system:

* Retrieves text, tables, and images together
* Extracts text from image-based tables using OCR
* Uses contextual grounding around images
* Applies vision-based relevance scoring before displaying images
* Is designed for real factory usage, not demos

## High-Level Architecture

1. Input sources:

   * PDFs (digital and scanned)
   * Images and HMI screenshots
   * Excel files

2. Parsing and preprocessing:

   * Document partitioning using Unstructured
   * Separation of text, tables, and images
   * OCR extraction for image-based tables
   * Context collection around images

3. Storage:

   * Text and tables stored as embeddings in a vector store
   * Image knowledge stored using OCR + contextual text
   * Original images stored separately in a document store

4. Query flow:

   * User query is embedded and searched against the vector store
   * Relevant text, tables, and images are retrieved
   * Images are re-ranked using a vision-capable LLM
   * Only images above a relevance threshold are shown
   * Final answer is generated using grounded context

## Key Features

* Multimodal retrieval across text, tables, and images
* OCR-based understanding of scanned tables
* Context-aware image grounding
* Vision-based relevance filtering for images
* Designed specifically for maintenance and troubleshooting workflows
* Supports Excel-based operational and breakdown data

## Example Queries Supported

* What is the cause of alarm AC10?
* Show the manual operation screen for the solder station
* How to replace the fan in the solder station?
* Which screen shows servo overheat warnings?

The system retrieves the correct text, table, and machine screen when available.

## Technology Stack

* Python
* LangChain
* Chroma Vector Store
* Tesseract OCR
* Vision-capable LLMs
* Pandas and SQL for Excel data
* Streamlit for UI

All components are implemented using free and locally deployable tools, without requiring paid APIs or GPUs.

## Real-World Impact

The system significantly reduces the time required to:

* Diagnose machine alarms
* Find troubleshooting steps
* Understand machine screens
* Search through large manuals

It improves knowledge accessibility for maintenance engineers and reduces dependency on manual document reading

## Future Improvements

* Use stronger GPU-based vision-language models for deeper image understanding
* Merge multi-page scanned tables into unified logical tables
* Add voice-based querying for hands-free usage on the shop floor
* Integrate live machine data and historical breakdown logs
* Deploy as an internal factory knowledge assistant

## Summary

This project demonstrates practical multimodal AI engineering applied to real industrial documentation.
It goes beyond tutorial-level RAG systems and addresses real challenges found in factory environment
