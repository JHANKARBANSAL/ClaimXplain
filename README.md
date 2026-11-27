#  ClaimXplain: AI-Powered Fact-Check System

ClaimXplain is an end-to-end AI system that processes local videos (such as `.mp4`, `.mov`), detects fact-check-worthy claims, and generates concise verification explanations using a hybrid architecture combining fine-tuned LLMs and retrieval-augmented generation (RAG), with real-time visualization via Streamlit.

You can access the fine-tuned models on Hugging Face:
**[🤗iamnotpalak/claimxplain-hover-mistral7b-instructv0.3](https://huggingface.co/iamnotpalak/claimxplain-hover-mistral7b-instructv0.3)**

**Live Demo**: **[👆🏻Watch the Live Demo Here](https://drive.google.com/file/d/1OJePoMLj57h9q41-juMHZuKX9_UqJQbi/view?usp=drive_link)**


##  Features
- **Media Processing**: Extracts audio transcripts directly from uploaded local video files (e.g., `.mp4`, `.mov`).
- **Claim Detection**: Identifies which claims require fact-checking.
- **RAG Architecture**: Uses ChromaDB to retrieve relevant context.
- **Fine-Tuned LLM**: Powered by a custom fine-tuned Mistral-7B QLoRA model.
- **Interactive UI**: Real-time Streamlit dashboard for visualizing the analysis.
- 
##  System Architecture Pipeline
The system operates on a 4-stage end-to-end pipeline:
1. **Ingestion**: Accepts local `.mp4`/`.mp3` files. The audio is extracted and passed to a local **Whisper** model to generate a full transcript.
2. **Extraction**: The transcript is processed by a custom NLTK-based heuristic engine that tokenizes sentences and isolates fact-checkable claims (see *Claim Detection Deep-Dive* below).
3. **Retrieval**: Extracted claims are embedded and queried against a **ChromaDB** vector database populated with knowledge from the HoVer dataset, retrieving the top-3 most relevant context chunks.
4. **Inference**: The claim and retrieved context are passed to our 4-bit Quantized **Mistral-7B QLoRA** adapter, which generates a structured response (`SUPPORTED` / `NOT_SUPPORTED`) and a 1-sentence explanation.

###  Claim Detection Deep-Dive
Instead of passing entire, raw transcripts to an LLM (which incurs massive latency and context-window bloat), ClaimXplain uses a fast, deterministic heuristic engine for claim extraction:
- **Tokenization**: Uses NLTK `sent_tokenize` with a regex fallback.
- **Scoring Algorithm**: Each sentence starts with a base score. It gains points for containing specific triggers (e.g., "causes", "percent", "million", "cures"), numbers, or comparative adjectives. It is penalized if it ends in a question mark or is too short (`min_words=6`).
- **Thresholding**: Sentences scoring `>= 0.45` are flagged as fact-checkable claims and sent to the LLM. This drastically reduces false positives from conversational filler.


## Performance & Results

### Fine-Tuning Technical Details
The system utilizes a parameter-efficient fine-tuning (PEFT) approach via **QLoRA** (Quantized Low-Rank Adaptation) on the `Mistral-7B-Instruct-v0.3` architecture. 

- **Dataset**: The model was fine-tuned on a curated, domain-specific dataset comprising **26,171** complex fact-checking claims derived from the **HoVer (Many-Hop Fact Extraction And Claim Verification)** dataset.
- **Optimization Strategy**: By freezing the base model and quantizing it to 4-bit precision, we trained low-rank adapters targeting the attention modules. This drastically reduced VRAM requirements while preserving the foundational knowledge of Mistral-7B.
- **Baseline vs. Fine-Tuned**: The baseline zero-shot Mistral-7B struggled with formatting and hallucinated retrieval contexts. The QLoRA fine-tuning perfectly resolved these issues, resulting in:
  - **Schema Adherence**: A 100% parsing success rate, completely eliminating structural hallucination.
  - **Contextual Grounding**: Massive improvements in ROUGE-L (+0.203) and BLEU (+0.206), indicating the fine-tuned model synthesizes explanations that are highly faithful to the retrieved ChromaDB context.
  - **Classification Superiority**: An absolute +13.4% jump in Accuracy and +11.8% in Macro F1-Score, proving that domain-specific alignment fundamentally enhanced the model's ability to discern SUPPORTED vs. NOT_SUPPORTED claims.

| Metric | Baseline (Zero-Shot) | Fine-Tuned (QLoRA) | Improvement |
|--------|----------------------|--------------------|-------------|
| **Accuracy** | 56.2% | **69.6%** | + 13.4% 🚀 |
| **F1-Score (Macro)**| 56.1% | **67.9%** | + 11.8% |
| **ROUGE-L** | 0.204 | **0.407** | + 0.203 |
| **BLEU** | 0.041 | **0.247** | + 0.206 |

### Visualizations
You can explore the detailed performance charts in our `outputs/assests/` directory, including:
<p align="center">
  <img src="outputs/assests/comparison_with_baseline/viz2_radar.png" width="400" alt="Comparison Radar Chart" />
  <img src="outputs/assests/claimxplain_mistrail_7b_Instruct_finetuned/confusion_matrix.png" width="400" alt="Confusion Matrix" />
</p>

##  Engineering Decisions & Trade-offs
Building this system required balancing accuracy, latency, and resource constraints:
- **4-bit Quantization (`bitsandbytes`)**: To deploy a 7B parameter model on consumer-grade GPUs (like an NVIDIA T4), we utilized `nf4` quantization. **Trade-off**: Slight increase in inference latency (~10-15%) but saves ~10GB of VRAM, making local deployment viable.
- **Heuristic vs. LLM Extraction**: We opted for a regex/NLTK heuristic for claim extraction rather than an LLM pass. **Trade-off**: While we save significant compute time and API costs, the heuristic may miss highly implicit claims that lack keyword triggers.
- **Resiliency & Fallbacks**: The system gracefully handles GPU unavailability by falling back to a Claude 3.5 API implementation, and further falls back to a pure heuristic keyword-matcher if no API keys are present.

## Real-World Edge Cases & Failures
During real-world testing on conversational video transcripts, we identified and handled several edge cases:
- **Conversational Filler**: Spoken audio is messy. Transcripts full of "um", "like", and "you know" broke early extraction attempts. We implemented a `FILLER_RE` regex pass to clean sentences before scoring.
- **Whisper Hallucinations**: In videos with heavy background music or poor audio, Whisper occasionally hallucinated text. Our heuristic claim detector successfully filters out most of this garbage text because it lacks logical structure and keyword triggers.
- **Ambiguous Implicit Claims**: The system occasionally struggles with extreme sarcasm or deeply implicit claims that do not use standard fact-declaring vocabulary.

##  Project Structure
The repository is structured to be lightweight. Large files (models, datasets, and databases) are excluded via `.gitignore`.
```text
ClaimXplain/
├── app_final.py           # Main Streamlit Application
├── assets/                # Visualizations and Mockups
├── data/                  # Datasets 
├── db/chromadb/           # ChromaDB Vector Store 
├── models/adapter/        # Fine-Tuned Model Adapters 
├── notebooks/             # Data Exploration & Training Notebooks
└── src/                   # Source Code Modules
```

## Downloading Models & Data
Since the model weights, databases, and datasets are too large for GitHub, they are hosted externally. Please download them from the links below and place them in their respective folders before running the application locally:

1. **Adapter Model**: Download from `[https://drive.google.com/drive/folders/1x9EsS_e_iqiq_5S5KvDh202ffu_OYhEM?usp=drive_link]`
   - *Extract and place inside `models/adapter/`*
   
2. **ChromaDB Database**: Download from `[https://drive.google.com/drive/folders/1RNhEX8apFcMzHOXGh8h4BIqzCegIwAHJ?usp=drive_link]`
   - *Extract and place inside `db/chromadb/`*
   
3. **Datasets (Train/Split/Test)**: Download from `[https://drive.google.com/drive/folders/1vUekk3Xh-0-bfU87qH8xmHS8JrHgZrwq?usp=drive_link]`
   - *Extract and place inside `data/`*

## Local Setup & Execution
1. **Clone the repository:**
   ```bash
   git clone https://github.com/palakbhatt1/ClaimXplain-AI-FactCheck-System.git
   cd ClaimXplain-AI-FactCheck-System
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables:**
   Copy `.env.example` to `.env` and fill in any required API keys.

4. **Run the application:**
   Ensure you have downloaded and placed the models, DB, and data as instructed above.
   ```bash
   streamlit run app_final.py
   ```
