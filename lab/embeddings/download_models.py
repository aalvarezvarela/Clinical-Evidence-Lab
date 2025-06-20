from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import torch

def download_sentence_transformer_model(model_name):
    print(f"Downloading SentenceTransformer model: {model_name}")
    model = SentenceTransformer(model_name, trust_remote_code=True)
    _ = model.encode("This is a test sentence.", convert_to_tensor=True)
    print(f"✓ Downloaded and cached: {model_name}\n")



if __name__ == "__main__":
    # Download PubMedBERT and E5-base-v2 (sentence-transformers compatible)
    download_sentence_transformer_model("NeuML/pubmedbert-base-embeddings")
    download_sentence_transformer_model("intfloat/e5-base-v2")

    # Download GTE-large-en-v1.5 (via transformers)
    download_sentence_transformer_model("Alibaba-NLP/gte-large-en-v1.5")
    
    download_sentence_transformer_model("BAAI/bge-large-en-v1.5")
    
    
    