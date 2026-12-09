import tiktoken
import numpy as np

enc = tiktoken.get_encoding("cl100k_base")

texto = "A física é a rainha das ciências."
tokens = enc.encode(texto)

print(f"Texto original: {texto}")
print(f"IDs dos tokens: {tokens}")
print(f"Quantidade de tokens: {len(tokens)}")

pedacos = [enc.decode([t]) for t in tokens]
print(f"Tokens separados: {pedacos}")

emb_fisica = np.array([0.92, 0.45, 0.80])
emb_matematica = np.array([0.95, 0.10, 0.96])
emb_futebol = np.array([0.05, 0.30, 0.15])

def similaridade_cosseno(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print("\n--- Similaridade Semântica ---")
print(f"Física vs Matemática: {similaridade_cosseno(emb_fisica, emb_matematica):.4f}")
print(f"Física vs Futebol:    {similaridade_cosseno(emb_fisica, emb_futebol):.4f}")