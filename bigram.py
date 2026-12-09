import torch
import torch.nn as nn
import torch.nn.functional as F

texto = """
o gato bebeu leite.
o cachorro bebeu agua.
o gato dormiu no sofa.
o cachorro correu no parque.
"""

caracteres = sorted(list(set(texto)))
vocab_size = len(caracteres)
char_para_id = {ch: i for i, ch in enumerate(caracteres)}
id_para_char = {i: ch for i, ch in enumerate(caracteres)}

print(f"Vocabulário ({vocab_size} caracteres): {caracteres}\n")

# Codifica o texto inteiro em um Tensor 1D de números inteiros
dados = torch.tensor([char_para_id[c] for c in texto], dtype=torch.long)

# 3. O MODELO MÍNIMO (Uma única tabela 2D: vocab_size x vocab_size)
class ModeloMinimo(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # Cada caractere tem uma linha com pontuações (logits) para o próximo caractere
        self.tabela = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx):
        # Dado o ID do caractere atual, retorna as pontuações do próximo
        return self.tabela(idx)

modelo = ModeloMinimo(vocab_size)
otimizador = torch.optim.AdamW(modelo.parameters(), lr=0.05)

# 4. LOOP DE APRENDIZADO (Lendo o texto 500 vezes e corrigindo os erros)
entradas = dados[:-1]  # Todas as letras, menos a última
alvos = dados[1:]      # Todas as letras deslocadas em 1 posição (a resposta certa)

for passo in range(500):
    # Passo A: O modelo faz um palpite
    logits = modelo(entradas)
    
    # Passo B: Medimos o quanto ele errou (Cross-Entropy Loss)
    loss = F.cross_entropy(logits, alvos)
    
    # Passo C: Zeramos gradientes antigos, calculamos derivadas e atualizamos a tabela
    otimizador.zero_grad()
    loss.backward()
    otimizador.step()

    if passo % 100 == 0:
        print(f"Passo {passo:3d} | Erro (Loss): {loss.item():.4f}")

# 5. GERANDO TEXTO NOVO COM O MODELO TREINADO
print("\n--- TEXTO GERADO PELO SEU MODELO ---")
contexto = torch.tensor([char_para_id['o']], dtype=torch.long) # Começa com a letra 'o'

for _ in range(60): # Gera 60 caracteres
    logits = modelo(contexto[-1:])           # Olha a última letra gerada
    probs = F.softmax(logits, dim=-1)        # Transforma pontuações em probabilidades
    proximo_id = torch.multinomial(probs, num_samples=1) # Sorteia com base nas chances
    contexto = torch.cat([contexto, proximo_id.squeeze(0)])

resultado = "".join([id_para_char[i.item()] for i in contexto])
print(resultado)