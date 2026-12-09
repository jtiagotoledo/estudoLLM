# Cada caractere tem uma linha com pontuações (logits) para o próximo caractere
        self.tabela = nn.Embedding(vocab_size, vocab_size)