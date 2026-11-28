# Extração Automática de Entidades Jurídicas (NER) – TP2 IA

Aplicação web em Streamlit que identifica entidades em textos jurídicos em português usando o BERTimbau ajustado no dataset LeNER-Br.

Classes reconhecidas: PESSOA, ORGANIZACAO, LOCAL, TEMPO, LEGISLACAO e JURISPRUDENCIA.

## Funcionalidades
- Colar um texto jurídico ou escolher um texto de exemplo
- Entidades destacadas por cor no texto
- Filtro por categoria e por confiança mínima
- Tabela com as entidades encontradas e a confiança de cada uma
- Exportação das entidades em CSV e JSON

## Como executar localmente
Requer Python 3.10 ou superior.

```bash
pip install -r requirements.txt
streamlit run app.py
```

O app abre em http://localhost:8501. Na primeira execução o modelo (~430 MB) é baixado do Hugging Face.

## Como executar no Google Colab
Abrir o notebook `Parte4_App.ipynb` no Colab e executar as células em ordem. A última célula mostra um link público (trycloudflare.com) para acessar o app.

## Modelo
O nome do modelo fica na variável `MODELO`, no início do `app.py`.
