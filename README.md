# UWine: Projeto Integrador (Ciência de Dados, UVV)

**Autor:** Janderson Ruy Lacerda  
**Disciplina:** Projeto Integrador (CD5tEad), Workflow Parte 2

Análise da base `table31.csv` (cerca de 1,12 milhão de notas fiscais do clube de vinhos UWine) com três modelos de machine learning:

| Atividade | Tipo | Pergunta de negócio | Modelo escolhido | Resultado |
|---|---|---|---|---|
| A1 | Regressão | Quanto o cliente gasta por nota fiscal? | Regressão Linear | R² = 0,746 no test e 0,747 em 20 mil notas novas; erro médio de cerca de R$ 270 |
| A2 | Clusterização | Existem perfis naturais de clientes? | K-Means (k = 3) sobre log da renda e log do gasto | Silhueta de 0,62; grupos coincidem com ESSENTIAL (98,5%), VIP (91%) e PRIME (88,4%) |
| A3 | Classificação | Qual o plano do cliente? | AdaBoost (melhor de 10 classificadores) | Acurácia de 95,4% no test e 95,5% em notas novas; 3,2% dos ESSENTIAL são candidatos a upgrade |

## Estrutura

```
notebooks/AOP2_UWine_Parte2.ipynb   notebook completo, executado, com código, gráficos e relatórios
relatorio/AOP2_UWine_Parte2.pdf     versão em PDF para leitura
relatorio/AOP2_UWine_Parte2.docx    versão editável
relatorio/AOP2_UWine_Parte2.html    notebook exportado em HTML
data/                               pasta onde colocar a table31.csv (não versionada)
requirements.txt                    bibliotecas usadas
```

## Metodologia

1. **Amostragem.** A fórmula de Cochran (95% de confiança, margem de 1%) indica pelo menos 9.604 linhas. Foram usadas 100 mil linhas sorteadas da população, com folga para os modelos.
2. **Divisão.** Train, validation e test em 70/15/15, estratificada por `TIPO DA CONTA`. Outras 20 mil notas que não entram em nenhum dos três conjuntos ficam reservadas como amostra da população (`sample`), para o teste final.
3. **Representatividade.** O teste de Kolmogorov-Smirnov compara cada conjunto com a população.
4. **Sem vazamento de dados.** `StandardScaler` e `OneHotEncoder` ficam dentro de um `ColumnTransformer` / `Pipeline` ajustado apenas no train, inclusive dentro da validação cruzada.
5. **Intervalos de confiança.** Validação cruzada k-fold no train e bootstrap (1.000 reamostragens) no validation.
6. **Avaliação.** R², MAE, gráficos de resíduos (A1); cotovelo, silhueta e teste qui-quadrado das proporções (A2); acurácia, precision, recall e matriz de confusão (A3).

## Como executar

```bash
pip install -r requirements.txt
# copie a table31.csv para a pasta data/ (o arquivo tem cerca de 400 MB e passa do limite do GitHub)
jupyter notebook notebooks/AOP2_UWine_Parte2.ipynb
```

No notebook, ajuste `CAMINHO_CSV` para `../data/table31.csv`. No Google Colab, use `/content/table31.csv` ou o caminho no Google Drive.

## Principais conclusões

- A renda é a variável que mais explica o comportamento do cliente: responde por cerca de 75% da variação do gasto, define os três segmentos naturais e permite prever o plano com 95% de acerto.
- As 13 variáveis químicas do vinho não formam grupos de clientes (silhueta de cerca de 0,05).
- Os ESSENTIAL classificados como VIP ou PRIME pelo modelo formam uma lista objetiva para uma campanha de upgrade de plano.
