# Detecção de Fraude em Cartão de Crédito

Projeto de detecção de fraudes em transações de cartão de crédito desenvolvido no Google Colab para o desafio da DIO. O dataset (`creditcard.csv`) é carregado diretamente pela URL oficial durante a execução e **não** é versionado no repositório devido ao limite de tamanho do GitHub.

## O problema e o desbalanceamento
A base possui ~99,83% de transações normais (`Class = 0`) e ~0,17% de fraudes (`Class = 1`). Em problemas tão desbalanceados, a acurácia engana: um classificador que prevê `0` para tudo acerta quase sempre sem detectar fraudes. Por isso, a avaliação prioriza **recall**, **precisão** e **F1-score** da classe `1`, além das curvas ROC e Precision-Recall.

## Preparação dos dados
- Criação de `Amount-log` com `np.log1p(df["Amount"])`.
- Separação treino/teste (`70/30`) com `stratify=y` antes de escalonamento ou balanceamento, evitando vazamento de dados.
- Escalonamento (`StandardScaler`) encapsulado em `Pipeline` para a Regressão Logística.
- Experimento de oversampling com `SMOTE` aplicado exclusivamente em `x_train, y_train` (`{0: 199020, 1: 199020}`).

## Comparação dos modelos (Classe 1 — Fraude, suporte = 148)
| Modelo / Configuração | Precision | Recall | F1-score |
| :--- | :---: | :---: | :---: |
| Logistic Regression (`Pipeline`, limiar 0.5) | 0.86 | 0.61 | 0.72 |
| Logistic Regression (`Pipeline`, limiar 0.3) | 0.80 | 0.66 | 0.72 |
| Random Forest (`class_weight="balanced"`) | 0.83 | 0.76 | 0.80 |
| XGBoost (`scale_pos_weight=10`) | 0.94 | 0.78 | 0.85 |
| XGBoost (`GridSearchCV`, `scoring="recall"`) | 0.84 | 0.72 | 0.78 |

## Limiar de decisão e explicabilidade (SHAP)
- Reduzir o limiar da Regressão Logística de `0.5` para `0.3` elevou o recall de `0.61` para `0.66` (mantendo F1 em `0.72`, com queda de precisão de `0.86` para `0.80`).
- A importância de variáveis do XGBoost e o `shap.plots.bar` (em amostra de 100 linhas de `x_test`) permitem auditar o peso relativo das features no modelo e apoiar decisões de revisão de alertas.

## O que mudei em relação à Expert
- Encapsulei a Regressão Logística em `Pipeline` com `StandardScaler` para eliminar o aviso de convergência do `lbfgs` e alinhar as curvas ROC/PR (`AUC = 0.9569`) e o limiar `0.3` às probabilidades do pipeline.
- Restringi o `SMOTE` ao conjunto de treino e avaliei o `grid.best_estimator_` (`{'max_depth': 5, 'n_estimators': 100}`, `scoring="recall"`) no conjunto de teste — evidenciando que o `XGBClassifier(scale_pos_weight=10)` obteve o melhor F1 (`0.85`).
