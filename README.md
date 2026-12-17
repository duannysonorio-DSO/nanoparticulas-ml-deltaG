# nanoparticulas-ml-deltaG

Codigos de featurização, de treino e de aprendizagem ativa dos modelos que preveem o ΔG de adsorção do H e a estabilidade das nanoparticulas core@shell de 38 atomos.

## featuriza.py

Calcula os descritores de cada NP a partir do POSCAR com o H no sitio, antes de relaxar (sem DFT). Sai um `.npz` com 8 featurizadores:

| chave | featurizador | dim |
|---|---|---|
| `X_mace` | embedding invariante do MACE-MP small no atomo de H | 256 |
| `X_mace2` | as 128 primeiras componentes do MACE | 128 |
| `X_uma` | gaussianas radiais em volta do H (geometria, Z, eletronegatividade de Pauling e 1/r) | 256 |
| `X_uma2` | as 128 primeiras (geometria e Z) | 128 |
| `X_alignn` | embedding do H no ALIGNN pre-treinado (matpes_pbe_ff) | 128 |
| `X_magpie` | estatisticas de composição MAGPIE (matminer) | 132 |
| `X_soap` | SOAP centrado no H (dscribe, compressão mu2) | 252 |
| `X_atomic` | 20 propriedades do mendeleev do metal do core + 20 da casca | 40 |

As 20 propriedades atomicas foram escolhidas tirando da tabela do mendeleev (metais do bloco d, sem lantanideos e actinideos) as colunas com mais de 30% de dados faltando e as muito correlacionadas entre si (|r| > 0,8). Os valores faltantes sao preenchidos com a media dos metais.

Uso:

```
python featuriza.py nanoparticulas --saida descritores.npz
```

com as NPs em `nanoparticulas/NPCore@Casca/ads/<sitio>/POSCAR` (NP pura: `NPPt`), podendo ter subpastas no meio (ex: `NPRh@Pt/116atm_1shel/ads/...`). Por padrão pega a primeira pasta de sitio de cada NP, ou a que for passada em `--sitio`. Com `--todos-sitios` featuriza todos os sitios. Pra muitas estruturas da pra dividir em partes e rodar em paralelo, ex: `--parte 1/4`, `--parte 2/4`, ... cada uma com a sua `--saida`.

## treina.py

Treina, pra cada featurizador, 9 regressores de ΔG (Ridge, SVR, GPR, Random Forest, Extra Trees, Gradient Boosting, XGBoost, CatBoost e MLP) e os 9 classificadores de estabilidade equivalentes (Logistica, SVC, GPC, ...). Os hiperparametros de cada modelo sao otimizados com o Optuna (TPE, 100 trials por padrão), minimizando o RMSE da validação cruzada de 5 folds (leave-one-out se tiver 15 NPs ou menos) na regressão e maximizando a acuracia balanceada na classificação.

Faz varias divisões treino/teste 80/20 (estratificadas pelo quintil de ΔG na regressão e pela classe na classificação) e salva as metricas no teste de cada modelo.

```
python treina.py descritores.npz banco.csv --saida resultados
```

O `banco.csv` precisa das colunas `np` (mesmo nome das pastas, ex: `NPAg@Au`), `rotulo` (`estavel` ou `nao_estavel`) e `dG` (eV). NPs estaveis com ΔG fora de [-2, 2] eV entram como nao estaveis.

Opções: `--feats` (quais featurizadores), `--trials`, `--divisoes` (padrão 5), `--teste` (fração do teste, padrão 0.2), `--dg_min`, `--dg_max`, `--seed` e `--njobs`.

Saidas em `resultados/`: `metricas_regressao.csv`, `metricas_classificacao.csv`, `predicoes_teste.csv` e `resumo_regressao.csv` (RMSE medio de cada par featurizador + modelo).

## aprendizagem_ativa.py

Aprendizagem ativa do ΔG pra um featurizador e uma estrategia de aquisição. Começa com 5 NPs estaveis no treino e 5 no teste oculto. A cada iteração os 9 regressores sao retreinados (com Optuna), 5 NPs estaveis novas entram no treino e 1 NP, sorteada antes de começar, entra no teste oculto. As NPs do teste oculto nunca sao candidatas. Se uma candidata nao for estavel ela vai só pro classificador de estabilidade, que é treinado em toda iteração e avaliado nas NPs rotuladas que ele ainda nao viu.

Estrategias (`--estrategia`):

1. `incerteza_gpr`: maior desvio padrão previsto pelo GPR
2. `incerteza_rf`: maior dispersão entre as arvores da Random Forest
3. `misto`: cada um dos 9 regressores faz o seu proprio AL e escolhe 2 NPs com |ΔG previsto| mais perto de 0, 2 nos extremos e 1 sorteada. Cada regressor tem o seu classificador par (Ridge com Logistica, SVR com SVC, GPR com GPC, os outros com o mesmo modelo)
4. `comite`: maior desacordo entre os 9 regressores
5. `ivr`: NP que mais reduz a variancia do GPR somada sobre as candidatas, soma_j cov(i,j)^2 / var(i)
6. `ob_janela`: otimização bayesiana pela probabilidade de |ΔG| < 0,1 eV (`--janela`)
7. `ob_nota`: otimização bayesiana por -|μ| + κσ do GPR (`--kappa`, padrão 1)
8. `aleatoria`: ordem aleatoria (controle)

Nas estrategias 4 a 7 o lote é diverso: a nota vira posto e é multiplicada por 1 - exp(-(d/h)^2), onde d é a distancia (descritor padronizado) até a NP mais proxima ja escolhida no lote e h é o quantil de 10% das distancias (`--div_q`). Nas outras a lista é percorrida em ordem até achar 5 estaveis.

```
python aprendizagem_ativa.py descritores.npz banco.csv --feat MACE_128d --estrategia ob_nota
```

Saidas em `resultados_al/<estrategia>/<featurizador>/`: `metricas_regressao.csv` (todos os modelos no teste oculto em cada iteração), `metricas_classificacao.csv`, `consultas.csv` (quais NPs foram pedidas e o que eram), `pred_teste_oculto_itNN.csv` e `conjuntos_finais.json`. O estado é salvo a cada iteração e, se o job cair, é só rodar o mesmo comando de novo que ele continua de onde parou.

Outras opções: `--trials` (padrão 100), `--lote` (padrão 5), `--max_iter`, `--seed`, `--njobs`, `--dg_min` e `--dg_max`.

## Instalação

```
pip install numpy pandas scipy scikit-learn optuna xgboost catboost joblib ase
pip install mace-torch dscribe matminer pymatgen alignn jarvis-tools mendeleev
```

A segunda linha só é necessaria pro `featuriza.py`. Na primeira vez o MACE e o ALIGNN baixam os modelos pre-treinados.

## Obs

- os descritores dependem só da geometria inicial, entao todas as NPs com o mesmo molde tem a mesma geometria e só muda a quimica
- o ΔG usado foi ΔG = E(NP+H) - E(NP) - ½E(H2) + 0,24 eV
