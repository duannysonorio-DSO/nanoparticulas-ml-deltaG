import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata
from sklearn.preprocessing import StandardScaler

from treina import FEATS, clfs, matriz, regs, treina_clf, treina_reg

ESTRATEGIAS = ["incerteza_gpr", "incerteza_rf", "misto", "comite", "ivr", "ob_janela", "ob_nota", "aleatoria"]
DIVERSAS = ("comite", "ivr", "ob_janela", "ob_nota")
PAR_CLF = {"Ridge": "Logistica", "SVR": "SVC", "Random Forest": "Random Forest", "Extra Trees": "Extra Trees",
           "Gradient Boosting": "Gradient Boosting", "XGBoost": "XGBoost", "CatBoost": "CatBoost", "GPR": "GPC", "MLP": "MLP"}


def carrega(a):
    D = np.load(a.descritores, allow_pickle=True)
    nomes = [str(x) for x in D["names"]]
    idx = {n: i for i, n in enumerate(nomes)}
    X = matriz(D, FEATS[a.feat])
    rot, dg, fora = {}, {}, set()
    for _, r in pd.read_csv(a.banco).iterrows():
        if r["np"] not in idx:
            continue
        rot[r["np"]] = r["rotulo"]
        if r["rotulo"] == "estavel" and pd.notna(r["dG"]):
            if a.dg_min <= float(r["dG"]) <= a.dg_max:
                dg[r["np"]] = float(r["dG"])
            else:
                rot[r["np"]] = "nao_estavel"
                fora.add(r["np"])
    return X, nomes, idx, rot, dg, fora


def main():
    ap = argparse.ArgumentParser(description="aprendizagem ativa do dG (9 regressores) com classificador de estabilidade")
    ap.add_argument("descritores", help="npz gerado pelo featuriza.py")
    ap.add_argument("banco", help="csv com as colunas np, rotulo e dG")
    ap.add_argument("--feat", required=True, choices=list(FEATS))
    ap.add_argument("--estrategia", required=True, choices=ESTRATEGIAS)
    ap.add_argument("--saida", default="resultados_al")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--lote", type=int, default=5)
    ap.add_argument("--janela", type=float, default=0.1)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--div_q", type=float, default=0.10)
    ap.add_argument("--dg_min", type=float, default=-2.0)
    ap.add_argument("--dg_max", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--njobs", type=int, default=9)
    ap.add_argument("--max_iter", type=int, default=1000)
    a = ap.parse_args()

    out = os.path.join(a.saida, a.estrategia, a.feat)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "execucao.log"), "a", encoding="utf-8")

    def log(s):
        s = time.strftime("[%d/%m %H:%M:%S] ") + s
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    X, nomes, idx, rot, dg, fora = carrega(a)

    def estab(n):
        r = rot.get(n)
        return None if r is None else (0 if r == "nao_estavel" else 1)

    def rotulo(n):
        if n in fora:
            return "nao_estavel_dG_fora"
        if n in dg:
            return "estavel"
        return rot.get(n, "sem_dft")

    estaveis = sorted(dg)
    rng = np.random.RandomState(a.seed)
    ini = list(rng.choice(estaveis, 10, replace=False))
    resto = [n for n in estaveis if n not in set(ini)]
    n_it = len(resto) // (a.lote + 1)
    seq_teste = list(rng.choice(resto, n_it, replace=False))
    reservadas = set(ini[5:]) | set(seq_teste)
    mods = list(regs(a.seed))
    log(f"{a.feat} | {a.estrategia} | X {X.shape} | {len(estaveis)} estaveis, "
        f"{sum(v == 'nao_estavel' for v in rot.values())} nao estaveis, {len(nomes) - len(rot)} sem DFT | {n_it} iteracoes")

    misto = a.estrategia == "misto"
    grupos = mods if misto else ["todos"]
    ckpt = os.path.join(out, "estado.pkl")
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as f:
            S = pickle.load(f)
        log(f"retomando da iteracao {S['it']}")
    else:
        S = dict(it=0, hist_r=[], hist_c=[], cons=[], rsel=np.random.RandomState(a.seed + 777),
                 st={g: dict(treino=list(ini[:5]), vistas=set(ini), ctreino=list(ini[:5]),
                             rng=np.random.RandomState(a.seed + 1 + k)) for k, g in enumerate(grupos)})
    if a.estrategia in DIVERSAS:
        Xd = StandardScaler().fit_transform(X)
        Dfull = cdist(Xd, Xd)

    def escala(lista):
        return StandardScaler().fit(X[[idx[n] for n in lista]])

    def tarefa_reg(m, g, teste, pool):
        s = S["st"][g]
        sc = escala(s["treino"])
        r = treina_reg(m, a.seed, sc.transform(X[[idx[n] for n in s["treino"]]]), np.array([dg[n] for n in s["treino"]]),
                       sc.transform(X[[idx[n] for n in teste]]), np.array([dg[n] for n in teste]), a.trials)
        r["Xpool"] = sc.transform(X[[idx[n] for n in pool]]) if pool else np.zeros((0, X.shape[1]))
        return r

    def tarefa_clf(m, g):
        s = S["st"][g]
        cl = [n for n in s["ctreino"] if estab(n) is not None]
        yc = np.array([estab(n) for n in cl])
        aval = [n for n in nomes if n not in set(cl) and estab(n) is not None]
        if len(set(yc)) < 2 or not aval:
            return None
        sc = escala(cl)
        c = treina_clf(m, a.seed, sc.transform(X[[idx[n] for n in cl]]), yc, sc.transform(X[[idx[n] for n in aval]]),
                       np.array([estab(n) for n in aval]), a.trials)
        c.pop("fit")
        c.update(regressor=g, n_treino=len(cl), n_nao_estaveis=int((yc == 0).sum()), n_aval=len(aval))
        return c

    def lote_diverso(u, gi):
        Dp = Dfull[np.ix_(gi, gi)]
        h = float(np.quantile(Dp[np.triu_indices(len(gi), 1)], a.div_q)) if len(gi) > 1 else 1.0
        livre = np.ones(len(u), bool)
        dmin = np.full(len(u), np.inf)
        while livre.any():
            j = int(np.argmax(np.where(livre, u * (1 - np.exp(-(dmin / h) ** 2)), -1.0)))
            livre[j] = False
            dmin = np.minimum(dmin, Dp[j])
            yield j

    def ordem_comum(R, pool, rsel):
        e = a.estrategia
        if e == "aleatoria":
            return rsel.permutation(len(pool))
        gp = R["GPR"]["fit"]
        Xp = R["GPR"]["Xpool"]
        if e in ("incerteza_gpr", "incerteza_rf"):
            if e == "incerteza_gpr":
                sd = gp.predict(Xp, return_std=True)[1]
            else:
                sd = np.array([t.predict(Xp) for t in R["Random Forest"]["fit"].estimators_]).std(0)
            return np.lexsort((rsel.rand(len(pool)), -np.round(sd, 6)))
        if e == "comite":
            s = np.array([R[m]["fit"].predict(Xp) for m in mods]).std(0)
        else:
            mu, sd = gp.predict(Xp, return_std=True)
            if e == "ivr":
                C = gp.predict(Xp, return_cov=True)[1]
                s = (C ** 2).sum(1) / np.maximum(np.diag(C), 1e-12)
            elif e == "ob_janela":
                sd = np.maximum(sd, 1e-9)
                s = norm.cdf((a.janela - mu) / sd) - norm.cdf((-a.janela - mu) / sd)
            else:
                s = -np.abs(mu) + a.kappa * sd
        u = rankdata(s + 1e-9 * np.std(s) * rsel.rand(len(pool))) / len(pool)
        return lote_diverso(u, np.array([idx[n] for n in pool]))

    for it in range(S["it"] + 1, min(a.max_iter, n_it + 1) + 1):
        t0 = time.time()
        teste = ini[5:] + seq_teste[:it - 1]
        yte = np.array([dg[n] for n in teste])
        pools = {g: [n for n in nomes if n not in S["st"][g]["vistas"] and n not in reservadas] for g in grupos}
        usa_pool = a.estrategia != "aleatoria"
        tarefas = [(m, m if misto else "todos") for m in mods]
        R = Parallel(n_jobs=a.njobs)(delayed(tarefa_reg)(m, g, teste, pools[g] if usa_pool else []) for m, g in tarefas)
        R = {r["modelo"]: r for r in R}
        for m in mods:
            g = m if misto else "todos"
            S["hist_r"].append(dict(featurizador=a.feat, iteracao=it, n_treino=len(S["st"][g]["treino"]), n_teste=len(teste),
                                    params=json.dumps(R[m]["params"]),
                                    **{k: v for k, v in R[m].items() if k not in ("params", "pred", "fit", "Xpool")}))
        pd.DataFrame([dict(np=n, dG=y, **{m: R[m]["pred"][j] for m in mods}) for j, (n, y) in enumerate(zip(teste, yte))]
                     ).to_csv(os.path.join(out, f"pred_teste_oculto_it{it:02d}.csv"), index=False)
        best = min(R.values(), key=lambda r: r["teste_rmse"])
        log(f"it {it:02d} | teste {len(teste)} | melhor {best['modelo']} RMSE {best['teste_rmse']:.3f}")

        cp = [(PAR_CLF[m], m) for m in mods] if misto else [(c, "todos") for c in clfs(a.seed)]
        C = [c for c in Parallel(n_jobs=a.njobs)(delayed(tarefa_clf)(c, g) for c, g in cp) if c]
        for c in C:
            S["hist_c"].append(dict(featurizador=a.feat, iteracao=it, params=json.dumps(c.pop("params")), **c))
        if C:
            bc = max(C, key=lambda c: c["teste_bal_acc"])
            log(f"      classificador {bc['modelo']} bal_acc {bc['teste_bal_acc']:.3f} em {bc['n_aval']} NPs")
        pd.DataFrame(S["hist_r"]).to_csv(os.path.join(out, "metricas_regressao.csv"), index=False)
        if S["hist_c"]:
            pd.DataFrame(S["hist_c"]).to_csv(os.path.join(out, "metricas_classificacao.csv"), index=False)
        if it > n_it:
            break

        for g in grupos:
            s = S["st"][g]
            pool = pools[g]
            novas, nao_est = [], []

            def consulta(n, criterio, pos):
                s["vistas"].add(n)
                if estab(n) == 0:
                    nao_est.append(n)
                S["cons"].append(dict(featurizador=a.feat, modelo=g, iteracao=it, criterio=criterio, posicao=pos, np=n,
                                      rotulo=rotulo(n), dG=dg.get(n, np.nan), destino="treino" if n in dg else ""))
                if n in dg:
                    novas.append(n)
                return n in dg

            if misto:
                mu = R[g]["fit"].predict(R[g]["Xpool"]) if pool else np.zeros(0)
                perto = [pool[j] for j in np.lexsort((s["rng"].rand(len(pool)), np.abs(mu)))]
                listas = [(perto, "perto_de_0", 2), (perto[::-1], "longe_de_0", 2),
                          ([pool[j] for j in s["rng"].permutation(len(pool))], "aleatoria", 1)]
                for lista, criterio, quantas in listas:
                    achou = 0
                    for pos, n in enumerate(lista, 1):
                        if n not in s["vistas"] and consulta(n, criterio, pos):
                            achou += 1
                            if achou == quantas:
                                break
            else:
                for pos, j in enumerate(ordem_comum(R, pool, S["rsel"]), 1):
                    consulta(pool[j], a.estrategia, pos)
                    if len(novas) == a.lote:
                        break
            s["treino"] += novas
            s["ctreino"] += [n for n in novas + nao_est if n not in s["ctreino"]]
        S["cons"].append(dict(featurizador=a.feat, modelo="todos", iteracao=it, criterio="teste_oculto", posicao=0,
                              np=seq_teste[it - 1], rotulo="estavel", dG=dg[seq_teste[it - 1]], destino="teste_oculto"))
        pd.DataFrame(S["cons"]).to_csv(os.path.join(out, "consultas.csv"), index=False)
        log(f"      +{len(novas)} no treino | teste oculto <- {seq_teste[it - 1]} | {time.time() - t0:.0f} s")
        S["it"] = it
        with open(ckpt + ".tmp", "wb") as f:
            pickle.dump(S, f)
        os.replace(ckpt + ".tmp", ckpt)

    json.dump(dict(teste=ini[5:] + seq_teste, treino={g: S["st"][g]["treino"] for g in grupos}),
              open(os.path.join(out, "conjuntos_finais.json"), "w"), indent=1)
    log("pronto")


if __name__ == "__main__":
    main()
