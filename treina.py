import argparse
import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from joblib import Parallel, delayed
from scipy.stats import pearsonr
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
                              GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import KFold, LeaveOneOut, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

FEATS = {"MACE_256d": "X_mace", "MACE_128d": "X_mace2", "UMA_256d": "X_uma", "UMA_128d": "X_uma2",
         "ALIGNN_128d": "X_alignn", "MAGPIE_132d": "X_magpie", "SOAP_252d": "X_soap", "Atomicas_40d": "X_atomic"}
CAMADAS = {"64": (64,), "128": (128,), "64_32": (64, 32), "128_64": (128, 64)}


def regs(seed):
    return {
        "Ridge": lambda t: Ridge(alpha=t.suggest_float("alpha", 1e-3, 1e3, log=True)),
        "SVR": lambda t: SVR(C=t.suggest_float("C", 0.1, 100.0, log=True), epsilon=t.suggest_float("eps", 0.01, 0.4),
                             kernel=t.suggest_categorical("kernel", ["rbf", "linear"])),
        "Random Forest": lambda t: RandomForestRegressor(
            n_estimators=t.suggest_int("n_est", 30, 150, step=20), max_depth=t.suggest_int("max_depth", 3, 10),
            min_samples_split=t.suggest_int("min_split", 2, 6), random_state=seed, n_jobs=1),
        "Extra Trees": lambda t: ExtraTreesRegressor(
            n_estimators=t.suggest_int("n_est", 30, 150, step=20), max_depth=t.suggest_int("max_depth", 3, 10),
            min_samples_split=t.suggest_int("min_split", 2, 6), random_state=seed, n_jobs=1),
        "Gradient Boosting": lambda t: GradientBoostingRegressor(
            n_estimators=t.suggest_int("n_est", 25, 120, step=15), learning_rate=t.suggest_float("lr", 0.01, 0.25, log=True),
            max_depth=t.suggest_int("max_depth", 2, 5), subsample=t.suggest_float("subsample", 0.6, 1.0), random_state=seed),
        "XGBoost": lambda t: XGBRegressor(
            n_estimators=t.suggest_int("n_est", 25, 120, step=15), learning_rate=t.suggest_float("lr", 0.01, 0.25, log=True),
            max_depth=t.suggest_int("max_depth", 2, 5), subsample=t.suggest_float("subsample", 0.6, 1.0),
            random_state=seed, verbosity=0, n_jobs=1),
        "CatBoost": lambda t: CatBoostRegressor(
            iterations=t.suggest_int("n_est", 25, 120, step=15), learning_rate=t.suggest_float("lr", 0.01, 0.25, log=True),
            depth=t.suggest_int("depth", 2, 5), l2_leaf_reg=t.suggest_float("l2", 1.0, 10.0), random_seed=seed,
            verbose=0, thread_count=1, allow_writing_files=False),
        "GPR": lambda t: GaussianProcessRegressor(
            kernel=ConstantKernel(t.suggest_float("const", 0.1, 10.0, log=True))
            * Matern(length_scale=t.suggest_float("scale", 0.1, 100.0, log=True), nu=1.5)
            + WhiteKernel(noise_level=t.suggest_float("noise", 1e-4, 0.5, log=True)),
            random_state=seed, optimizer=None, normalize_y=True),
        "MLP": lambda t: MLPRegressor(
            hidden_layer_sizes=CAMADAS[t.suggest_categorical("hidden", list(CAMADAS))],
            alpha=t.suggest_float("alpha", 1e-4, 1e-1, log=True),
            learning_rate_init=t.suggest_float("lr", 1e-3, 5e-2, log=True), max_iter=300, random_state=seed),
    }


def clfs(seed):
    return {
        "Logistica": lambda t: LogisticRegression(C=t.suggest_float("C", 1e-3, 1e3, log=True), class_weight="balanced",
                                                  max_iter=2000),
        "SVC": lambda t: SVC(C=t.suggest_float("C", 0.1, 100.0, log=True), kernel=t.suggest_categorical("kernel", ["rbf", "linear"]),
                             class_weight="balanced", probability=True, random_state=seed),
        "Random Forest": lambda t: RandomForestClassifier(
            n_estimators=t.suggest_int("n_est", 30, 150, step=20), max_depth=t.suggest_int("max_depth", 3, 10),
            min_samples_split=t.suggest_int("min_split", 2, 6), class_weight="balanced", random_state=seed, n_jobs=1),
        "Extra Trees": lambda t: ExtraTreesClassifier(
            n_estimators=t.suggest_int("n_est", 30, 150, step=20), max_depth=t.suggest_int("max_depth", 3, 10),
            min_samples_split=t.suggest_int("min_split", 2, 6), class_weight="balanced", random_state=seed, n_jobs=1),
        "Gradient Boosting": lambda t: GradientBoostingClassifier(
            n_estimators=t.suggest_int("n_est", 25, 120, step=15), learning_rate=t.suggest_float("lr", 0.01, 0.25, log=True),
            max_depth=t.suggest_int("max_depth", 2, 5), subsample=t.suggest_float("subsample", 0.6, 1.0), random_state=seed),
        "XGBoost": lambda t: XGBClassifier(
            n_estimators=t.suggest_int("n_est", 25, 120, step=15), learning_rate=t.suggest_float("lr", 0.01, 0.25, log=True),
            max_depth=t.suggest_int("max_depth", 2, 5), subsample=t.suggest_float("subsample", 0.6, 1.0),
            random_state=seed, verbosity=0, n_jobs=1),
        "CatBoost": lambda t: CatBoostClassifier(
            iterations=t.suggest_int("n_est", 25, 120, step=15), learning_rate=t.suggest_float("lr", 0.01, 0.25, log=True),
            depth=t.suggest_int("depth", 2, 5), l2_leaf_reg=t.suggest_float("l2", 1.0, 10.0),
            auto_class_weights="Balanced", random_seed=seed, verbose=0, thread_count=1, allow_writing_files=False),
        "GPC": lambda t: GaussianProcessClassifier(
            kernel=ConstantKernel(t.suggest_float("const", 0.1, 10.0, log=True))
            * Matern(length_scale=t.suggest_float("scale", 0.1, 10.0, log=True), nu=1.5),
            random_state=seed, optimizer=None),
        "MLP": lambda t: MLPClassifier(
            hidden_layer_sizes=CAMADAS[t.suggest_categorical("hidden", list(CAMADAS))],
            alpha=t.suggest_float("alpha", 1e-4, 1e-1, log=True),
            learning_rate_init=t.suggest_float("lr", 1e-3, 5e-2, log=True), max_iter=300, random_state=seed),
    }


def silencia():
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def treina_reg(nome, seed, Xtr, ytr, Xte, yte, n_trials):
    silencia()
    t0 = time.time()
    b = regs(seed)[nome]
    n = len(ytr)
    splits = list(LeaveOneOut().split(Xtr)) if n <= 15 else list(KFold(5, shuffle=True, random_state=seed).split(Xtr))

    def obj(t):
        e = []
        for a, v in splits:
            m = b(t)
            m.fit(Xtr[a], ytr[a])
            e.extend((m.predict(Xtr[v]) - ytr[v]) ** 2)
        return float(np.sqrt(np.mean(e)))

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(obj, n_trials=n_trials)
    oof = np.zeros(n)
    for a, v in splits:
        m = b(st.best_trial)
        m.fit(Xtr[a], ytr[a])
        oof[v] = m.predict(Xtr[v])
    m = b(st.best_trial)
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    return dict(modelo=nome, cv_rmse=float(np.sqrt(mean_squared_error(ytr, oof))), cv_mae=float(mean_absolute_error(ytr, oof)),
                cv_r2=float(r2_score(ytr, oof)), teste_rmse=float(np.sqrt(mean_squared_error(yte, p))),
                teste_mae=float(mean_absolute_error(yte, p)), teste_r2=float(r2_score(yte, p)) if len(yte) > 1 else np.nan,
                teste_pearson=float(pearsonr(yte, p)[0]) if len(yte) > 2 and np.std(p) > 0 else np.nan,
                tempo_s=round(time.time() - t0, 1), params=st.best_params, pred=p.tolist(), fit=m)


def treina_clf(nome, seed, Xtr, ytr, Xte, yte, n_trials):
    silencia()
    t0 = time.time()
    b = clfs(seed)[nome]
    k = min(5, int(min(np.bincount(ytr, minlength=2))))
    splits = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(Xtr, ytr)) if k >= 2 else None

    def obj(t):
        if splits is None:
            b(t)
            return 0.0
        p = np.zeros(len(ytr), int)
        for a, v in splits:
            m = b(t)
            m.fit(Xtr[a], ytr[a])
            p[v] = m.predict(Xtr[v])
        return float(balanced_accuracy_score(ytr, p))

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(obj, n_trials=n_trials if splits is not None else 1)
    m = b(st.best_trial)
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    try:
        auc = float(roc_auc_score(yte, m.predict_proba(Xte)[:, 1])) if len(set(yte)) == 2 else np.nan
    except Exception:
        auc = np.nan
    return dict(modelo=nome, cv_bal_acc=st.best_value if splits is not None else np.nan,
                teste_acc=float(accuracy_score(yte, p)), teste_bal_acc=float(balanced_accuracy_score(yte, p)),
                teste_f1_nao_estavel=float(f1_score(yte, p, pos_label=0, zero_division=0)),
                teste_f1_estavel=float(f1_score(yte, p, pos_label=1, zero_division=0)), teste_auc=auc,
                tempo_s=round(time.time() - t0, 1), params=st.best_params, fit=m)


def matriz(D, chave):
    X = SimpleImputer(strategy="median").fit_transform(np.asarray(D[chave], float))
    return X[:, np.nanstd(X, axis=0) > 0]


def main():
    ap = argparse.ArgumentParser(description="treina os 9 regressores de dG e os 9 classificadores de estabilidade "
                                             "pra cada featurizador, com hiperparametros do optuna")
    ap.add_argument("descritores", help="npz gerado pelo featuriza.py")
    ap.add_argument("banco", help="csv com as colunas np, rotulo (estavel/nao_estavel) e dG")
    ap.add_argument("--saida", default="resultados")
    ap.add_argument("--feats", nargs="*", default=list(FEATS), choices=list(FEATS))
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--divisoes", type=int, default=5)
    ap.add_argument("--teste", type=float, default=0.2)
    ap.add_argument("--dg_min", type=float, default=-2.0)
    ap.add_argument("--dg_max", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--njobs", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.saida, exist_ok=True)

    D = np.load(a.descritores, allow_pickle=True)
    nomes = [str(x) for x in D["names"]]
    idx = {n: i for i, n in enumerate(nomes)}
    ban = pd.read_csv(a.banco)
    ban = ban[ban["np"].isin(idx) & ban["rotulo"].isin(["estavel", "nao_estavel"])].copy()
    fora = (ban["rotulo"] == "estavel") & ((ban["dG"] < a.dg_min) | (ban["dG"] > a.dg_max) | ban["dG"].isna())
    ban.loc[fora, "rotulo"] = "nao_estavel"
    est = ban[ban["rotulo"] == "estavel"].reset_index(drop=True)
    y = est["dG"].values
    yc = (ban["rotulo"] == "estavel").astype(int).values
    print(f"{len(est)} estaveis com dG em [{a.dg_min}, {a.dg_max}] ({int(fora.sum())} fora viraram nao_estavel), "
          f"{int((yc == 0).sum())} nao estaveis | {a.divisoes} divisoes | {a.trials} trials", flush=True)

    XF = {f: matriz(D, FEATS[f]) for f in a.feats}
    faixa = pd.qcut(y, 5, labels=False)

    def tarefa_reg(f, m, tr, te):
        X = XF[f][[idx[n] for n in est["np"]]]
        sc = StandardScaler().fit(X[tr])
        r = treina_reg(m, a.seed, sc.transform(X[tr]), y[tr], sc.transform(X[te]), y[te], a.trials)
        r["featurizador"] = f
        return r

    def tarefa_clf(f, m, tr, te):
        X = XF[f][[idx[n] for n in ban["np"]]]
        sc = StandardScaler().fit(X[tr])
        r = treina_clf(m, a.seed, sc.transform(X[tr]), yc[tr], sc.transform(X[te]), yc[te], a.trials)
        r["featurizador"] = f
        return r

    lin_r, lin_c, preds = [], [], []
    for s in range(a.divisoes):
        t0 = time.time()
        tr, te = train_test_split(np.arange(len(est)), test_size=a.teste, random_state=a.seed + s, stratify=faixa)
        R = Parallel(n_jobs=a.njobs)(delayed(tarefa_reg)(f, m, tr, te) for f in a.feats for m in regs(a.seed))
        for r in R:
            lin_r.append(dict(divisao=s, n_treino=len(tr), n_teste=len(te), params=json.dumps(r.pop("params")),
                              **{k: v for k, v in r.items() if k not in ("pred", "fit")}))
            preds += [dict(divisao=s, featurizador=r["featurizador"], modelo=r["modelo"], np=est["np"][i], dG=y[i], pred=p)
                      for i, p in zip(te, r["pred"])]

        trc, tec = train_test_split(np.arange(len(ban)), test_size=a.teste, random_state=a.seed + s, stratify=yc)
        C = Parallel(n_jobs=a.njobs)(delayed(tarefa_clf)(f, m, trc, tec) for f in a.feats for m in clfs(a.seed))
        for c in C:
            lin_c.append(dict(divisao=s, n_treino=len(trc), n_teste=len(tec), params=json.dumps(c.pop("params")),
                              **{k: v for k, v in c.items() if k != "fit"}))

        for f in a.feats:
            br = min((r for r in R if r["featurizador"] == f), key=lambda r: r["teste_rmse"])
            bc = max((c for c in C if c["featurizador"] == f), key=lambda c: c["teste_bal_acc"])
            print(f"divisao {s} {f:13s} dG: {br['modelo']} RMSE {br['teste_rmse']:.3f} | "
                  f"estabilidade: {bc['modelo']} bal_acc {bc['teste_bal_acc']:.3f}", flush=True)
        print(f"divisao {s} pronta em {time.time() - t0:.0f} s", flush=True)
        pd.DataFrame(lin_r).to_csv(os.path.join(a.saida, "metricas_regressao.csv"), index=False)
        pd.DataFrame(lin_c).to_csv(os.path.join(a.saida, "metricas_classificacao.csv"), index=False)
        pd.DataFrame(preds).to_csv(os.path.join(a.saida, "predicoes_teste.csv"), index=False)

    r = pd.DataFrame(lin_r).groupby(["featurizador", "modelo"])["teste_rmse"].agg(["mean", "std"]).sort_values("mean")
    r.to_csv(os.path.join(a.saida, "resumo_regressao.csv"))
    print(r.head(10))


if __name__ == "__main__":
    main()
