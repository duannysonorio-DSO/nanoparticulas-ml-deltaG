import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
from ase.data import atomic_numbers
from ase.io import read

warnings.filterwarnings("ignore")

METAIS = ["Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
          "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
          "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"]

PAULING = {"Sc": 1.36, "Ti": 1.54, "V": 1.63, "Cr": 1.66, "Mn": 1.55, "Fe": 1.83, "Co": 1.88, "Ni": 1.91, "Cu": 1.90,
           "Zn": 1.65, "Y": 1.22, "Zr": 1.33, "Nb": 1.60, "Mo": 2.16, "Tc": 1.90, "Ru": 2.20, "Rh": 2.28, "Pd": 2.20,
           "Ag": 1.93, "Cd": 1.69, "Hf": 1.30, "Ta": 1.50, "W": 2.36, "Re": 1.90, "Os": 2.20, "Ir": 2.20, "Pt": 2.28,
           "Au": 2.54, "Hg": 2.00}

PROPRIEDADES = ["dipole_polarizability", "lattice_constant", "specific_heat_capacity", "vdw_radius",
                "covalent_radius_pyykko", "en_pauling", "heat_of_formation", "vdw_radius_uff", "abundance_crust",
                "en_ghosh", "vdw_radius_alvarez", "atomic_weight", "atomic_radius_rahm", "covalent_radius_pyykko_double",
                "covalent_radius_pyykko_triple", "molar_heat_capacity", "miedema_molar_volume",
                "miedema_electron_density", "en_robles_bartolotti", "reserve_distribution"]

_cache = {}


def indice_H(atoms):
    h = np.where(np.array(atoms.get_chemical_symbols()) == "H")[0]
    if len(h) == 0:
        raise ValueError("estrutura sem H")
    return h[0]


def mace(atoms):
    if "mace" not in _cache:
        from mace.calculators import mace_mp
        _cache["mace"] = mace_mp(model="small", device="cpu", default_dtype="float32")
    d = _cache["mace"].get_descriptors(atoms, invariants_only=True)
    return d[indice_H(atoms)]


def soap(atoms):
    if "soap" not in _cache:
        from dscribe.descriptors import SOAP
        pesos = {m: atomic_numbers[m] / 100.0 for m in METAIS}
        _cache["soap"] = SOAP(species=METAIS, r_cut=6.0, n_max=8, l_max=6, sigma=0.3, periodic=False,
                              compression={"mode": "mu2", "species_weighting": pesos}, sparse=False)
    h = indice_H(atoms)
    metais = atoms[[i for i in range(len(atoms)) if i != h]]
    return np.asarray(_cache["soap"].create(metais, centers=[atoms.positions[h]])[0]).flatten()


def uma(atoms):
    h = indice_H(atoms)
    simb = np.array(atoms.get_chemical_symbols())
    m = simb != "H"
    d = np.linalg.norm(atoms.positions[m] - atoms.positions[h], axis=1)
    z = np.array([atomic_numbers[s] for s in simb[m]]) / 100.0
    en = np.array([PAULING[s] for s in simb[m]]) / 3.0
    g = np.exp(-((d[:, None] - np.linspace(1.4, 6.5, 64)[None]) ** 2) / (2 * 0.20 ** 2))
    inv = 1.0 / np.maximum(d, 1.0)
    return np.concatenate([g.sum(0), (g * z[:, None]).sum(0), (g * en[:, None]).sum(0), (g * inv[:, None]).sum(0)])


def magpie(atoms):
    from pymatgen.core import Composition
    if "magpie" not in _cache:
        from matminer.featurizers.composition import ElementProperty
        _cache["magpie"] = ElementProperty.from_preset("magpie")
    f = atoms.get_chemical_formula()
    if f not in _cache:
        _cache[f] = np.array(_cache["magpie"].featurize(Composition(f)), dtype=float)
    return _cache[f]

def alignn(poscar):
    import torch
    from alignn.graphs import Graph
    from jarvis.io.vasp.inputs import Poscar
    if "alignn" not in _cache:
        from alignn.models.alignn_atomwise_pure import ALIGNNAtomWisePure, ALIGNNAtomWisePureConfig
        from alignn.pretrained import get_alignn2_model
        p = get_alignn2_model("matpes_pbe_ff")
        cfg = json.load(open(p["config.json"]))
        mod = ALIGNNAtomWisePure(ALIGNNAtomWisePureConfig(**cfg["model"]))
        mod.load_state_dict(torch.load(p["best_model.pt"], map_location="cpu", weights_only=False))
        mod.eval()
        _cache["alignn"] = (mod, cfg)
    mod, cfg = _cache["alignn"]
    at = Poscar.from_file(poscar).atoms
    g, lg = Graph.atom_dgl_multigraph(at, neighbor_strategy="pure_torch", cutoff=float(cfg.get("cutoff", 5.0)),
                                      max_neighbors=int(cfg.get("max_neighbors", 12)),
                                      atom_features=cfg.get("atom_features", "cgcnn"),
                                      use_canonize=bool(cfg.get("use_canonize", False)))
    with torch.no_grad():
        z = mod.angle_embedding(lg.edata["h"]) if len(mod.alignn_layers) > 0 else None
        x = mod.atom_embedding(g.ndata["atom_features"])
        y = mod.edge_embedding(torch.norm(g.edata["r"], dim=1)) if hasattr(mod, "edge_embedding") else None
        for camada in mod.alignn_layers:
            x, y, z = camada(g, lg, x, y, z)
        for camada in mod.gcn_layers:
            x, y = camada(g, x, y)
    h = [str(e) for e in at.elements].index("H")
    return x[h].cpu().numpy()


def tabela_atomica():
    from mendeleev.fetch import fetch_table
    t = fetch_table("elements")
    t = t[(t["block"] == "d") & ~t["atomic_number"].between(57, 71) & ~t["atomic_number"].between(89, 103)]
    t = t.set_index("symbol")[PROPRIEDADES].astype(float)
    return t.fillna(t.mean())


def core_shell(nome):
    n = nome[2:] if nome.startswith("NP") else nome
    return n.split("@") if "@" in n else (n, n)


def main():
    ap = argparse.ArgumentParser(description="calcula os 8 descritores das NPs a partir do POSCAR com H (nao relaxado)")
    ap.add_argument("pasta", help="pasta com as NPs: <pasta>/NP.../ads/<sitio>/POSCAR")
    ap.add_argument("--sitio", default=None, help="nome da pasta do sitio (padrao: a primeira de cada NP)")
    ap.add_argument("--todos-sitios", action="store_true", help="featuriza todos os sitios de cada NP")
    ap.add_argument("--parte", default="1/1", help="divide o trabalho, ex: 2/4 faz a segunda de 4 partes")
    ap.add_argument("--saida", default="descritores.npz")
    args = ap.parse_args()

    tarefas = []
    for root, dirs, _ in os.walk(args.pasta, followlinks=True):
        dirs.sort()
        if "ads" not in dirs:
            continue
        p = os.path.relpath(root, args.pasta).replace(os.sep, "/")
        ads = os.path.join(root, "ads")
        ss = sorted(s for s in os.listdir(ads) if os.path.isfile(os.path.join(ads, s, "POSCAR")))
        if args.todos_sitios:
            tarefas += [(p, s) for s in ss]
        elif args.sitio or ss:
            tarefas.append((p, args.sitio or ss[0]))
        dirs.remove("ads")
    k, n = map(int, args.parte.split("/"))
    tarefas = tarefas[k - 1::n]

    atom = tabela_atomica()
    nomes, sitios, falhas = [], [], []
    F = {k: [] for k in ["mace", "uma", "soap", "magpie", "alignn", "atomic"]}
    t0 = time.time()
    for i, (p, s) in enumerate(tarefas, 1):
        pos = os.path.join(args.pasta, p, "ads", s, "POSCAR")
        if not os.path.isfile(pos):
            falhas.append(f"{p}/{s}")
            continue
        try:
            at = read(pos, format="vasp")
            c, sh = core_shell(p.split("/")[0])
            v = [mace(at), uma(at), soap(at), magpie(at), alignn(pos),
                 np.concatenate([atom.loc[c].values, atom.loc[sh].values])]
        except Exception as e:
            print(f"{p}/{s}: erro {e!r}")
            falhas.append(f"{p}/{s}")
            continue
        nomes.append(p)
        sitios.append(s)
        for k, x in zip(F, v):
            F[k].append(np.asarray(x, dtype=np.float64 if k == "atomic" else np.float32).astype(np.float64))
        if i % 100 == 0:
            print(f"{i}/{len(tarefas)} ({time.time() - t0:.0f} s)", flush=True)
    if not nomes:
        sys.exit("nenhuma NP featurizada")
    M = {k: np.vstack(v) for k, v in F.items()}
    np.savez_compressed(args.saida, names=np.array(nomes), sitios=np.array(sitios),
                        X_mace=M["mace"], X_mace2=M["mace"][:, :128], X_uma=M["uma"], X_uma2=M["uma"][:, :128],
                        X_soap=M["soap"], X_magpie=M["magpie"], X_alignn=M["alignn"], X_atomic=M["atomic"])
    print(f"{len(nomes)} estruturas salvas em {args.saida} ({time.time() - t0:.0f} s)")
    print({k: v.shape[1] for k, v in M.items()})
    if falhas:
        print("sem descritor:", falhas)


if __name__ == "__main__":
    main()
