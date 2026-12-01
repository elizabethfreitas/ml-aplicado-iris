"""Script de inferência reproduzível para o projeto Iris (CETAM - ML Aplicado)."""

import json
from pathlib import Path
import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


def carregar_artefatos():
    clf = joblib.load(MODELS_DIR / "modelo_classificacao.joblib")
    reg = joblib.load(MODELS_DIR / "modelo_regressao.joblib")
    with open(REPORTS_DIR / "metricas.json", encoding="utf-8") as f:
        metricas = json.load(f)
    return clf, reg, metricas


def prever_flor(comp_sepala: float, larg_sepala: float, comp_petala: float, larg_petala: float) -> dict:
    clf, reg, _ = carregar_artefatos()

    entrada_cls = pd.DataFrame([{
        "comp_sepala": comp_sepala,
        "larg_sepala": larg_sepala,
        "comp_petala": comp_petala,
        "larg_petala": larg_petala,
    }])
    especie_prevista = clf.predict(entrada_cls)[0]
    probs = dict(zip(clf.classes_, [round(float(p), 4) for p in clf.predict_proba(entrada_cls)[0]]))

    entrada_reg = pd.DataFrame([{
        "comp_sepala": comp_sepala,
        "larg_sepala": larg_sepala,
        "larg_petala": larg_petala,
        "especie": especie_prevista,
    }])
    comp_petala_estimado = round(float(reg.predict(entrada_reg)[0]), 3)

    return {
        "especie_prevista": especie_prevista,
        "probabilidades": probs,
        "comp_petala_estimado_cm": comp_petala_estimado,
    }


if __name__ == "__main__":
    _, _, metricas = carregar_artefatos()
    print("=== Métricas consolidadas no teste ===")
    print(json.dumps(metricas, indent=2, ensure_ascii=False))

    exemplo = prever_flor(comp_sepala=5.9, larg_sepala=3.0, comp_petala=4.2, larg_petala=1.3)
    print("\n=== Exemplo de inferência ===")
    print(json.dumps(exemplo, indent=2, ensure_ascii=False))
