import json
import sys
import time

from fastapi.testclient import TestClient

from api.main import app

failures = 0


def check(name, condition, detail=""):
    global failures
    status = "PASS" if condition else "FAIL"
    if not condition:
        failures += 1
    print(f"[test] {status}: {name} {detail}")


def main():
    with open("models/guardrails.json", encoding="utf-8") as f:
        g = json.load(f)

    # Most common brand/model in the training data
    count, brand, model = max(
        (c, b, m) for b, ms in g["known_models"].items() for m, c in ms.items()
    )
    print(f"[test] most common model: {brand} / {model} ({count} training rows)")

    base = {
        "brand": brand, "model": model, "year": 2018, "mileage_km": 60000,
        "power_ps": 110, "fuel_type": "Petrol", "transmission_type": "Manual",
    }

    with TestClient(app) as client:
        r = client.get("/health")
        check("health endpoint", r.status_code == 200 and r.json()["model_loaded"], r.json().get("scikit_learn_matches_guardrails"))

        r = client.get("/options")
        o = r.json()
        check("options endpoint", r.status_code == 200 and len(o["brands"]) > 10 and brand in o["models_by_brand"],
              f"({len(o['brands'])} brands)")

        r = client.post("/predict", json=base)
        d = r.json()
        print("[test] example response: " + json.dumps(d))
        check("normal car -> 200", r.status_code == 200)
        check("normal car -> standard confidence", d.get("confidence") == "standard", d.get("confidence"))
        check("range surrounds estimate", d["range_low_eur"] < d["estimate_eur"] < d["range_high_eur"])
        check("age computed as 2023 - year", d["age_years"] == 5, d["age_years"])
        estimate_normal = d["estimate_eur"]

        r = client.post("/predict", json={**base, "brand": brand.upper(), "model": model.upper()})
        check("upper-case brand/model gives the same estimate",
              r.status_code == 200 and r.json()["estimate_eur"] == estimate_normal)

        r = client.post("/predict", json={**base, "year": 1998, "mileage_km": 150000})
        d = r.json()
        check("old car -> caution + warning", d.get("confidence") == "caution" and len(d.get("warnings", [])) > 0,
              d.get("confidence"))

        r = client.post("/predict", json={**base, "model": "Zzz Unknown Model"})
        d = r.json()
        check("unknown model -> low_confidence", r.status_code == 200 and d.get("confidence") == "low_confidence"
              and d.get("brand_model_training_count") == 0, d.get("confidence"))

        r = client.post("/predict", json={**base, "consumption_l_100km": 99, "co2_g_km": 9999})
        d = r.json()
        check("invalid consumption/co2 ignored with warnings", r.status_code == 200 and len(d.get("warnings", [])) >= 2)

        r = client.post("/predict", json={**base, "consumption_l_100km": 5.5, "co2_g_km": 125})
        check("optional consumption/co2 accepted", r.status_code == 200)

        r = client.post("/predict", json={**base, "brand": "notabrand"})
        check("unknown brand -> 422", r.status_code == 422)
        r = client.post("/predict", json={**base, "year": 2030})
        check("year 2030 -> 422", r.status_code == 422)
        r = client.post("/predict", json={**base, "year": 1990})
        check("year 1990 -> 422", r.status_code == 422)
        r = client.post("/predict", json={**base, "fuel_type": "Steam"})
        check("bad fuel type -> 422", r.status_code == 422)
        r = client.post("/predict", json={**base, "mileage_km": -5})
        check("negative mileage -> 422", r.status_code == 422)
        r = client.post("/predict", json={**base, "power_ps": 5000})
        check("power 5000 -> 422", r.status_code == 422)

        start = time.perf_counter()
        for _ in range(20):
            client.post("/predict", json=base)
        ms = (time.perf_counter() - start) / 20 * 1000
        print(f"[test] average time per prediction: {ms:.0f} ms")

    print(f"[test] {'ALL TESTS PASSED' if failures == 0 else str(failures) + ' TEST(S) FAILED'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
