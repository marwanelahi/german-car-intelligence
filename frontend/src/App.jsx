import { useEffect, useState } from "react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const money = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "EUR",
  maximumFractionDigits: 0,
});

const CONFIDENCE = {
  standard: { label: "Standard confidence", tone: "good" },
  caution: { label: "Use with caution", tone: "warn" },
  low_confidence: { label: "Low confidence", tone: "bad" },
};

const START = {
  brand: "",
  model: "",
  year: "2018",
  mileage_km: "60000",
  power_ps: "115",
  fuel_type: "",
  transmission_type: "",
  consumption_l_100km: "",
  co2_g_km: "",
};

const BRAND_NAMES = {
  bmw: "BMW",
  mg: "MG",
  "mercedes-benz": "Mercedes-Benz",
  "rolls-royce": "Rolls-Royce",
  mclaren: "McLaren",
};

function prettyBrand(value) {
  if (BRAND_NAMES[value]) return BRAND_NAMES[value];
  return value
    .split("-")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

function errorText(detail) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => {
        const field = Array.isArray(d.loc) ? d.loc[d.loc.length - 1] : "";
        return field ? `${field}: ${d.msg}` : d.msg;
      })
      .join(" | ");
  }
  return "Something went wrong. Please check the values and try again.";
}

function pick(list, preferred) {
  return list.includes(preferred) ? preferred : list[0] || "";
}

function Header() {
  return (
    <header className="header">
      <div className="logo">GCI</div>
      <div>
        <h1>German Car Intelligence</h1>
        <p className="muted">Used-car price estimates with honest confidence ranges</p>
      </div>
    </header>
  );
}

export default function App() {
  const [options, setOptions] = useState(null);
  const [loadError, setLoadError] = useState("");
  const [form, setForm] = useState(START);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoadError("");
    fetch(`${API_URL}/options`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data) => {
        if (cancelled) return;
        const brand = pick(data.brands, "volkswagen");
        const models = data.models_by_brand[brand] || [];
        setOptions(data);
        setForm((f) => ({
          ...f,
          brand,
          model: pick(models, "Volkswagen Golf"),
          fuel_type: pick(data.fuel_types, "Petrol"),
          transmission_type: pick(data.transmission_types, "Manual"),
        }));
      })
      .catch(() => {
        if (!cancelled) {
          setLoadError(`Could not reach the API at ${API_URL}. Is the backend running?`);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [attempt]);

  if (!options) {
    return (
      <div className="shell">
        <Header />
        <div className="card center">
          {loadError ? (
            <>
              <p className="alert">{loadError}</p>
              <button className="btn" type="button" onClick={() => setAttempt((n) => n + 1)}>
                Try again
              </button>
            </>
          ) : (
            <p className="muted">Loading vehicle options…</p>
          )}
        </div>
      </div>
    );
  }

  const models = options.models_by_brand[form.brand] || [];
  const set = (name) => (e) => setForm((f) => ({ ...f, [name]: e.target.value }));

  const onBrand = (e) => {
    const brand = e.target.value;
    const list = options.models_by_brand[brand] || [];
    setForm((f) => ({ ...f, brand, model: list[0] || "" }));
  };

  async function onSubmit(e) {
    e.preventDefault();
    setError("");
    setResult(null);

    const body = {
      brand: form.brand,
      model: form.model.trim(),
      year: Number(form.year),
      mileage_km: Number(form.mileage_km),
      power_ps: Number(form.power_ps),
      fuel_type: form.fuel_type,
      transmission_type: form.transmission_type,
    };
    if (form.consumption_l_100km !== "") body.consumption_l_100km = Number(form.consumption_l_100km);
    if (form.co2_g_km !== "") body.co2_g_km = Number(form.co2_g_km);

    setLoading(true);
    try {
      const res = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        setError(errorText(data && data.detail));
      } else {
        setResult(data);
      }
    } catch {
      setError(`Could not reach the API at ${API_URL}. Make sure the backend is running.`);
    } finally {
      setLoading(false);
    }
  }

  const tier = result ? CONFIDENCE[result.confidence] || CONFIDENCE.caution : null;
  const span = result ? result.range_high_eur - result.range_low_eur : 0;
  const marker =
    result && span > 0
      ? Math.min(100, Math.max(0, ((result.estimate_eur - result.range_low_eur) / span) * 100))
      : 50;

  return (
    <div className="shell">
      <Header />

      <main className="layout">
        <form className="card" onSubmit={onSubmit}>
          <h2>Vehicle details</h2>
          <div className="grid">
            <label className="field">
              <span>Brand</span>
              <select value={form.brand} onChange={onBrand}>
                {options.brands.map((b) => (
                  <option key={b} value={b}>
                    {prettyBrand(b)}
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              <span>Model</span>
              <input
                list="model-list"
                value={form.model}
                onChange={set("model")}
                placeholder="Choose or type a model"
                maxLength={100}
                required
              />
              <datalist id="model-list">
                {models.map((m) => (
                  <option key={m} value={m} />
                ))}
              </datalist>
            </label>

            <label className="field">
              <span>Registration year</span>
              <input
                type="number"
                value={form.year}
                onChange={set("year")}
                min={options.year_range[0]}
                max={options.year_range[1]}
                step="1"
                required
              />
            </label>

            <label className="field">
              <span>Mileage (km)</span>
              <input
                type="number"
                value={form.mileage_km}
                onChange={set("mileage_km")}
                min="0"
                max={options.mileage_max_km}
                step="1"
                required
              />
            </label>

            <label className="field">
              <span>Power (PS)</span>
              <input
                type="number"
                value={form.power_ps}
                onChange={set("power_ps")}
                min={Math.ceil(options.power_ps_range[0])}
                max={Math.floor(options.power_ps_range[1])}
                step="1"
                required
              />
            </label>

            <label className="field">
              <span>Fuel type</span>
              <select value={form.fuel_type} onChange={set("fuel_type")}>
                {options.fuel_types.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              <span>Transmission</span>
              <select value={form.transmission_type} onChange={set("transmission_type")}>
                {options.transmission_types.map((t) => (
                  <option key={t} value={t}>
                    {t}
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              <span>Consumption (l/100 km) <em>optional</em></span>
              <input
                type="number"
                value={form.consumption_l_100km}
                onChange={set("consumption_l_100km")}
                min="0"
                step="0.1"
                placeholder="Leave blank if unknown"
              />
            </label>

            <label className="field">
              <span>CO₂ (g/km) <em>optional</em></span>
              <input
                type="number"
                value={form.co2_g_km}
                onChange={set("co2_g_km")}
                min="0"
                step="1"
                placeholder="Leave blank if unknown"
              />
            </label>
          </div>

          <button className="btn" type="submit" disabled={loading}>
            {loading ? "Estimating…" : "Estimate price"}
          </button>
        </form>

        <section className="card result" aria-live="polite">
          {!result && !error && (
            <div className="empty">
              <h2>Your estimate</h2>
              <p className="muted">Fill in the vehicle details and press “Estimate price”.</p>
            </div>
          )}

          {error && (
            <p className="alert" role="alert">
              {error}
            </p>
          )}

          {result && (
            <>
              <div className="result-head">
                <span className="eyebrow">Estimated price</span>
                <span className={`badge ${tier.tone}`}>{tier.label}</span>
              </div>
              <p className="price">{money.format(result.estimate_eur)}</p>
              <p className="muted">
                {prettyBrand(result.brand_used)} · {result.model_used} · {result.age_years} {result.age_years === 1 ? "year" : "years"} old
              </p>

              <div className="range">
                <div className="range-bar">
                  <span className="range-marker" style={{ left: `${marker}%` }} />
                </div>
                <div className="range-labels">
                  <span>{money.format(result.range_low_eur)}</span>
                  <span>{money.format(result.range_high_eur)}</span>
                </div>
              </div>
              <p className="small">{result.range_note}</p>

              <div className={`note ${tier.tone}`}>
                <strong>{tier.label}.</strong> {result.confidence_explanation}
              </div>

              {result.warnings.length > 0 && (
                <ul className="warnings">
                  {result.warnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              )}

              <p className="small muted">
                This brand and model appears {result.brand_model_training_count.toLocaleString("en-US")} times
                in the training data. {result.dataset_note}
              </p>
            </>
          )}
        </section>
      </main>

      <footer className="footer">
        {options.dataset_note} Estimates are not valuations or offers.
      </footer>
    </div>
  );
}
