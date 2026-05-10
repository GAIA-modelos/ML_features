import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

function Header({ onRun, loading, error, palette }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", gap: "20px", alignItems: "flex-start" }}>
      <div>
        <h2 style={{ margin: 0 }}>Prediction</h2>
        <p style={{ color: "#475569", maxWidth: "760px", lineHeight: 1.6 }}>
          Ejecuta inferencia sobre blind test, revisa distribution shift, compara la distribución de predicciones con training y descarga el CSV final.
        </p>
        {error ? <p style={{ color: palette.red }}>{error}</p> : null}
      </div>
      <button
        onClick={onRun}
        disabled={loading}
        style={{
          background: palette.blue,
          color: "#ffffff",
          border: "none",
          borderRadius: "12px",
          padding: "12px 18px",
          fontWeight: 700,
          cursor: loading ? "not-allowed" : "pointer",
        }}
      >
        {loading ? "Running..." : "Run"}
      </button>
    </div>
  );
}

function buildHistogramBins(values, binCount) {
  if (!values?.length) {
    return [];
  }

  const minValue = Math.min(...values);
  const maxValue = Math.max(...values);
  const rawBinWidth = (maxValue - minValue) / binCount || 1;
  const bins = Array.from({ length: binCount }, (_, index) => ({
    label: `${(minValue + rawBinWidth * index).toFixed(1)}-${(minValue + rawBinWidth * (index + 1)).toFixed(1)}`,
    count: 0,
  }));

  values.forEach((value) => {
    const rawIndex = Math.floor((value - minValue) / rawBinWidth);
    const binIndex = Math.min(Math.max(rawIndex, 0), binCount - 1);
    bins[binIndex].count += 1;
  });

  return bins;
}

function downloadPredictionsCsv(predictions) {
  const csvContent = ["target_pred", ...predictions.map((value) => `${value}`)].join("\n");
  const csvBlob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const csvUrl = URL.createObjectURL(csvBlob);
  const downloadAnchor = document.createElement("a");
  downloadAnchor.href = csvUrl;
  downloadAnchor.setAttribute("download", "predictions.csv");
  document.body.appendChild(downloadAnchor);
  downloadAnchor.click();
  document.body.removeChild(downloadAnchor);
  URL.revokeObjectURL(csvUrl);
}

export default function PredictionSection({
  data,
  onRun,
  loading,
  error,
  sectionCardStyle,
  palette,
}) {
  const histogramPredictions = buildHistogramBins(data?.predictions ?? [], 20);
  const shiftRows = Object.entries(data?.shift_analysis ?? {});
  const distributionComparison = data?.distribution_comparison ?? {};

  return (
    <div style={{ display: "grid", gap: "20px" }}>
      <section style={sectionCardStyle}>
        <Header onRun={onRun} loading={loading} error={error} palette={palette} />
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Distribución de predicciones</h3>
        <div style={{ width: "100%", height: 340 }}>
          <ResponsiveContainer>
            <BarChart data={histogramPredictions}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="label" angle={-25} textAnchor="end" height={90} />
              <YAxis />
              <Tooltip />
              <Bar dataKey="count" fill={palette.blue} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p style={{ color: "#475569", marginBottom: 0 }}>
          Comparación estadística con training target: KS p-value {Number(distributionComparison.ks_pvalue ?? 0).toFixed(4)}.
        </p>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>KS test por feature</h3>
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse" }}>
            <thead>
              <tr>
                {["feature", "ks_stat", "ks_pvalue", "shift_detected"].map((column) => (
                  <th key={column} style={{ textAlign: "left", padding: "12px", borderBottom: "1px solid #e2e8f0" }}>
                    {column}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {shiftRows.map(([feature, values]) => (
                <tr key={feature}>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{feature}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{Number(values.ks_stat ?? 0).toFixed(4)}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9" }}>{Number(values.ks_pvalue ?? 0).toFixed(4)}</td>
                  <td style={{ padding: "12px", borderBottom: "1px solid #f1f5f9", color: values.shift_detected ? palette.red : palette.green }}>
                    {values.shift_detected ? "True" : "False"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "16px" }}>
        {[
          ["Pred mean", distributionComparison.pred_mean],
          ["Pred std", distributionComparison.pred_std],
          ["Train mean", distributionComparison.train_mean],
          ["Train std", distributionComparison.train_std],
          ["Out of range", data?.out_of_range_count],
        ].map(([label, value]) => (
          <div key={label} style={sectionCardStyle}>
            <h3 style={{ marginTop: 0 }}>{label}</h3>
            <p style={{ marginBottom: 0, fontSize: "1.6rem", fontWeight: 800 }}>
              {Number(value ?? 0).toFixed(4)}
            </p>
          </div>
        ))}
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Intervalos de predicción</h3>
        <p style={{ margin: "0 0 10px 0" }}>
          Cobertura: {Number(data?.prediction_intervals?.coverage_level ?? 0).toFixed(2)}
        </p>
        <p style={{ margin: 0 }}>
          Ancho promedio: {Number(data?.prediction_intervals?.width_mean ?? 0).toFixed(4)}
        </p>
      </section>

      <section style={sectionCardStyle}>
        <h3 style={{ marginTop: 0 }}>Descarga</h3>
        <button
          onClick={() => downloadPredictionsCsv(data?.predictions ?? [])}
          disabled={!data?.predictions?.length}
          style={{
            background: palette.green,
            color: "#ffffff",
            border: "none",
            borderRadius: "12px",
            padding: "12px 18px",
            fontWeight: 700,
            cursor: !data?.predictions?.length ? "not-allowed" : "pointer",
            opacity: !data?.predictions?.length ? 0.6 : 1,
          }}
        >
          Descargar CSV de predicciones
        </button>
      </section>
    </div>
  );
}
