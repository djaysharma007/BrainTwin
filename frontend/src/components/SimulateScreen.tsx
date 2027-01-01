import { useEffect, useState } from "react";
import { runSimulation } from "../api";
import type { SimulateResponse, Subject } from "../types";
import { BrainView } from "./BrainView";
import { MatrixCanvas } from "./MatrixCanvas";

interface SimulateScreenProps {
  subjects: Subject[];
  selectedSubjectId: string;
  onSelectSubject: (id: string) => void;
}

const FIXED_DISCLAIMER = "Model-generated hypothesis. Not a diagnosis or a treatment prediction.";

function csvEscape(value: string | number): string {
  const s = String(value);
  if (s.includes(",") || s.includes('"') || s.includes("\n")) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function SimulateScreen({ subjects, selectedSubjectId, onSelectSubject }: SimulateScreenProps) {
  const [alphaInput, setAlphaInput] = useState<string>("0.50");
  const [alphaValue, setAlphaValue] = useState<number>(0.5);
  const [result, setResult] = useState<SimulateResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<"matrix" | "brain">("matrix");
  const [selectedRegion, setSelectedRegion] = useState<number>(0);

  async function executeSimulation(subjectId: string, alpha: number) {
    if (!subjectId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await runSimulation(subjectId, alpha);
      setResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (!selectedSubjectId) return;
    void executeSimulation(selectedSubjectId, alphaValue);
    // Run automatically when switching subject, keeping the current valid alpha.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedSubjectId]);

  function handleSliderChange(val: string) {
    const num = Number(val);
    setAlphaInput(num.toFixed(2));
    setAlphaValue(num);
    setValidationError(null);
  }

  function handleNumberChange(val: string) {
    setAlphaInput(val);
    if (val.trim() === "") {
      setValidationError("Enter a number between 0 and 1.");
      return;
    }
    const num = Number(val);
    if (!Number.isFinite(num) || num < 0 || num > 1) {
      setValidationError("Alpha must be between 0 and 1.");
      return;
    }
    setValidationError(null);
    setAlphaValue(num);
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (validationError || !selectedSubjectId) return;
    const num = Number(alphaInput);
    if (!Number.isFinite(num) || num < 0 || num > 1) {
      setValidationError("Alpha must be between 0 and 1.");
      return;
    }
    setAlphaValue(num);
    void executeSimulation(selectedSubjectId, num);
  }

  function handleResetZero() {
    setAlphaInput("0.00");
    setAlphaValue(0);
    setValidationError(null);
    if (selectedSubjectId) {
      void executeSimulation(selectedSubjectId, 0);
    }
  }

  function handleExportCsv() {
    if (!result) return;
    const header = [
      "rank",
      "subject_id",
      "alpha",
      "region_a",
      "region_b",
      "original_r",
      "simulated_r",
      "delta_r",
    ];
    const rows = result.top_changes.map((c, idx) =>
      [
        idx + 1,
        result.subject.subject_id,
        result.alpha.toFixed(4),
        c.region_a,
        c.region_b,
        c.original_r.toFixed(6),
        c.simulated_r.toFixed(6),
        c.delta_r.toFixed(6),
      ]
        .map(csvEscape)
        .join(",")
    );
    const csv = [header.join(","), ...rows].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `braintwin_${result.subject.subject_id}_alpha_${result.alpha.toFixed(2)}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  const canRun = Boolean(selectedSubjectId) && !validationError && !loading;

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-2">
        <h1 className="text-xl font-semibold text-ink">Simulate connectivity shift</h1>

        {/* Always-visible research disclaimer */}
        <div
          role="note"
          className="border border-stone border-l-4 border-l-signal rounded-[4px] bg-paper px-4 py-2 text-ink font-semibold max-w-3xl"
        >
          {result ? result.disclaimer : FIXED_DISCLAIMER}
        </div>
      </div>

      {/* Controls */}
      <form
        onSubmit={handleSubmit}
        className="border border-stone rounded-[4px] p-4 flex flex-wrap items-end gap-6 bg-paper"
      >
        <div className="flex flex-col gap-1">
          <label htmlFor="simulate-subject" className="text-xs font-semibold text-ink">
            Test subject
          </label>
          <select
            id="simulate-subject"
            value={selectedSubjectId}
            onChange={(e) => onSelectSubject(e.target.value)}
            className="rounded-[4px] border border-stone bg-paper px-2 py-1.5 text-ink tabular-nums"
          >
            {subjects.map((s) => (
              <option key={s.subject_id} value={s.subject_id}>
                {s.subject_id} · {s.site} · {s.age.toFixed(1)}y · {s.sex} · {s.diagnosis_label}
              </option>
            ))}
          </select>
        </div>

        <div className="flex flex-col gap-1 w-56">
          <label htmlFor="alpha-slider" className="text-xs font-semibold text-ink tabular-nums">
            Simulation strength α: {alphaValue.toFixed(2)}
          </label>
          <input
            id="alpha-slider"
            type="range"
            min="0"
            max="1"
            step="0.01"
            value={alphaValue}
            onChange={(e) => handleSliderChange(e.target.value)}
            className="bt-slider my-2"
          />
        </div>

        <div className="flex flex-col gap-1">
          <label htmlFor="alpha-number" className="text-xs font-semibold text-ink">
            Exact α (0 to 1)
          </label>
          <input
            id="alpha-number"
            type="number"
            min="0"
            max="1"
            step="0.01"
            value={alphaInput}
            onChange={(e) => handleNumberChange(e.target.value)}
            className="w-24 rounded-[4px] border border-stone bg-paper px-2 py-1.5 text-ink tabular-nums"
          />
        </div>

        <div className="flex items-center gap-2">
          <button
            type="submit"
            disabled={!canRun}
            className={`rounded-[4px] px-4 py-1.5 font-semibold text-ink ${
              canRun ? "bg-signal cursor-pointer" : "bg-stone cursor-not-allowed"
            }`}
          >
            {loading ? "Running..." : "Run simulation"}
          </button>
          <button
            type="button"
            disabled={loading || !selectedSubjectId}
            onClick={handleResetZero}
            className="rounded-[4px] border border-stone bg-paper px-3 py-1.5 text-ink cursor-pointer"
          >
            Set α = 0
          </button>
          <button
            type="button"
            disabled={!result || loading}
            onClick={handleExportCsv}
            className={`rounded-[4px] border border-ink px-3 py-1.5 font-semibold text-ink ${
              result && !loading ? "bg-paper cursor-pointer" : "bg-stone border-stone cursor-not-allowed"
            }`}
          >
            Export CSV
          </button>
        </div>

        {validationError && (
          <p className="w-full text-xs font-semibold text-ink" role="alert">
            Invalid input: {validationError}
          </p>
        )}
      </form>

      {error && (
        <div className="border border-stone rounded-[4px] p-4 max-w-2xl" role="alert">
          <p className="font-semibold text-ink">Simulation failed</p>
          <p className="mt-1 text-graphite break-words">{error}</p>
        </div>
      )}

      {!result && loading && <p className="text-graphite py-8">Running CPU simulation...</p>}

      {!result && !loading && !error && (
        <div className="border border-stone rounded-[4px] p-6 text-graphite">
          Select a test subject and run a simulation.
        </div>
      )}

      {result && (
        <div className="flex flex-col gap-6">
          {/* Reference group and latent distance summary */}
          <div className="border border-stone rounded-[4px] p-3 text-ink tabular-nums flex flex-col gap-1 max-w-4xl">
            <div>
              <span className="font-semibold">Subject:</span> {result.subject.subject_id} · {result.subject.site} ·{" "}
              {result.subject.age.toFixed(1)} years · {result.subject.sex} · dataset group:{" "}
              {result.subject.diagnosis_label}
            </div>
            <div>
              <span className="font-semibold">Reference group:</span> {result.reference_group.count} typical training
              subjects ({result.reference_group.sex}, age within ±{result.reference_group.age_window_years} years;
              minimum required: {result.reference_group.min_required}).
            </div>
            <div>
              <span className="font-semibold">Applied α:</span> {result.alpha.toFixed(2)} ·{" "}
              <span className="font-semibold">Latent distance to c:</span>{" "}
              {result.summary.latent_distance_before.toFixed(4)} → {result.summary.latent_distance_after.toFixed(4)} ·{" "}
              <span className="font-semibold">Mean |Δr|:</span> {result.summary.mean_abs_delta_r.toFixed(5)} ·{" "}
              <span className="font-semibold">Max |Δr|:</span> {result.summary.max_abs_delta_r.toFixed(5)}
            </div>
          </div>

          {/* View toggle: Matrix view | Brain view */}
          <div className="flex items-center gap-2" role="group" aria-label="Simulate view mode">
            <button
              type="button"
              aria-pressed={viewMode === "matrix"}
              onClick={() => setViewMode("matrix")}
              className={`rounded-[4px] border px-3 py-1 text-sm font-semibold cursor-pointer ${
                viewMode === "matrix" ? "border-ink bg-ink text-paper" : "border-stone bg-paper text-ink"
              }`}
            >
              Matrix view
            </button>
            <button
              type="button"
              aria-pressed={viewMode === "brain"}
              onClick={() => setViewMode("brain")}
              className={`rounded-[4px] border px-3 py-1 text-sm font-semibold cursor-pointer ${
                viewMode === "brain" ? "border-ink bg-ink text-paper" : "border-stone bg-paper text-ink"
              }`}
            >
              Brain view
            </button>
          </div>

          {viewMode === "brain" ? (
            <BrainView
              mode="simulate"
              matrix={result.original_matrix}
              simulatedMatrix={result.simulated_matrix}
              differenceMatrix={result.difference_matrix}
              regionNames={result.region_names}
              selectedRegion={selectedRegion}
              onSelectRegion={setSelectedRegion}
            />
          ) : (
            <div className="flex flex-wrap gap-6 items-start">
              <MatrixCanvas
                title="Original"
                matrix={result.original_matrix}
                regionNames={result.region_names}
                scaleMax={1.0}
                legendLabel="Pearson r"
                displaySize={348}
              />
              <MatrixCanvas
                title={`Simulated (α = ${result.alpha.toFixed(2)})`}
                matrix={result.simulated_matrix}
                regionNames={result.region_names}
                scaleMax={1.0}
                legendLabel="Pearson r"
                displaySize={348}
              />
              <MatrixCanvas
                title="Difference (simulated − original)"
                matrix={result.difference_matrix}
                regionNames={result.region_names}
                scaleMax={0.25}
                clampedEnds
                legendLabel="Pearson Δr"
                displaySize={348}
              />
            </div>
          )}

          {/* Top 20 largest changes */}
          <div className="flex flex-col gap-2">
            <h2 className="text-base font-semibold text-ink">20 largest connection changes</h2>
            <p className="text-graphite">
              Ranked by absolute change |Δr| in Pearson r after applying x + decode(z′) − decode(z) in Fisher z and
              converting both original and simulated vectors with tanh.
            </p>
            <div className="overflow-x-auto border border-stone rounded-[4px]">
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr className="border-b border-stone">
                    <th className="px-3 py-2 font-semibold text-ink text-right">Rank</th>
                    <th className="px-3 py-2 font-semibold text-ink">Region A</th>
                    <th className="px-3 py-2 font-semibold text-ink">Region B</th>
                    <th className="px-3 py-2 font-semibold text-ink text-right">Original r</th>
                    <th className="px-3 py-2 font-semibold text-ink text-right">Simulated r</th>
                    <th className="px-3 py-2 font-semibold text-ink text-right">Change Δr</th>
                  </tr>
                </thead>
                <tbody>
                  {result.top_changes.map((c, idx) => (
                    <tr key={`${c.region_i}-${c.region_j}`} className="border-b border-stone last:border-b-0">
                      <td className="px-3 py-1.5 text-right tabular-nums text-graphite">{idx + 1}</td>
                      <td className="px-3 py-1.5 text-ink break-words">{c.region_a}</td>
                      <td className="px-3 py-1.5 text-ink break-words">{c.region_b}</td>
                      <td className="px-3 py-1.5 text-right tabular-nums text-ink">
                        {c.original_r >= 0 ? "+" : ""}
                        {c.original_r.toFixed(4)}
                      </td>
                      <td className="px-3 py-1.5 text-right tabular-nums text-ink">
                        {c.simulated_r >= 0 ? "+" : ""}
                        {c.simulated_r.toFixed(4)}
                      </td>
                      <td className="px-3 py-1.5 text-right tabular-nums font-semibold text-ink">
                        {c.delta_r >= 0 ? "+" : ""}
                        {c.delta_r.toFixed(4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
