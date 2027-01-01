import { useEffect, useMemo, useState } from "react";
import { fetchConnectivity } from "../api";
import type { ConnectivityResponse, Subject } from "../types";
import { BrainView } from "./BrainView";
import { MatrixCanvas } from "./MatrixCanvas";

interface NetworkScreenProps {
  subjects: Subject[];
  selectedSubjectId: string;
  onSelectSubject: (id: string) => void;
  onOpenSimulate: (id: string) => void;
}

export function NetworkScreen({
  subjects,
  selectedSubjectId,
  onSelectSubject,
  onOpenSimulate,
}: NetworkScreenProps) {
  const [data, setData] = useState<ConnectivityResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedRegion, setSelectedRegion] = useState<number>(0);
  const [viewMode, setViewMode] = useState<"matrix" | "brain">("matrix");

  useEffect(() => {
    if (!selectedSubjectId) return;
    let active = true;
    setLoading(true);
    setError(null);
    fetchConnectivity(selectedSubjectId)
      .then((res) => {
        if (!active) return;
        setData(res);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : String(err));
        setData(null);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedSubjectId]);

  const strongest = useMemo(() => {
    if (!data || selectedRegion < 0 || selectedRegion >= data.region_names.length) return [];
    const row = data.matrix[selectedRegion];
    const items = data.region_names
      .map((name, idx) => ({ idx, name, r: row[idx], absR: Math.abs(row[idx]) }))
      .filter((item) => item.idx !== selectedRegion);
    items.sort((a, b) => b.absR - a.absR);
    return items.slice(0, 15);
  }, [data, selectedRegion]);

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-1">
          <h1 className="text-xl font-semibold text-ink">Network connectivity</h1>
          <p className="text-graphite">
            116 × 116 AAL functional connectivity (ComBat-harmonised, displayed as Pearson r). Click a cell or choose a region to inspect its strongest connections.
          </p>
        </div>

        <div className="flex flex-wrap items-end gap-3">
          <div className="flex flex-col gap-1">
            <label htmlFor="network-subject" className="text-xs font-semibold text-ink">
              Test subject
            </label>
            <select
              id="network-subject"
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
          <button
            type="button"
            disabled={!selectedSubjectId}
            onClick={() => onOpenSimulate(selectedSubjectId)}
            className={`rounded-[4px] px-3 py-1.5 font-semibold text-ink ${
              selectedSubjectId ? "bg-signal cursor-pointer" : "bg-stone cursor-not-allowed"
            }`}
          >
            Simulate this subject
          </button>
        </div>
      </div>

      {data && !loading && !error && (
        <div className="border border-stone rounded-[4px] px-4 py-2 text-ink tabular-nums flex flex-wrap gap-x-6 gap-y-1">
          <span>
            <span className="font-semibold">ID:</span> {data.subject.subject_id}
          </span>
          <span>
            <span className="font-semibold">Site:</span> {data.subject.site}
          </span>
          <span>
            <span className="font-semibold">Age:</span> {data.subject.age.toFixed(1)} years
          </span>
          <span>
            <span className="font-semibold">Sex:</span> {data.subject.sex}
          </span>
          <span>
            <span className="font-semibold">Dataset group:</span> {data.subject.diagnosis_label}
          </span>
        </div>
      )}

      {loading && <p className="text-graphite py-8">Loading connectivity matrix...</p>}

      {error && (
        <div className="border border-stone rounded-[4px] p-4 max-w-2xl">
          <p className="font-semibold text-ink">Failed to load connectivity matrix</p>
          <p className="mt-1 text-graphite break-words">{error}</p>
        </div>
      )}

      {!loading && !error && !data && (
        <div className="border border-stone rounded-[4px] p-6 text-graphite">
          Select a test subject to view their connectivity matrix.
        </div>
      )}

      {!loading && !error && data && (
        <div className="flex flex-col gap-4">
          <div className="flex items-center gap-2" role="group" aria-label="Network view mode">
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
              mode="network"
              matrix={data.matrix}
              regionNames={data.region_names}
              selectedRegion={selectedRegion}
              onSelectRegion={setSelectedRegion}
            />
          ) : (
            <div className="flex flex-wrap items-start gap-8">
              <MatrixCanvas
                title="Original connectivity"
                matrix={data.matrix}
                regionNames={data.region_names}
                scaleMax={1.0}
                legendLabel="Pearson r"
                displaySize={464}
                selectedRegion={selectedRegion}
                onSelectRegion={setSelectedRegion}
              />

              <div className="flex-1 min-w-[300px] flex flex-col gap-3">
                <div className="flex flex-col gap-1">
                  <label htmlFor="region-select" className="text-xs font-semibold text-ink">
                    Selected region
                  </label>
                  <select
                    id="region-select"
                    value={selectedRegion}
                    onChange={(e) => setSelectedRegion(Number(e.target.value))}
                    className="rounded-[4px] border border-stone bg-paper px-2 py-1.5 text-ink max-w-md"
                  >
                    {data.region_names.map((name, idx) => (
                      <option key={data.region_indices[idx]} value={idx}>
                        {idx + 1}. {name} ({data.region_indices[idx]})
                      </option>
                    ))}
                  </select>
                </div>

                <div className="border border-stone rounded-[4px] p-3">
                  <div className="text-xs text-graphite">Active region</div>
                  <div className="font-semibold text-ink break-words">
                    {data.region_names[selectedRegion]} (AAL {data.region_indices[selectedRegion]})
                  </div>
                </div>

                <div>
                  <h2 className="text-sm font-semibold text-ink mb-2">
                    15 strongest connections
                  </h2>
                  <div className="overflow-x-auto border border-stone rounded-[4px]">
                    <table className="w-full border-collapse text-left">
                      <thead>
                        <tr className="border-b border-stone">
                          <th className="px-3 py-2 font-semibold text-ink">Region</th>
                          <th className="px-3 py-2 font-semibold text-ink text-right">Pearson r</th>
                        </tr>
                      </thead>
                      <tbody>
                        {strongest.map((item) => (
                          <tr key={item.idx} className="border-b border-stone last:border-b-0">
                            <td className="px-3 py-1.5 break-words">
                              <button
                                type="button"
                                onClick={() => setSelectedRegion(item.idx)}
                                className="text-left underline decoration-stone hover:decoration-ink text-ink cursor-pointer break-words"
                              >
                                {item.name}
                              </button>
                            </td>
                            <td className="px-3 py-1.5 text-right tabular-nums text-ink">
                              {item.r >= 0 ? "+" : ""}
                              {item.r.toFixed(4)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
