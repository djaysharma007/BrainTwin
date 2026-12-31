import { useMemo, useState } from "react";
import type { Subject } from "../types";

interface SubjectsScreenProps {
  subjects: Subject[];
  note: string;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
  onOpenNetwork: (subjectId: string) => void;
  onOpenSimulate: (subjectId: string) => void;
}

type SortKey = "subject_id" | "site" | "age" | "sex" | "diagnosis_label";
type SortDir = "asc" | "desc";

export function SubjectsScreen({
  subjects,
  note,
  loading,
  error,
  onRetry,
  onOpenNetwork,
  onOpenSimulate,
}: SubjectsScreenProps) {
  const [search, setSearch] = useState("");
  const [siteFilter, setSiteFilter] = useState("all");
  const [groupFilter, setGroupFilter] = useState("all");
  const [sexFilter, setSexFilter] = useState("all");
  const [sortKey, setSortKey] = useState<SortKey>("subject_id");
  const [sortDir, setSortDir] = useState<SortDir>("asc");

  const sites = useMemo(() => {
    return Array.from(new Set(subjects.map((s) => s.site))).sort();
  }, [subjects]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    const rows = subjects.filter((s) => {
      if (siteFilter !== "all" && s.site !== siteFilter) return false;
      if (groupFilter !== "all" && s.diagnosis !== groupFilter) return false;
      if (sexFilter !== "all" && s.sex !== sexFilter) return false;
      if (q && !s.subject_id.toLowerCase().includes(q) && !s.site.toLowerCase().includes(q)) return false;
      return true;
    });

    rows.sort((a, b) => {
      let cmp = 0;
      if (sortKey === "age") {
        cmp = a.age - b.age;
      } else {
        cmp = a[sortKey].localeCompare(b[sortKey]);
      }
      return sortDir === "asc" ? cmp : -cmp;
    });
    return rows;
  }, [subjects, search, siteFilter, groupFilter, sexFilter, sortKey, sortDir]);

  function toggleSort(key: SortKey) {
    if (sortKey === key) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(key);
      setSortDir("asc");
    }
  }

  function sortIndicator(key: SortKey): string {
    if (sortKey !== key) return "";
    return sortDir === "asc" ? " (asc)" : " (desc)";
  }

  function clearFilters() {
    setSearch("");
    setSiteFilter("all");
    setGroupFilter("all");
    setSexFilter("all");
  }

  if (loading) {
    return <p className="text-graphite py-8">Loading test subjects from the API...</p>;
  }

  if (error) {
    return (
      <div className="border border-stone rounded-[4px] p-4 max-w-2xl">
        <p className="font-semibold text-ink">Failed to load test subjects</p>
        <p className="mt-1 text-graphite break-words">{error}</p>
        <button
          type="button"
          onClick={onRetry}
          className="mt-4 px-3 py-1.5 rounded-[4px] bg-signal text-ink font-semibold cursor-pointer"
        >
          Retry
        </button>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-1">
        <h1 className="text-xl font-semibold text-ink">Test subjects</h1>
        <p className="text-graphite max-w-3xl">
          {note} Showing {filtered.length} of {subjects.length} held-out ABIDE I test subjects.
        </p>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap items-end gap-4 border border-stone rounded-[4px] p-4 bg-paper">
        <div className="flex flex-col gap-1">
          <label htmlFor="subject-search" className="text-xs font-semibold text-ink">
            Search ID or site
          </label>
          <input
            id="subject-search"
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="e.g. 50003 or NYU"
            className="w-48 rounded-[4px] border border-stone bg-paper px-2 py-1.5 text-ink"
          />
        </div>

        <div className="flex flex-col gap-1">
          <label htmlFor="site-filter" className="text-xs font-semibold text-ink">
            Site
          </label>
          <select
            id="site-filter"
            value={siteFilter}
            onChange={(e) => setSiteFilter(e.target.value)}
            className="rounded-[4px] border border-stone bg-paper px-2 py-1.5 text-ink"
          >
            <option value="all">All sites</option>
            {sites.map((site) => (
              <option key={site} value={site}>
                {site}
              </option>
            ))}
          </select>
        </div>

        <div className="flex flex-col gap-1">
          <label htmlFor="group-filter" className="text-xs font-semibold text-ink">
            Dataset group
          </label>
          <select
            id="group-filter"
            value={groupFilter}
            onChange={(e) => setGroupFilter(e.target.value)}
            className="rounded-[4px] border border-stone bg-paper px-2 py-1.5 text-ink"
          >
            <option value="all">All groups</option>
            <option value="autistic">Autistic</option>
            <option value="typical">Typical group</option>
          </select>
        </div>

        <div className="flex flex-col gap-1">
          <label htmlFor="sex-filter" className="text-xs font-semibold text-ink">
            Sex
          </label>
          <select
            id="sex-filter"
            value={sexFilter}
            onChange={(e) => setSexFilter(e.target.value)}
            className="rounded-[4px] border border-stone bg-paper px-2 py-1.5 text-ink"
          >
            <option value="all">All</option>
            <option value="female">Female</option>
            <option value="male">Male</option>
          </select>
        </div>

        <button
          type="button"
          onClick={clearFilters}
          className="rounded-[4px] border border-stone bg-paper px-3 py-1.5 text-ink cursor-pointer"
        >
          Clear filters
        </button>
      </div>

      {/* Table */}
      {filtered.length === 0 ? (
        <div className="border border-stone rounded-[4px] p-6 text-graphite">
          No test subjects match the current filters.
        </div>
      ) : (
        <div className="overflow-x-auto border border-stone rounded-[4px]">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-stone bg-paper">
                <th className="px-3 py-2 font-semibold text-ink">
                  <button type="button" onClick={() => toggleSort("subject_id")} className="cursor-pointer font-semibold">
                    ID{sortIndicator("subject_id")}
                  </button>
                </th>
                <th className="px-3 py-2 font-semibold text-ink">
                  <button type="button" onClick={() => toggleSort("site")} className="cursor-pointer font-semibold">
                    Site{sortIndicator("site")}
                  </button>
                </th>
                <th className="px-3 py-2 font-semibold text-ink text-right">
                  <button type="button" onClick={() => toggleSort("age")} className="cursor-pointer font-semibold">
                    Age (years){sortIndicator("age")}
                  </button>
                </th>
                <th className="px-3 py-2 font-semibold text-ink">
                  <button type="button" onClick={() => toggleSort("sex")} className="cursor-pointer font-semibold">
                    Sex{sortIndicator("sex")}
                  </button>
                </th>
                <th className="px-3 py-2 font-semibold text-ink">
                  <button
                    type="button"
                    onClick={() => toggleSort("diagnosis_label")}
                    className="cursor-pointer font-semibold"
                  >
                    Dataset group{sortIndicator("diagnosis_label")}
                  </button>
                </th>
                <th className="px-3 py-2 font-semibold text-ink">Actions</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((subject) => (
                <tr
                  key={subject.subject_id}
                  className="border-b border-stone last:border-b-0"
                >
                  <td className="px-3 py-2 tabular-nums font-semibold text-ink">{subject.subject_id}</td>
                  <td className="px-3 py-2 text-ink">{subject.site}</td>
                  <td className="px-3 py-2 tabular-nums text-right text-ink">{subject.age.toFixed(1)}</td>
                  <td className="px-3 py-2 text-ink capitalize">{subject.sex}</td>
                  <td className="px-3 py-2 text-ink">{subject.diagnosis_label}</td>
                  <td className="px-3 py-2">
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => onOpenNetwork(subject.subject_id)}
                        className="rounded-[4px] border border-ink bg-paper px-2 py-1 text-xs font-semibold text-ink cursor-pointer"
                      >
                        Network
                      </button>
                      <button
                        type="button"
                        onClick={() => onOpenSimulate(subject.subject_id)}
                        className="rounded-[4px] bg-signal px-2 py-1 text-xs font-semibold text-ink cursor-pointer"
                      >
                        Simulate
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
