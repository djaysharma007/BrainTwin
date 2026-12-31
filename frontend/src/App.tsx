import { useCallback, useEffect, useState } from "react";
import { fetchReport, fetchSubjects } from "./api";
import { LimitsScreen } from "./components/LimitsScreen";
import { NetworkScreen } from "./components/NetworkScreen";
import { ReportScreen } from "./components/ReportScreen";
import { SimulateScreen } from "./components/SimulateScreen";
import { SubjectsScreen } from "./components/SubjectsScreen";
import type { ReportResponse, ScreenId, Subject } from "./types";

const NAV_ITEMS: Array<{ id: ScreenId; label: string }> = [
  { id: "subjects", label: "Subjects" },
  { id: "network", label: "Network" },
  { id: "simulate", label: "Simulate" },
  { id: "report", label: "Model report" },
  { id: "limits", label: "Limits" },
];

export function App() {
  const [screen, setScreen] = useState<ScreenId>("subjects");
  const [subjects, setSubjects] = useState<Subject[]>([]);
  const [datasetNote, setDatasetNote] = useState("");
  const [subjectsLoading, setSubjectsLoading] = useState(true);
  const [subjectsError, setSubjectsError] = useState<string | null>(null);
  const [selectedSubjectId, setSelectedSubjectId] = useState<string>("");

  const [report, setReport] = useState<ReportResponse | null>(null);
  const [reportLoading, setReportLoading] = useState(false);
  const [reportError, setReportError] = useState<string | null>(null);

  const loadSubjects = useCallback(async () => {
    setSubjectsLoading(true);
    setSubjectsError(null);
    try {
      const data = await fetchSubjects();
      setSubjects(data.subjects);
      setDatasetNote(data.dataset_group_note);
      setSelectedSubjectId((prev) => prev || data.subjects[0]?.subject_id || "");
    } catch (err: unknown) {
      setSubjectsError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubjectsLoading(false);
    }
  }, []);

  const loadReport = useCallback(async () => {
    setReportLoading(true);
    setReportError(null);
    try {
      const data = await fetchReport();
      setReport(data);
    } catch (err: unknown) {
      setReportError(err instanceof Error ? err.message : String(err));
    } finally {
      setReportLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSubjects();
  }, [loadSubjects]);

  useEffect(() => {
    if ((screen === "report" || screen === "limits") && !report && !reportLoading && !reportError) {
      void loadReport();
    }
  }, [screen, report, reportLoading, reportError, loadReport]);

  function openNetwork(subjectId: string) {
    setSelectedSubjectId(subjectId);
    setScreen("network");
  }

  function openSimulate(subjectId: string) {
    setSelectedSubjectId(subjectId);
    setScreen("simulate");
  }

  return (
    <div className="min-h-screen bg-paper text-ink flex flex-col">
      {/* Top navigation bar */}
      <header className="bg-ink text-paper border-b border-stone">
        <div className="max-w-[1280px] mx-auto px-4 md:px-6 h-12 flex items-center gap-8">
          <button
            type="button"
            onClick={() => setScreen("subjects")}
            className="font-semibold text-base text-paper whitespace-nowrap cursor-pointer"
          >
            BrainTwin-ASD
          </button>

          <nav aria-label="Primary navigation" className="flex items-center gap-1 h-full overflow-x-auto">
            {NAV_ITEMS.map((item) => {
              const active = screen === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setScreen(item.id)}
                  aria-current={active ? "page" : undefined}
                  className={`h-full px-3 text-sm whitespace-nowrap cursor-pointer border-b-2 ${
                    active
                      ? "border-signal text-paper font-semibold"
                      : "border-transparent text-stone hover:text-paper font-normal"
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main left-aligned content */}
      <main className="flex-1 max-w-[1280px] w-full mx-auto px-4 md:px-6 py-6">
        {screen === "subjects" && (
          <SubjectsScreen
            subjects={subjects}
            note={datasetNote}
            loading={subjectsLoading}
            error={subjectsError}
            onRetry={() => void loadSubjects()}
            onOpenNetwork={openNetwork}
            onOpenSimulate={openSimulate}
          />
        )}

        {screen === "network" && (
          <NetworkScreen
            subjects={subjects}
            selectedSubjectId={selectedSubjectId}
            onSelectSubject={setSelectedSubjectId}
            onOpenSimulate={openSimulate}
          />
        )}

        {screen === "simulate" && (
          <SimulateScreen
            subjects={subjects}
            selectedSubjectId={selectedSubjectId}
            onSelectSubject={setSelectedSubjectId}
          />
        )}

        {screen === "report" && (
          <ReportScreen
            report={report}
            loading={reportLoading}
            error={reportError}
            onRetry={() => void loadReport()}
          />
        )}

        {screen === "limits" && (
          <LimitsScreen report={report} reportError={reportError} onRetry={() => void loadReport()} />
        )}
      </main>
    </div>
  );
}

export default App;
