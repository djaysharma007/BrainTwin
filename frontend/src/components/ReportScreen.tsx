import type { ReportResponse } from "../types";

interface ReportScreenProps {
  report: ReportResponse | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}

function pct(x: number): string {
  return `${(x * 100).toFixed(1)}%`;
}

function TrainingCurveSvg({
  curves,
  bestEpoch,
}: {
  curves: ReportResponse["cvae"]["training_curves"];
  bestEpoch: number;
}) {
  if (curves.length === 0) {
    return <p className="text-graphite">Training curves not yet computed.</p>;
  }

  const width = 640;
  const height = 220;
  const padL = 54;
  const padR = 16;
  const padT = 16;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxEpoch = Math.max(...curves.map((c) => c.epoch), 1);
  const allVals = curves.flatMap((c) => [c.train_mse, c.val_mse]);
  const minY = Math.min(...allVals);
  const maxY = Math.max(...allVals);
  const spanY = Math.max(maxY - minY, 1e-5);

  const sx = (e: number) => padL + ((e - 1) / Math.max(maxEpoch - 1, 1)) * plotW;
  const sy = (v: number) => padT + plotH - ((v - minY) / spanY) * plotH;

  const trainPath = curves.map((c, i) => `${i === 0 ? "M" : "L"}${sx(c.epoch).toFixed(1)},${sy(c.train_mse).toFixed(1)}`).join(" ");
  const valPath = curves.map((c, i) => `${i === 0 ? "M" : "L"}${sx(c.epoch).toFixed(1)},${sy(c.val_mse).toFixed(1)}`).join(" ");

  const yTicks = [minY, (minY + maxY) / 2, maxY];
  const xTicks = [1, Math.round(maxEpoch / 2), maxEpoch];

  return (
    <div className="flex flex-col gap-2">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full max-w-[640px] border border-stone rounded-[4px] bg-paper"
        role="img"
        aria-label="Training and validation MSE loss across epochs"
      >
        {/* Grid lines */}
        {yTicks.map((t, i) => (
          <g key={i}>
            <line x1={padL} x2={width - padR} y1={sy(t)} y2={sy(t)} stroke="#CCC5B9" strokeWidth="1" />
            <text x={padL - 8} y={sy(t) + 4} textAnchor="end" fontSize="11" fill="#403D39">
              {t.toFixed(4)}
            </text>
          </g>
        ))}

        {/* X ticks */}
        {xTicks.map((t, i) => (
          <text key={i} x={sx(t)} y={height - 12} textAnchor="middle" fontSize="11" fill="#403D39">
            {t}
          </text>
        ))}

        {/* Best epoch marker */}
        <line
          x1={sx(bestEpoch)}
          x2={sx(bestEpoch)}
          y1={padT}
          y2={padT + plotH}
          stroke="#CCC5B9"
          strokeWidth="1"
          strokeDasharray="4 3"
        />

        {/* Curves */}
        <path d={trainPath} fill="none" stroke="#403D39" strokeWidth="1.75" />
        <path d={valPath} fill="none" stroke="#EB5E28" strokeWidth="2" />
      </svg>
      <div className="flex flex-wrap gap-6 text-xs text-graphite">
        <span>
          <span className="inline-block w-3 h-0.5 bg-graphite align-middle mr-1.5" />
          Training MSE
        </span>
        <span>
          <span className="inline-block w-3 h-0.5 bg-signal align-middle mr-1.5" />
          Validation MSE
        </span>
        <span>Dashed line: selected epoch ({bestEpoch})</span>
      </div>
    </div>
  );
}

function DirectionCurveSvg({
  curve,
}: {
  curve: ReportResponse["cvae"]["simulation_direction"]["curve"];
}) {
  const width = 480;
  const height = 190;
  const padL = 48;
  const padR = 20;
  const padT = 16;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxD = Math.max(
    ...curve.flatMap((p) => [p.autistic_mean_latent_distance_to_c, p.typical_mean_latent_distance_to_c]),
    0.1
  );
  const sx = (a: number) => padL + a * plotW;
  const sy = (d: number) => padT + plotH - (d / maxD) * plotH;

  const autPath = curve
    .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.alpha).toFixed(1)},${sy(p.autistic_mean_latent_distance_to_c).toFixed(1)}`)
    .join(" ");
  const typPath = curve
    .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.alpha).toFixed(1)},${sy(p.typical_mean_latent_distance_to_c).toFixed(1)}`)
    .join(" ");

  return (
    <div className="flex flex-col gap-2">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full max-w-[480px] border border-stone rounded-[4px] bg-paper"
        role="img"
        aria-label="Mean latent Euclidean distance to typical centroid c as alpha increases from 0 to 1"
      >
        {[0, maxD / 2, maxD].map((t, i) => (
          <g key={i}>
            <line x1={padL} x2={width - padR} y1={sy(t)} y2={sy(t)} stroke="#CCC5B9" strokeWidth="1" />
            <text x={padL - 8} y={sy(t) + 4} textAnchor="end" fontSize="11" fill="#403D39">
              {t.toFixed(2)}
            </text>
          </g>
        ))}
        {curve.map((p) => (
          <text key={p.alpha} x={sx(p.alpha)} y={height - 12} textAnchor="middle" fontSize="11" fill="#403D39">
            {p.alpha.toFixed(2)}
          </text>
        ))}
        <path d={typPath} fill="none" stroke="#403D39" strokeWidth="1.75" strokeDasharray="4 3" />
        <path d={autPath} fill="none" stroke="#EB5E28" strokeWidth="2" />
        {curve.map((p) => (
          <circle
            key={p.alpha}
            cx={sx(p.alpha)}
            cy={sy(p.autistic_mean_latent_distance_to_c)}
            r="3"
            fill="#EB5E28"
          />
        ))}
      </svg>
      <div className="flex flex-wrap gap-6 text-xs text-graphite">
        <span>
          <span className="inline-block w-3 h-0.5 bg-signal align-middle mr-1.5" />
          Autistic test subjects
        </span>
        <span>
          <span className="inline-block w-3 h-0.5 bg-graphite align-middle mr-1.5" />
          Typical group test subjects (dashed)
        </span>
        <span>X-axis: α (0 to 1), Y-axis: mean L2 distance to c</span>
      </div>
    </div>
  );
}

export function ReportScreen({ report, loading, error, onRetry }: ReportScreenProps) {
  if (loading) {
    return <p className="text-graphite py-8">Loading model report from the API...</p>;
  }

  if (error) {
    return (
      <div className="border border-stone rounded-[4px] p-4 max-w-2xl">
        <p className="font-semibold text-ink">Failed to load model report</p>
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

  if (!report) {
    return <div className="border border-stone rounded-[4px] p-6 text-graphite">Model report not yet computed.</div>;
  }

  const { baselines, cvae } = report;
  const taTest = baselines.reconstruction.train_average.test;
  const pcaTest = baselines.reconstruction.pca_32.test;
  const cvaeTest = cvae.reconstruction.test;
  const fpRaw = baselines.fingerprinting_half1_to_half2.raw_matrices;
  const fpPca = baselines.fingerprinting_half1_to_half2.pca_32;
  const fpCvae = cvae.fingerprinting_half1_to_half2;
  const spPre = baselines.site_prediction.pre_combat;
  const spPost = baselines.site_prediction.post_combat;
  const ctrl1 = cvae.control_comparison.alpha_1_0;
  const ctrl05 = cvae.control_comparison.alpha_0_5;
  const split = baselines.split_summary;
  const partA = report.part_a;
  const pcaMatched = partA?.pca_matched ?? null;
  const latentDim = cvae.config.latent_dim;

  return (
    <div className="flex flex-col gap-8 max-w-5xl">
      <div className="flex flex-col gap-2">
        <h1 className="text-xl font-semibold text-ink">Model report</h1>
        <p className="text-ink max-w-3xl">
          Evaluation metrics computed on the held-out ABIDE I test split ({split.split_counts.test} subjects) in Fisher z space after ComBat harmonisation. The selected CVAE-{latentDim} (β max = {cvae.config.beta_max.toExponential(0)}) beats predicting the training average ({cvaeTest.mse.toFixed(5)} vs {taTest.mse.toFixed(5)} MSE), but does not beat the 32-dimension PCA baseline ({pcaTest.mse.toFixed(5)} MSE){pcaMatched ? ` or the matched PCA-${pcaMatched.n_components} baseline (${pcaMatched.reconstruction_test.mse.toFixed(5)} MSE)` : ""}.
        </p>
        {partA?.old_test_results_seen_before_part_a && (
          <div role="note" className="border border-stone border-l-4 border-l-signal rounded-[4px] bg-paper px-4 py-2 text-ink max-w-3xl">
            {partA.disclosure}
          </div>
        )}
      </div>

      {/* Summary checklist matching PRD evaluation table */}
      <section className="flex flex-col gap-2">
        <h2 className="text-base font-semibold text-ink">Evaluation checks</h2>
        <div className="overflow-x-auto border border-stone rounded-[4px]">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-stone">
                <th className="px-3 py-2 font-semibold text-ink">Check</th>
                <th className="px-3 py-2 font-semibold text-ink">Result</th>
                <th className="px-3 py-2 font-semibold text-ink">Status</th>
              </tr>
            </thead>
            <tbody>
              <tr className="border-b border-stone">
                <td className="px-3 py-2 font-semibold text-ink">Reconstruction vs training average</td>
                <td className="px-3 py-2 text-ink tabular-nums">
                  CVAE MSE {cvaeTest.mse.toFixed(5)} (r = {cvaeTest.mean_subject_pearson_r.toFixed(4)}) vs training average {taTest.mse.toFixed(5)} (r = {taTest.mean_subject_pearson_r.toFixed(4)})
                </td>
                <td className="px-3 py-2 text-ink">{cvae.checks.beats_train_average ? "Pass" : "Fail"}</td>
              </tr>
              <tr className="border-b border-stone">
                <td className="px-3 py-2 font-semibold text-ink">Against PCA (32 dimensions)</td>
                <td className="px-3 py-2 text-ink tabular-nums">
                  CVAE MSE {cvaeTest.mse.toFixed(5)} (r = {cvaeTest.mean_subject_pearson_r.toFixed(4)}) vs PCA-32 {pcaTest.mse.toFixed(5)} (r = {pcaTest.mean_subject_pearson_r.toFixed(4)}, explained variance {pct(baselines.reconstruction.pca_32.explained_variance_ratio_sum)})
                </td>
                <td className="px-3 py-2 text-ink">{cvae.checks.beats_pca_32 ? "Beats PCA" : "Below PCA"}</td>
              </tr>
              <tr className="border-b border-stone">
                <td className="px-3 py-2 font-semibold text-ink">Half-scan fingerprinting (first half → second half)</td>
                <td className="px-3 py-2 text-ink tabular-nums">
                  Top-1: raw {pct(fpRaw.top1_accuracy)} ({fpRaw.top1_hits}/{fpRaw.n_subjects}), PCA-32 {pct(fpPca.top1_accuracy)} ({fpPca.top1_hits}/{fpPca.n_subjects}), CVAE {pct(fpCvae.top1_accuracy)} ({fpCvae.top1_hits}/{fpCvae.n_subjects}); chance {pct(fpCvae.chance_top1_accuracy)}
                </td>
                <td className="px-3 py-2 text-ink">Reported</td>
              </tr>
              <tr className="border-b border-stone">
                <td className="px-3 py-2 font-semibold text-ink">Simulation at α = 0</td>
                <td className="px-3 py-2 text-ink tabular-nums">
                  Max |Δ Fisher z| = {cvae.simulation_at_zero.max_abs_diff_fisher_z.toExponential(2)}, max |Δr| = {cvae.simulation_at_zero.max_abs_diff_r.toExponential(2)} across {cvae.simulation_at_zero.n_subjects} subjects
                </td>
                <td className="px-3 py-2 text-ink">{cvae.simulation_at_zero.passed ? "Pass" : "Fail"}</td>
              </tr>
              <tr className="border-b border-stone">
                <td className="px-3 py-2 font-semibold text-ink">Simulation direction (α: 0 → 1)</td>
                <td className="px-3 py-2 text-ink tabular-nums">
                  Mean latent distance to c: {cvae.simulation_direction.curve.map((p) => `${p.alpha.toFixed(2)}: ${p.mean_latent_distance_to_c.toFixed(3)}`).join(" → ")}
                </td>
                <td className="px-3 py-2 text-ink">
                  {cvae.simulation_direction.monotonically_decreasing ? "Pass" : "Fail"}
                </td>
              </tr>
              <tr>
                <td className="px-3 py-2 font-semibold text-ink">Control (typical vs autistic change size, α = 1.0)</td>
                <td className="px-3 py-2 text-ink tabular-nums">
                  Autistic mean |Δr| {ctrl1.autistic.mean_abs_delta_r.toFixed(5)} (n={ctrl1.autistic.n_subjects}) vs typical group {ctrl1.typical.mean_abs_delta_r.toFixed(5)} (n={ctrl1.typical.n_subjects})
                </td>
                <td className="px-3 py-2 text-ink">Reported</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* Site prediction before and after ComBat */}
      <section className="flex flex-col gap-2">
        <h2 className="text-base font-semibold text-ink">Scanner site prediction before and after ComBat</h2>
        <p className="text-graphite">
          Classifier: {baselines.site_prediction.classifier}. Lower accuracy after ComBat indicates reduced scanner-site signal.
        </p>
        <div className="overflow-x-auto border border-stone rounded-[4px] max-w-3xl">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-stone">
                <th className="px-3 py-2 font-semibold text-ink">Matrices</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Test accuracy</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Balanced accuracy</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Uniform chance</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Majority class</th>
              </tr>
            </thead>
            <tbody>
              <tr className="border-b border-stone">
                <td className="px-3 py-2 text-ink">Before ComBat</td>
                <td className="px-3 py-2 text-right tabular-nums text-ink">{pct(spPre.accuracy)}</td>
                <td className="px-3 py-2 text-right tabular-nums text-ink">{pct(spPre.balanced_accuracy)}</td>
                <td className="px-3 py-2 text-right tabular-nums text-graphite">{pct(spPre.chance_uniform_accuracy)}</td>
                <td className="px-3 py-2 text-right tabular-nums text-graphite">{pct(spPre.majority_class_accuracy)}</td>
              </tr>
              <tr>
                <td className="px-3 py-2 text-ink">After ComBat</td>
                <td className="px-3 py-2 text-right tabular-nums font-semibold text-ink">{pct(spPost.accuracy)}</td>
                <td className="px-3 py-2 text-right tabular-nums font-semibold text-ink">{pct(spPost.balanced_accuracy)}</td>
                <td className="px-3 py-2 text-right tabular-nums text-graphite">{pct(spPost.chance_uniform_accuracy)}</td>
                <td className="px-3 py-2 text-right tabular-nums text-graphite">{pct(spPost.majority_class_accuracy)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* Reconstruction by model and by sex */}
      <section className="flex flex-col gap-3">
        <h2 className="text-base font-semibold text-ink">Reconstruction metrics (test set)</h2>
        <div className="overflow-x-auto border border-stone rounded-[4px] max-w-3xl">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-stone">
                <th className="px-3 py-2 font-semibold text-ink">Model</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">MSE</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">RMSE</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">MAE</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Mean Pearson r</th>
              </tr>
            </thead>
            <tbody>
              {[
                { label: "Training average", m: taTest },
                { label: "PCA (32 dimensions)", m: pcaTest },
                ...(pcaMatched ? [{ label: `PCA (${pcaMatched.n_components} dimensions, matched)`, m: pcaMatched.reconstruction_test }] : []),
                { label: `CVAE (${latentDim} latent dimensions)`, m: cvaeTest },
              ].map((row) => (
                <tr key={row.label} className="border-b border-stone last:border-b-0">
                  <td className="px-3 py-2 text-ink">{row.label}</td>
                  <td className="px-3 py-2 text-right tabular-nums text-ink">{row.m.mse.toFixed(5)}</td>
                  <td className="px-3 py-2 text-right tabular-nums text-ink">{row.m.rmse.toFixed(5)}</td>
                  <td className="px-3 py-2 text-right tabular-nums text-ink">{row.m.mae.toFixed(5)}</td>
                  <td className="px-3 py-2 text-right tabular-nums text-ink">{row.m.mean_subject_pearson_r.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <h3 className="text-sm font-semibold text-ink mt-1">CVAE and PCA-32 by sex (test set)</h3>
        <div className="overflow-x-auto border border-stone rounded-[4px] max-w-3xl">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-stone">
                <th className="px-3 py-2 font-semibold text-ink">Model</th>
                <th className="px-3 py-2 font-semibold text-ink">Sex</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">n</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">MSE</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Mean Pearson r</th>
              </tr>
            </thead>
            <tbody>
              {(["female", "male"] as const).flatMap((sex) => {
                const c = cvaeTest.by_sex?.[sex];
                const p = pcaTest.by_sex?.[sex];
                const rows = [];
                if (c) {
                  rows.push(
                    <tr key={`cvae-${sex}`} className="border-b border-stone">
                      <td className="px-3 py-1.5 text-ink">CVAE</td>
                      <td className="px-3 py-1.5 text-ink capitalize">{sex}</td>
                      <td className="px-3 py-1.5 text-right tabular-nums text-ink">{c.n_subjects}</td>
                      <td className="px-3 py-1.5 text-right tabular-nums text-ink">{c.mse.toFixed(5)}</td>
                      <td className="px-3 py-1.5 text-right tabular-nums text-ink">{c.mean_subject_pearson_r.toFixed(4)}</td>
                    </tr>
                  );
                }
                if (p) {
                  rows.push(
                    <tr key={`pca-${sex}`} className="border-b border-stone last:border-b-0">
                      <td className="px-3 py-1.5 text-ink">PCA-32</td>
                      <td className="px-3 py-1.5 text-ink capitalize">{sex}</td>
                      <td className="px-3 py-1.5 text-right tabular-nums text-ink">{p.n_subjects}</td>
                      <td className="px-3 py-1.5 text-right tabular-nums text-ink">{p.mse.toFixed(5)}</td>
                      <td className="px-3 py-1.5 text-right tabular-nums text-ink">{p.mean_subject_pearson_r.toFixed(4)}</td>
                    </tr>
                  );
                }
                return rows;
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Fingerprinting table */}
      <section className="flex flex-col gap-2">
        <h2 className="text-base font-semibold text-ink">Half-scan fingerprinting (first half → second half)</h2>
        <p className="text-graphite">
          Valid test subjects: {fpCvae.n_subjects}; excluded due to flat half-scan region:{" "}
          {baselines.fingerprinting_half1_to_half2.n_excluded_test_subjects}. Similarity metric: Pearson correlation.
        </p>
        <div className="overflow-x-auto border border-stone rounded-[4px] max-w-3xl">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-stone">
                <th className="px-3 py-2 font-semibold text-ink">Representation</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Top-1 accuracy</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Top-5 accuracy</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Mean rank</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Chance top-1</th>
              </tr>
            </thead>
            <tbody>
              {[
                { label: "Raw matrices (6,670)", m: fpRaw },
                { label: "PCA (32 dimensions)", m: fpPca },
                ...(pcaMatched
                  ? [{ label: `PCA (${pcaMatched.n_components} dimensions, matched)`, m: pcaMatched.fingerprinting_half1_to_half2 }]
                  : []),
                { label: `CVAE-${latentDim} latent mean`, m: fpCvae },
              ].map((row) => (
                <tr key={row.label} className="border-b border-stone last:border-b-0">
                  <td className="px-3 py-2 text-ink">{row.label}</td>
                  <td className="px-3 py-2 text-right tabular-nums text-ink">
                    {pct(row.m.top1_accuracy)} ({row.m.top1_hits})
                  </td>
                  <td className="px-3 py-2 text-right tabular-nums text-ink">
                    {pct(row.m.top5_accuracy)} ({row.m.top5_hits})
                  </td>
                  <td className="px-3 py-2 text-right tabular-nums text-ink">{row.m.mean_rank.toFixed(1)}</td>
                  <td className="px-3 py-2 text-right tabular-nums text-graphite">{pct(row.m.chance_top1_accuracy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Training curves and validation sweep */}
      <section className="flex flex-col gap-3">
        <h2 className="text-base font-semibold text-ink">CVAE training curves and validation sweep</h2>
        <p className="text-graphite tabular-nums">
          Selected config: β max = {cvae.config.beta_max.toExponential(1)}, lr = {cvae.config.learning_rate}, batch size = {cvae.config.batch_size}, dropout = {cvae.config.dropout}, warm-up = {cvae.config.warmup_epochs} epochs, best epoch = {cvae.config.best_epoch}/{cvae.config.epochs_ran}, seed = {cvae.config.seed}.
        </p>
        <TrainingCurveSvg curves={cvae.training_curves} bestEpoch={cvae.config.best_epoch} />

        <div className="overflow-x-auto border border-stone rounded-[4px] max-w-4xl">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-stone">
                <th className="px-3 py-2 font-semibold text-ink text-right">Latent dim</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">β max</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Best epoch</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Val top-1</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Val MSE</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Val KL</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Active dims</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Std ratio</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Selected</th>
              </tr>
            </thead>
            <tbody>
              {cvae.validation_sweep.map((s) => {
                const d = s.latent_dim ?? latentDim;
                const isSelected = d === latentDim && s.beta_max === cvae.config.beta_max;
                return (
                  <tr
                    key={`${d}-${s.beta_max}`}
                    className={`border-b border-stone last:border-b-0 ${isSelected ? "font-semibold" : ""}`}
                  >
                    <td className="px-3 py-1.5 text-right tabular-nums text-ink">{d}</td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-ink">{s.beta_max.toExponential(0)}</td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-ink">
                      {s.best_epoch}/{s.epochs_ran}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-ink">
                      {s.val_fp_top1_hits !== undefined && s.val_fp_n_subjects !== undefined
                        ? `${s.val_fp_top1_hits}/${s.val_fp_n_subjects} (${pct(s.val_fp_top1_accuracy ?? 0)})`
                        : "—"}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-ink">{s.best_val_mse.toFixed(5)}</td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-ink">{s.best_val_kl.toFixed(2)}</td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-ink">
                      {s.val_active_dims_kl_gt_0_01 !== undefined ? `${s.val_active_dims_kl_gt_0_01}/${d}` : "—"}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums text-ink">
                      {s.val_output_std_ratio !== undefined ? s.val_output_std_ratio.toFixed(3) : "—"}
                    </td>
                    <td className="px-3 py-1.5 text-right text-ink">{isSelected ? "Yes" : "No"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {partA?.validation_fingerprinting_baselines && (
          <p className="text-xs text-graphite tabular-nums">
            Validation half-scan baselines (n = {partA.validation_fingerprinting_baselines.n_valid_subjects}): raw matrices{" "}
            {partA.validation_fingerprinting_baselines.raw_matrices.top1_hits}/{partA.validation_fingerprinting_baselines.n_valid_subjects} (
            {pct(partA.validation_fingerprinting_baselines.raw_matrices.top1_accuracy)}), PCA-32{" "}
            {partA.validation_fingerprinting_baselines.pca_32.top1_hits}/{partA.validation_fingerprinting_baselines.n_valid_subjects} (
            {pct(partA.validation_fingerprinting_baselines.pca_32.top1_accuracy)}).
          </p>
        )}
      </section>

      {/* Part A: Old vs new test results and collapse diagnostics */}
      {partA?.v1_summary && partA.diagnosis_v1 && partA.diagnosis_v2 && (
        <section className="flex flex-col gap-3">
          <h2 className="text-base font-semibold text-ink">Part A: latent collapse diagnosis and old vs new test results</h2>
          <p className="text-ink max-w-3xl">{partA.disclosure}</p>
          <p className="text-graphite max-w-3xl">{partA.diagnosis_v1.summary}</p>
          <div className="overflow-x-auto border border-stone rounded-[4px] max-w-4xl">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr className="border-b border-stone">
                  <th className="px-3 py-2 font-semibold text-ink">Model (test set)</th>
                  <th className="px-3 py-2 font-semibold text-ink text-right">MSE</th>
                  <th className="px-3 py-2 font-semibold text-ink text-right">Mean r</th>
                  <th className="px-3 py-2 font-semibold text-ink text-right">Half-scan top-1</th>
                  <th className="px-3 py-2 font-semibold text-ink text-right">Total KL</th>
                  <th className="px-3 py-2 font-semibold text-ink text-right">Active (&gt;0.01 / &gt;0.1)</th>
                  <th className="px-3 py-2 font-semibold text-ink text-right">Output std ratio</th>
                </tr>
              </thead>
              <tbody>
                <tr className="border-b border-stone">
                  <td className="px-3 py-1.5 text-ink">
                    Previous v1: CVAE-{partA.v1_summary.config.latent_dim} (β={partA.v1_summary.config.beta_max.toExponential(0)})
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">
                    {partA.v1_summary.reconstruction_test.mse.toFixed(5)}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">
                    {partA.v1_summary.reconstruction_test.mean_subject_pearson_r.toFixed(4)}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">
                    {partA.v1_summary.fingerprinting_half1_to_half2.top1_hits}/
                    {partA.v1_summary.fingerprinting_half1_to_half2.n_subjects} (
                    {pct(partA.v1_summary.fingerprinting_half1_to_half2.top1_accuracy)})
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">
                    {partA.diagnosis_v1.test.total_kl.toFixed(2)}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">
                    {partA.diagnosis_v1.test.active_dims_kl_gt_0_01} / {partA.diagnosis_v1.test.active_dims_kl_gt_0_1}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">
                    {partA.diagnosis_v1.test.output_std_ratio.toFixed(3)}
                  </td>
                </tr>
                <tr>
                  <td className="px-3 py-1.5 font-semibold text-ink">
                    Part A v2: CVAE-{latentDim} (β={cvae.config.beta_max.toExponential(0)})
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums font-semibold text-ink">
                    {cvaeTest.mse.toFixed(5)}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums font-semibold text-ink">
                    {cvaeTest.mean_subject_pearson_r.toFixed(4)}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums font-semibold text-ink">
                    {fpCvae.top1_hits}/{fpCvae.n_subjects} ({pct(fpCvae.top1_accuracy)})
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums font-semibold text-ink">
                    {partA.diagnosis_v2.test.total_kl.toFixed(2)}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums font-semibold text-ink">
                    {partA.diagnosis_v2.test.active_dims_kl_gt_0_01} / {partA.diagnosis_v2.test.active_dims_kl_gt_0_1}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums font-semibold text-ink">
                    {partA.diagnosis_v2.test.output_std_ratio.toFixed(3)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
          <p className="text-xs text-graphite tabular-nums">
            Half-scan audit on v1: ID alignment matched = {String(partA.diagnosis_v1.half_scan_audit_test.id_order_matches_test)}, correlation between full scan and mean of halves ={" "}
            {partA.diagnosis_v1.half_scan_audit_test.mean_corr_full_vs_avg_halves.toFixed(4)}, median posterior variance (v1 → v2) ={" "}
            {partA.diagnosis_v1.test.posterior_var_median.toFixed(3)} → {partA.diagnosis_v2.test.posterior_var_median.toFixed(3)}.
          </p>
        </section>
      )}

      {/* Simulation direction and typical control */}
      <section className="flex flex-col gap-3">
        <h2 className="text-base font-semibold text-ink">Simulation direction and typical group control</h2>
        <DirectionCurveSvg curve={cvae.simulation_direction.curve} />
        <p className="text-graphite tabular-nums">
          Typical training reference pool: {cvae.reference_group_summary.total_typical_train_subjects} subjects. Age
          windows used on test set: {cvae.reference_group_summary.min_age_window_years}–
          {cvae.reference_group_summary.max_age_window_years} years (mean{" "}
          {cvae.reference_group_summary.mean_age_window_years.toFixed(2)}); matched counts:{" "}
          {cvae.reference_group_summary.min_reference_count}–{cvae.reference_group_summary.max_reference_count} (mean{" "}
          {cvae.reference_group_summary.mean_reference_count.toFixed(1)}).
        </p>

        <div className="overflow-x-auto border border-stone rounded-[4px] max-w-3xl">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-stone">
                <th className="px-3 py-2 font-semibold text-ink">α</th>
                <th className="px-3 py-2 font-semibold text-ink">Dataset group</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">n</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Mean |Δr|</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Median |Δr|</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Mean L2 Δz</th>
              </tr>
            </thead>
            <tbody>
              {[
                { a: "0.50", g: "Autistic", s: ctrl05.autistic },
                { a: "0.50", g: "Typical group", s: ctrl05.typical },
                { a: "1.00", g: "Autistic", s: ctrl1.autistic },
                { a: "1.00", g: "Typical group", s: ctrl1.typical },
              ].map((row) => (
                <tr key={`${row.a}-${row.g}`} className="border-b border-stone last:border-b-0">
                  <td className="px-3 py-1.5 tabular-nums text-ink">{row.a}</td>
                  <td className="px-3 py-1.5 text-ink">{row.g}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{row.s.n_subjects}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{row.s.mean_abs_delta_r.toFixed(5)}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{row.s.median_abs_delta_r.toFixed(5)}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{row.s.mean_l2_delta_fisher_z.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Split sizes by sex and site */}
      <section className="flex flex-col gap-3">
        <h2 className="text-base font-semibold text-ink">Split sizes and exclusions</h2>
        <p className="text-ink tabular-nums">
          Fetched (quality-checked): {split.fetched_count} · Excluded: {split.excluded_count} (
          {Object.entries(split.excluded_by_reason)
            .map(([k, v]) => `${k}: ${v}`)
            .join(", ")}
          ) · Kept: {split.kept_count} · Train: {split.split_counts.train} · Validation: {split.split_counts.validation}{" "}
          · Test: {split.split_counts.test} across {split.n_sites} sites.
        </p>

        <h3 className="text-sm font-semibold text-ink">By sex</h3>
        <div className="overflow-x-auto border border-stone rounded-[4px] max-w-3xl">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-stone">
                <th className="px-3 py-2 font-semibold text-ink">Sex</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Total</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Train</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Validation</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Test</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Autistic</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Typical group</th>
              </tr>
            </thead>
            <tbody>
              {split.split_by_sex.map((r) => (
                <tr key={r.sex} className="border-b border-stone last:border-b-0">
                  <td className="px-3 py-1.5 text-ink capitalize">{r.sex}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{r.total}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{r.train}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{r.validation}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{r.test}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{r.autistic}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{r.typical}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <h3 className="text-sm font-semibold text-ink">By site</h3>
        <div className="overflow-x-auto border border-stone rounded-[4px] max-w-3xl">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-stone">
                <th className="px-3 py-2 font-semibold text-ink">Site</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Total</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Train</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Validation</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Test</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Autistic</th>
                <th className="px-3 py-2 font-semibold text-ink text-right">Typical group</th>
              </tr>
            </thead>
            <tbody>
              {split.split_by_site.map((r) => (
                <tr key={r.site} className="border-b border-stone last:border-b-0">
                  <td className="px-3 py-1.5 text-ink">{r.site}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{r.total}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{r.train}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{r.validation}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{r.test}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{r.autistic}</td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-ink">{r.typical}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
