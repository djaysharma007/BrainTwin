import type { ReportResponse } from "../types";

interface LimitsScreenProps {
  report: ReportResponse | null;
  reportError: string | null;
  onRetry: () => void;
}

export function LimitsScreen({ report, reportError, onRetry }: LimitsScreenProps) {
  const split = report?.baselines.split_summary;
  const female = split?.split_by_sex.find((r) => r.sex === "female");
  const male = split?.split_by_sex.find((r) => r.sex === "male");
  const fpRaw = report?.baselines.fingerprinting_half1_to_half2.raw_matrices;
  const fpPca = report?.baselines.fingerprinting_half1_to_half2.pca_32;
  const fpCvae = report?.cvae.fingerprinting_half1_to_half2;

  return (
    <div className="max-w-3xl flex flex-col gap-6">
      <div className="flex flex-col gap-1">
        <h1 className="text-xl font-semibold text-ink">Limits and data terms</h1>
        <p className="text-graphite">
          What BrainTwin-ASD can and cannot tell you, how the data were processed, and the terms of the dataset.
        </p>
      </div>

      {reportError && (
        <div className="border border-stone rounded-[4px] p-4" role="alert">
          <p className="font-semibold text-ink">Failed to load live evaluation summary</p>
          <p className="mt-1 text-graphite break-words">{reportError}</p>
          <button
            type="button"
            onClick={onRetry}
            className="mt-3 px-3 py-1.5 rounded-[4px] bg-signal text-ink font-semibold cursor-pointer"
          >
            Retry
          </button>
        </div>
      )}

      <section className="border-t border-stone pt-4 flex flex-col gap-2">
        <h2 className="text-base font-semibold text-ink">What the model cannot tell you</h2>
        <p className="text-ink">
          Every simulation output is a model-generated hypothesis produced by moving a subject’s latent representation toward the average of matched typical training subjects. It is not a diagnosis, not a clinical assessment, and not a prediction of how a real brain would respond to therapy or change over time.
        </p>
        <p className="text-ink">
          Passing the evaluation checks confirms mathematical consistency (for example, that α = 0 returns the original input and latent distance falls monotonically as α moves from 0 to 1). None of those checks shows that a simulated change would occur in a real person.
        </p>
        {report && fpRaw && fpPca && fpCvae ? (
          <p className="text-ink tabular-nums">
            On this ABIDE I split, the selected CVAE-{report.cvae.config.latent_dim} improves over predicting the training average (MSE{" "}
            {report.cvae.reconstruction.test.mse.toFixed(5)} vs{" "}
            {report.baselines.reconstruction.train_average.test.mse.toFixed(5)}) but{" "}
            {report.cvae.checks.beats_pca_32 ? "beats" : "does not beat"} a 32-dimension linear PCA baseline (MSE{" "}
            {report.baselines.reconstruction.pca_32.test.mse.toFixed(5)})
            {report.part_a?.pca_matched
              ? ` or a matched PCA-${report.part_a.pca_matched.n_components} baseline (MSE ${report.part_a.pca_matched.reconstruction_test.mse.toFixed(5)})`
              : ""}
            . In the half-scan fingerprinting check, the CVAE latent mean matched {fpCvae.top1_hits} of{" "}
            {fpCvae.n_subjects} test subjects, compared with {fpPca.top1_hits} for PCA-32
            {report.part_a?.pca_matched
              ? `, ${report.part_a.pca_matched.fingerprinting_half1_to_half2.top1_hits} for PCA-${report.part_a.pca_matched.n_components}`
              : ""}
            {" "}and {fpRaw.top1_hits} for raw matrices (chance: {(fpCvae.chance_top1_accuracy * 100).toFixed(1)}%).
            {report.part_a?.old_test_results_seen_before_part_a && report.part_a.v1_summary
              ? ` Earlier v1 test results (${report.part_a.v1_summary.fingerprinting_half1_to_half2.top1_hits}/${report.part_a.v1_summary.fingerprinting_half1_to_half2.n_subjects}) were seen before Part A tuning.`
              : ""}{" "}
            Autistic and typical group change sizes at α = 1.0 are close (
            {report.cvae.control_comparison.alpha_1_0.autistic.mean_abs_delta_r.toFixed(5)} vs{" "}
            {report.cvae.control_comparison.alpha_1_0.typical.mean_abs_delta_r.toFixed(5)} mean |Δr|), so shifts should
            not be read as group-specific effects.
          </p>
        ) : (
          <p className="text-graphite">Live evaluation summary will appear here once the API report loads.</p>
        )}
      </section>

      <section className="border-t border-stone pt-4 flex flex-col gap-2">
        <h2 className="text-base font-semibold text-ink">Harmonisation and dataset labels</h2>
        <p className="text-ink">
          ComBat site harmonisation is fitted strictly on the training split and preserves age, sex, and dataset diagnosis group as covariates. Because those same covariate columns are supplied when transforming validation and test data with the fitted model, harmonising validation and test matrices uses their ABIDE dataset labels.
        </p>
        <p className="text-ink">
          The diagnosis group shown throughout this app comes directly from ABIDE I’s phenotypic file. The app never trains or runs a diagnosis classifier and never predicts a label.
        </p>
      </section>

      <section className="border-t border-stone pt-4 flex flex-col gap-2">
        <h2 className="text-base font-semibold text-ink">Sample balance and exclusions</h2>
        {split && male && female ? (
          <>
            <p className="text-ink tabular-nums">
              ABIDE I is predominantly male: after quality filtering and dropping flat regions, {male.total} of{" "}
              {split.kept_count} kept subjects are male and {female.total} are female. Because of this imbalance,
              reconstruction results are reported separately by sex on the Model report screen, and matched typical
              reference groups for older or female subjects may require wider age windows to reach 20 subjects.
            </p>
            <p className="text-ink tabular-nums">
              Of {split.fetched_count} quality-checked recordings downloaded from the Preprocessed Connectomes Project,{" "}
              {split.excluded_count} were excluded because at least one AAL region had zero variance across the
              recording (primarily inferior cerebellar regions outside scanner field-of-view). Several (site, diagnosis)
              cells are small, so some cells have zero validation or test samples; every site appears in the training
              split.
            </p>
          </>
        ) : (
          <p className="text-graphite">
            Split counts and exclusion totals will appear here once the API report loads.
          </p>
        )}
      </section>

      <section className="border-t border-stone pt-4 flex flex-col gap-2">
        <h2 className="text-base font-semibold text-ink">Data source and terms</h2>
        <p className="text-ink">
          This app uses ABIDE I from the Preprocessed Connectomes Project (CPAC pipeline, AAL 116-region atlas, band-pass filtered 0.01–0.1 Hz, no global signal regression, quality-checked). ABIDE I is released for non-commercial research use only. Raw recordings and subject-level artifacts are kept outside the repository.
        </p>
        <p className="text-graphite">
          Source references: Di Martino et al. (2014), “The Autism Brain Imaging Data Exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism,” Molecular Psychiatry; Preprocessed Connectomes Project (nilearn ABIDE PCP documentation).
        </p>
      </section>

      <section className="border-t border-stone pt-4 flex flex-col gap-2">
        <h2 className="text-base font-semibold text-ink">Terminology</h2>
        <p className="text-ink">
          This interface uses neutral wording — “autistic” and “typical group” — reflecting ABIDE I’s phenotypic categories without normative clinical claims.
        </p>
      </section>
    </div>
  );
}
