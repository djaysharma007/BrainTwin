export type ScreenId = "subjects" | "network" | "simulate" | "report" | "limits";

export interface Subject {
  subject_id: string;
  site: string;
  age: number;
  sex: "male" | "female";
  sex_code: number;
  diagnosis: "autistic" | "typical";
  diagnosis_label: "autistic" | "typical group";
  n_timepoints: number;
}

export interface SubjectsResponse {
  count: number;
  dataset_group_note: string;
  subjects: Subject[];
}

export interface ConnectivityResponse {
  subject: Subject;
  value_scale: string;
  region_indices: string[];
  region_names: string[];
  matrix: number[][];
}

export interface TopChange {
  region_i: number;
  region_j: number;
  region_a: string;
  region_b: string;
  original_r: number;
  simulated_r: number;
  delta_r: number;
  abs_delta_r: number;
}

export interface SimulateResponse {
  subject: Subject;
  alpha: number;
  disclaimer: string;
  value_scale: string;
  region_indices: string[];
  region_names: string[];
  original_matrix: number[][];
  simulated_matrix: number[][];
  difference_matrix: number[][];
  top_changes: TopChange[];
  summary: {
    mean_abs_delta_r: number;
    max_abs_delta_r: number;
    latent_distance_before: number;
    latent_distance_after: number;
  };
  reference_group: {
    group: string;
    sex: string;
    age_window_years: number;
    count: number;
    min_required: number;
  };
}

export interface ReconMetrics {
  n_subjects: number;
  mse: number;
  rmse: number;
  mae: number;
  mean_subject_pearson_r: number;
  median_subject_pearson_r?: number;
  std_subject_pearson_r?: number;
  by_sex?: Record<string, ReconMetrics>;
  by_diagnosis?: Record<string, ReconMetrics>;
}

export interface FingerprintMetrics {
  n_subjects: number;
  top1_accuracy: number;
  top1_hits: number;
  top5_accuracy: number;
  top5_hits: number;
  mean_rank: number;
  median_rank: number;
  chance_top1_accuracy: number;
}

export interface SitePredMetrics {
  n_train: number;
  n_test: number;
  n_train_sites: number;
  n_test_sites: number;
  accuracy: number;
  balanced_accuracy: number;
  chance_uniform_accuracy: number;
  majority_class_accuracy: number;
  converged_n_iter_max: number;
}

export interface ControlGroupStats {
  n_subjects: number;
  mean_abs_delta_r: number;
  median_abs_delta_r: number;
  std_abs_delta_r: number;
  mean_l2_delta_fisher_z: number;
  std_l2_delta_fisher_z: number;
}

export interface DiagnosisSplit {
  n_subjects: number;
  latent_dim: number;
  total_kl: number;
  kl_per_dim: number[];
  kl_per_dim_sorted_desc: number[];
  active_dims_kl_gt_0_01: number;
  active_dims_kl_gt_0_1: number;
  active_dims_var_mu_gt_0_01: number;
  posterior_var_min: number;
  posterior_var_median: number;
  posterior_var_max: number;
  mean_feature_std_true: number;
  mean_feature_std_recon: number;
  output_std_ratio: number;
  mean_l2_from_mean_true: number;
  mean_l2_from_mean_recon: number;
  output_l2_ratio: number;
}

export interface ReportResponse {
  baselines: {
    seed: number;
    space: string;
    latent_dim: number;
    reconstruction: {
      train_average: { validation: ReconMetrics; test: ReconMetrics };
      pca_32: {
        explained_variance_ratio_sum: number;
        validation: ReconMetrics;
        test: ReconMetrics;
      };
    };
    fingerprinting_half1_to_half2: {
      metric: string;
      n_valid_test_subjects: number;
      n_excluded_test_subjects: number;
      raw_matrices: FingerprintMetrics;
      pca_32: FingerprintMetrics;
    };
    site_prediction: {
      classifier: string;
      pre_combat: SitePredMetrics;
      post_combat: SitePredMetrics;
    };
    split_summary: {
      fetched_count: number;
      excluded_count: number;
      excluded_by_reason: Record<string, number>;
      kept_count: number;
      diagnosis_counts: Record<string, number>;
      split_counts: { train: number; validation: number; test: number };
      n_sites: number;
      split_by_site: Array<{
        site: string;
        total: number;
        train: number;
        validation: number;
        test: number;
        autistic: number;
        typical: number;
      }>;
      split_by_sex: Array<{
        sex: string;
        total: number;
        train: number;
        validation: number;
        test: number;
        autistic: number;
        typical: number;
      }>;
      half_scan_test: {
        total_test_subjects: number;
        valid_subjects: number;
        excluded_subjects: number;
        excluded_subject_ids: string[];
      };
    };
  };
  cvae: {
    config: {
      input_dim: number;
      cond_dim: number;
      hidden_dims: number[];
      latent_dim: number;
      dropout: number;
      beta_max: number;
      batch_size: number;
      learning_rate: number;
      warmup_epochs: number;
      early_stop_patience: number;
      best_epoch: number;
      epochs_ran: number;
      seed: number;
      selection_rule?: string;
    };
    validation_sweep: Array<{
      config_key?: string;
      latent_dim?: number;
      beta_max: number;
      best_epoch: number;
      epochs_ran: number;
      best_val_total: number;
      best_val_mse: number;
      best_val_kl: number;
      val_fp_n_subjects?: number;
      val_fp_top1_accuracy?: number;
      val_fp_top1_hits?: number;
      val_fp_top5_accuracy?: number;
      val_fp_mean_rank?: number;
      val_active_dims_kl_gt_0_01?: number;
      val_active_dims_kl_gt_0_1?: number;
      val_output_std_ratio?: number;
    }>;
    training_curves: Array<{
      epoch: number;
      beta: number;
      train_total: number;
      train_mse: number;
      train_kl: number;
      val_total: number;
      val_mse: number;
      val_kl: number;
    }>;
    reconstruction: { validation: ReconMetrics; test: ReconMetrics };
    checks: {
      beats_train_average: boolean;
      beats_pca_32: boolean;
      beats_pca_matched?: boolean;
    };
    fingerprinting_half1_to_half2: FingerprintMetrics;
    simulation_at_zero: {
      n_subjects: number;
      max_abs_diff_fisher_z: number;
      max_abs_diff_r: number;
      passed: boolean;
    };
    simulation_direction: {
      curve: Array<{
        alpha: number;
        mean_latent_distance_to_c: number;
        autistic_mean_latent_distance_to_c: number;
        typical_mean_latent_distance_to_c: number;
      }>;
      monotonically_decreasing: boolean;
    };
    reference_group_summary: {
      min_age_window_years: number;
      max_age_window_years: number;
      mean_age_window_years: number;
      min_reference_count: number;
      max_reference_count: number;
      mean_reference_count: number;
      total_typical_train_subjects: number;
    };
    control_comparison: {
      alpha_0_5: { autistic: ControlGroupStats; typical: ControlGroupStats };
      alpha_1_0: { autistic: ControlGroupStats; typical: ControlGroupStats };
    };
  };
  part_a?: {
    old_test_results_seen_before_part_a: boolean;
    disclosure: string;
    v1_summary: {
      config: { latent_dim: number; beta_max: number; best_epoch: number; epochs_ran: number };
      reconstruction_test: ReconMetrics;
      fingerprinting_half1_to_half2: FingerprintMetrics;
      control_comparison_alpha_1_0: { autistic: ControlGroupStats; typical: ControlGroupStats };
    } | null;
    diagnosis_v1: {
      validation: DiagnosisSplit;
      test: DiagnosisSplit;
      half_scan_audit_test: {
        id_order_matches_test: boolean;
        mean_corr_full_vs_avg_halves: number;
        cvae_latent_icc_median: number;
        by_similarity_mode: Record<
          string,
          Record<"raw" | "pca_32" | "cvae_mu", { n_subjects: number; top1_hits: number; top1_accuracy: number; mean_rank: number }>
        >;
      };
      summary: string;
    } | null;
    diagnosis_v2: {
      validation: DiagnosisSplit;
      test: DiagnosisSplit;
    } | null;
    validation_fingerprinting_baselines: {
      n_valid_subjects: number;
      raw_matrices: FingerprintMetrics;
      pca_32: FingerprintMetrics;
    } | null;
    pca_matched: {
      n_components: number;
      explained_variance_ratio_sum: number;
      reconstruction_test: ReconMetrics;
      fingerprinting_half1_to_half2: FingerprintMetrics;
    } | null;
  };
}
