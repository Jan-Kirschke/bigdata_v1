export type GarmentClass = "blazer" | "hoodie" | "jacket" | "other";

export interface RunConfigSummary {
  run_name: string;
  clean_strategy: string;
  split_seed: number;
  backbone: string;
  loss: string;
  augmentation: string;
  sampler: string;
  epochs: number;
  other_threshold: number;
}

export interface RunMetrics {
  accuracy: number;
  macro_f1: number;
  outerwear_recall: number;
  per_class_recall: Record<GarmentClass, number>;
  per_class_f1: Record<GarmentClass, number>;
  false_negatives_outerwear: number;
  false_positives_other: number;
  wasted_care_minutes: number;
}

export interface RunIndexEntry {
  run_id: string;
  created_at: string;
  config: RunConfigSummary;
  metrics: RunMetrics;
}

export interface RunIndex {
  runs: RunIndexEntry[];
}

export interface ThresholdPoint {
  threshold: number;
  macro_f1: number;
  outerwear_recall: number;
  hoodie_recall: number;
  false_negatives_outerwear: number;
  wasted_care_minutes: number;
}

export interface RunDetail extends RunIndexEntry {
  classes: GarmentClass[];
  split_counts: Record<string, number>;
  history: Array<{ epoch: number; train_loss: number; val_loss: number }>;
  confusion_matrix: number[][];
  binary_confusion_matrix: number[][];
  threshold_sweep: ThresholdPoint[];
}

export type ErrorType = "ok" | "fn_outerwear" | "fp_other" | "outerwear_class_confusion";

export interface PredictionRow {
  rel_path: string;
  true_label: GarmentClass;
  pred_label: GarmentClass;
  is_correct: boolean;
  error_type: ErrorType;
  probs: Record<GarmentClass, number>;
}

export type OverrideAction = "relabel" | "drop" | "keep";

export interface LabelOverrideEntry {
  rel_path: string;
  corrected_label: GarmentClass | "";
  action: OverrideAction;
  note: string;
}

export interface LabelSuspectRow {
  rank: number;
  rel_path: string;
  folder_label: GarmentClass;
  suggested_label: GarmentClass;
  mismatch_score: number;
  suspect_score: number;
  min_all_dist: number;
  probs: Record<GarmentClass, number>;
}

export interface AuditIssueRow {
  rel_path: string;
  issue_type: string;
  detail: string;
}

