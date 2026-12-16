export type TaskType = 'classification' | 'regression'

export interface ApiHealth {
  project: string
  status: string
  version: string
  message: string
}

export interface DatasetUpload {
  id: number
  filename: string
  original_filename: string
  file_format: string
  file_size_bytes: number
  status: string
  created_at: string
}

export interface DatasetColumnProfile {
  data_type: string
  missing_values: number
  unique_values: number
  statistics?: {
    mean: number | null
    median: number | null
    minimum: number | null
    maximum: number | null
  }
}

export interface DatasetProfile {
  dataset_id: number
  filename: string
  original_filename: string
  file_format: string
  file_size_bytes: number
  status: string
  created_at: string
  profiling: {
    total_rows: number
    total_columns: number
    total_missing_values: number
    duplicate_rows: number
    columns: Record<string, DatasetColumnProfile>
  }
  data_quality: {
    completeness_score: number
    uniqueness_score: number
    overall_quality_score: number
  }
}

export type TabularScalar = string | number | boolean | null
export type TabularRecord = Record<string, TabularScalar>

export interface TabularData {
  records: TabularRecord[]
}

export interface DriftRequest {
  reference_data: TabularData
  current_data: TabularData
}

export interface DriftResponse {
  status: 'success'
  dataset_drift: boolean
  drifted_features: string[]
  total_features: number
  drift_share: number
  feature_drift: Record<
    string,
    {
      drift_detected: boolean
      p_value: number
      threshold: number
      method: string | null
    }
  >
  monitoring_engine: string
}

export interface PerformanceRequest {
  y_true: TabularScalar[]
  y_pred: TabularScalar[]
  task_type: TaskType
}

export interface PerformanceResponse {
  task_type: TaskType
  metrics: Record<string, number | null>
}

export interface MonitoringReportRequest {
  reference_data: TabularData
  current_data: TabularData
  y_true?: TabularScalar[]
  y_pred?: TabularScalar[]
  task_type?: TaskType
  baseline_metrics?: {
    task_type: TaskType
    metrics: Record<string, number>
  }
}

export interface MonitoringReportResponse {
  monitoring_status: 'completed'
  drift_status: 'success'
  drift: DriftResponse
  performance_status: 'success' | 'unavailable'
  performance: PerformanceResponse | null
  performance_available: boolean
  baseline_comparison: {
    status: 'compared' | 'unavailable' | 'incompatible'
    task_type: TaskType | null
    metric_differences: Record<string, number>
    unmatched_metrics: string[]
    comparison_semantics: 'current_minus_baseline'
    degradation_assessed: false
    reason: string | null
  } | null
  warnings: string[]
  timestamp: string
}

export interface RecommendationRequest {
  task_type: TaskType
  objective_metric: string
  dataset_signature?: string
  exact_dataset_matching: boolean
  result_count: number
  ranking_policy?: 'aei-pareto-v1'
  explanation_enabled: boolean
}

export interface ExperimentRecommendation {
  rank: number | null
  relative_score: number | null
  run_id: string | null
  template_id: string | null
  source: 'historical' | 'approved_template'
  model_name: string
  task_type: TaskType
  objective_metric: string
  objective_direction: 'maximize' | 'minimize'
  training_cv_score: number | null
  runtime_seconds: number | null
  trial_count: number | null
  resource_cost: {
    value: number
    unit: 'cpu_seconds' | 'gpu_seconds' | 'joules' | 'usd'
    resource_profile_id: string
  } | null
  configuration_id: string
  configuration: Record<string, string | number | boolean | null> | null
  pareto_front: number | null
  evidence_notes: string[]
  missing_evidence: string[]
  data_provenance: 'validated_training_cv' | 'approved_automl_template'
  archive_explanation: string | null
}

export interface RecommendationResponse {
  status: 'success'
  task_type: TaskType
  objective_metric: string
  data_source: 'mlflow_experiment_history'
  historical_experiment_count: number
  eligible_experiment_count: number
  excluded_experiment_count: number
  exclusion_reasons: Record<string, number>
  cold_start: boolean
  ranking_policy_version: 'aei-pareto-v1'
  recommendations: ExperimentRecommendation[]
  explanation_status: 'generated' | 'fallback' | 'disabled'
  explanation_summary: string | null
  training_started: false
}
