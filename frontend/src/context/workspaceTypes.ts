import type {
  DatasetProfile,
  DatasetUpload,
  DriftResponse,
  MonitoringReportResponse,
  PerformanceResponse,
  RecommendationResponse,
  TaskType,
} from '../types/api'

export type MonitoringTab = 'drift' | 'performance' | 'report'

export interface MonitoringWorkspaceState {
  tab: MonitoringTab
  taskType: TaskType
  drift: DriftResponse | null
  performance: PerformanceResponse | null
  report: MonitoringReportResponse | null
}

export interface RecommendationWorkspaceState {
  taskType: TaskType
  objectiveMetric: string
  datasetSignature: string
  exactDatasetMatching: boolean
  resultCount: number
  explanations: boolean
  result: RecommendationResponse | null
}

export type RecommendationConfiguration = Omit<RecommendationWorkspaceState, 'result'>

export interface PersistedWorkspaceState {
  selectedDatasetId: number | null
  monitoring: MonitoringWorkspaceState
  recommendations: RecommendationWorkspaceState
}

export interface WorkspaceContextValue extends PersistedWorkspaceState {
  datasets: DatasetUpload[]
  datasetsLoading: boolean
  datasetsError: string
  datasetsHasMore: boolean
  selectedDataset: DatasetUpload | null
  selectedDatasetProfile: DatasetProfile | null
  selectedDatasetProfileLoading: boolean
  selectedDatasetProfileError: string
  refreshDatasets: () => Promise<void>
  loadMoreDatasets: () => Promise<void>
  selectDataset: (datasetId: number | null) => void
  updateMonitoring: (patch: Partial<MonitoringWorkspaceState>) => void
  updateRecommendationConfiguration: (
    patch: Partial<RecommendationConfiguration>,
  ) => void
  setRecommendationResult: (
    result: RecommendationResponse | null,
    configuration: RecommendationConfiguration,
  ) => void
}
