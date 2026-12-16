import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react'
import type { ReactNode } from 'react'
import {
  getApiErrorMessage,
  getDatasets,
  getDatasetProfile,
  isApiNotFound,
} from '../services/api'
import type {
  DatasetProfile,
  DatasetUpload,
  DriftResponse,
  MonitoringReportResponse,
  PerformanceResponse,
  RecommendationResponse,
  TaskType,
} from '../types/api'
import { WorkspaceContext } from './WorkspaceContextState'
import type {
  MonitoringWorkspaceState,
  PersistedWorkspaceState,
  RecommendationConfiguration,
  RecommendationWorkspaceState,
  WorkspaceContextValue,
} from './workspaceTypes'

const STORAGE_KEY = 'arqon.workspace.v1'
const CATALOG_PAGE_SIZE = 50

const defaultMonitoring: MonitoringWorkspaceState = {
  tab: 'drift',
  taskType: 'classification',
  drift: null,
  performance: null,
  report: null,
}

const defaultRecommendations: RecommendationWorkspaceState = {
  taskType: 'classification',
  objectiveMetric: 'accuracy',
  datasetSignature: '',
  exactDatasetMatching: false,
  resultCount: 10,
  explanations: true,
  result: null,
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

function isNullableNumber(value: unknown): value is number | null {
  return value === null || isFiniteNumber(value)
}

function isTaskType(value: unknown): value is TaskType {
  return value === 'classification' || value === 'regression'
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === 'string')
}

function isDriftResponse(value: unknown): value is DriftResponse {
  if (!isRecord(value) || value.status !== 'success'
    || typeof value.dataset_drift !== 'boolean'
    || !isStringArray(value.drifted_features)
    || !isFiniteNumber(value.total_features)
    || !isFiniteNumber(value.drift_share)
    || typeof value.monitoring_engine !== 'string'
    || !isRecord(value.feature_drift)) {
    return false
  }
  return Object.values(value.feature_drift).every((feature) =>
    isRecord(feature)
    && typeof feature.drift_detected === 'boolean'
    && isFiniteNumber(feature.p_value)
    && isFiniteNumber(feature.threshold)
    && (typeof feature.method === 'string' || feature.method === null))
}

function isPerformanceResponse(value: unknown): value is PerformanceResponse {
  return isRecord(value)
    && isTaskType(value.task_type)
    && isRecord(value.metrics)
    && Object.values(value.metrics).every(isNullableNumber)
}

function isMonitoringReportResponse(
  value: unknown,
): value is MonitoringReportResponse {
  if (!isRecord(value)
    || value.monitoring_status !== 'completed'
    || value.drift_status !== 'success'
    || !isDriftResponse(value.drift)
    || !['success', 'unavailable'].includes(String(value.performance_status))
    || !(value.performance === null || isPerformanceResponse(value.performance))
    || typeof value.performance_available !== 'boolean'
    || !(value.baseline_comparison === null || isRecord(value.baseline_comparison))
    || !isStringArray(value.warnings)
    || typeof value.timestamp !== 'string') {
    return false
  }
  return true
}

function isRecommendationResponse(
  value: unknown,
): value is RecommendationResponse {
  if (!isRecord(value)
    || value.status !== 'success'
    || !isTaskType(value.task_type)
    || typeof value.objective_metric !== 'string'
    || value.data_source !== 'mlflow_experiment_history'
    || !isFiniteNumber(value.historical_experiment_count)
    || !isFiniteNumber(value.eligible_experiment_count)
    || !isFiniteNumber(value.excluded_experiment_count)
    || !isRecord(value.exclusion_reasons)
    || !Object.values(value.exclusion_reasons).every(isFiniteNumber)
    || typeof value.cold_start !== 'boolean'
    || typeof value.ranking_policy_version !== 'string'
    || !Array.isArray(value.recommendations)
    || !['generated', 'fallback', 'disabled'].includes(String(value.explanation_status))
    || !(typeof value.explanation_summary === 'string' || value.explanation_summary === null)
    || value.training_started !== false) {
    return false
  }
  return value.recommendations.every((item) =>
    isRecord(item)
    && isNullableNumber(item.rank)
    && isNullableNumber(item.relative_score)
    && (typeof item.run_id === 'string' || item.run_id === null)
    && (typeof item.template_id === 'string' || item.template_id === null)
    && (item.source === 'historical' || item.source === 'approved_template')
    && typeof item.model_name === 'string'
    && isTaskType(item.task_type)
    && typeof item.objective_metric === 'string'
    && (item.objective_direction === 'maximize' || item.objective_direction === 'minimize')
    && isNullableNumber(item.training_cv_score)
    && isNullableNumber(item.runtime_seconds)
    && isNullableNumber(item.trial_count)
    && (item.resource_cost === null || isRecord(item.resource_cost))
    && typeof item.configuration_id === 'string'
    && (item.configuration === null || isRecord(item.configuration))
    && isNullableNumber(item.pareto_front)
    && isStringArray(item.evidence_notes)
    && isStringArray(item.missing_evidence)
    && (item.data_provenance === 'validated_training_cv'
      || item.data_provenance === 'approved_automl_template')
    && (typeof item.archive_explanation === 'string' || item.archive_explanation === null))
}

function readPersistedState(): PersistedWorkspaceState {
  const defaults: PersistedWorkspaceState = {
    selectedDatasetId: null,
    monitoring: defaultMonitoring,
    recommendations: defaultRecommendations,
  }
  if (typeof window === 'undefined') return defaults

  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return defaults
    const value: unknown = JSON.parse(raw)
    if (!isRecord(value)) return defaults

    const storedMonitoring = isRecord(value.monitoring) ? value.monitoring : {}
    const storedRecommendations = isRecord(value.recommendations)
      ? value.recommendations
      : {}
    const taskType = isTaskType(storedRecommendations.taskType)
      ? storedRecommendations.taskType
      : defaultRecommendations.taskType
    const availableMetrics = taskType === 'classification'
      ? ['accuracy', 'f1_weighted', 'precision_weighted', 'recall_weighted', 'precision', 'recall', 'f1_score']
      : ['r2', 'mae', 'rmse']
    const objectiveMetric = typeof storedRecommendations.objectiveMetric === 'string'
      && availableMetrics.includes(storedRecommendations.objectiveMetric)
      ? storedRecommendations.objectiveMetric
      : taskType === 'classification' ? 'accuracy' : 'r2'

    return {
      selectedDatasetId: Number.isSafeInteger(value.selectedDatasetId)
        && Number(value.selectedDatasetId) > 0
        ? Number(value.selectedDatasetId)
        : null,
      monitoring: {
        tab: storedMonitoring.tab === 'performance' || storedMonitoring.tab === 'report'
          ? storedMonitoring.tab
          : 'drift',
        taskType: isTaskType(storedMonitoring.taskType)
          ? storedMonitoring.taskType
          : defaultMonitoring.taskType,
        drift: isDriftResponse(storedMonitoring.drift) ? storedMonitoring.drift : null,
        performance: isPerformanceResponse(storedMonitoring.performance)
          ? storedMonitoring.performance
          : null,
        report: isMonitoringReportResponse(storedMonitoring.report)
          ? storedMonitoring.report
          : null,
      },
      recommendations: {
        taskType,
        objectiveMetric,
        datasetSignature: typeof storedRecommendations.datasetSignature === 'string'
          && storedRecommendations.datasetSignature.length <= 256
          ? storedRecommendations.datasetSignature
          : '',
        exactDatasetMatching: storedRecommendations.exactDatasetMatching === true,
        resultCount: isFiniteNumber(storedRecommendations.resultCount)
          ? Math.max(1, Math.min(50, Math.trunc(storedRecommendations.resultCount)))
          : defaultRecommendations.resultCount,
        explanations: storedRecommendations.explanations !== false,
        result: isRecommendationResponse(storedRecommendations.result)
          ? storedRecommendations.result
          : null,
      },
    }
  } catch (error) {
    console.warn('Saved workspace state could not be read; using defaults.', error)
    return defaults
  }
}

function persistState(state: PersistedWorkspaceState): void {
  if (typeof window === 'undefined') return
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state))
  } catch (error) {
    console.warn('Workspace state could not be saved in browser storage.', error)
  }
}

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const [persisted, setPersisted] = useState(readPersistedState)
  const [datasets, setDatasets] = useState<DatasetUpload[]>([])
  const datasetsRef = useRef<DatasetUpload[]>([])
  const catalogRequestId = useRef(0)
  const [datasetsLoading, setDatasetsLoading] = useState(true)
  const [datasetsError, setDatasetsError] = useState('')
  const [datasetsHasMore, setDatasetsHasMore] = useState(false)
  const [profileResult, setProfileResult] = useState<{
    datasetId: number
    profile: DatasetProfile
  } | null>(null)
  const [selectedDatasetProfileError, setSelectedDatasetProfileError] = useState('')

  const refreshDatasets = useCallback(async () => {
    const requestId = ++catalogRequestId.current
    setDatasetsLoading(true)
    setDatasetsError('')
    try {
      const page = await getDatasets(CATALOG_PAGE_SIZE, 0)
      if (requestId !== catalogRequestId.current) return
      datasetsRef.current = page
      setDatasets(page)
      setDatasetsHasMore(page.length === CATALOG_PAGE_SIZE)
    } catch (error) {
      if (requestId === catalogRequestId.current) {
        setDatasetsError(getApiErrorMessage(error))
      }
    } finally {
      if (requestId === catalogRequestId.current) setDatasetsLoading(false)
    }
  }, [])

  const loadMoreDatasets = useCallback(async () => {
    if (datasetsLoading || !datasetsHasMore) return
    const requestId = ++catalogRequestId.current
    const offset = datasetsRef.current.length
    setDatasetsLoading(true)
    setDatasetsError('')
    try {
      const page = await getDatasets(CATALOG_PAGE_SIZE, offset)
      if (requestId !== catalogRequestId.current) return
      const next = [...datasetsRef.current, ...page]
      datasetsRef.current = next
      setDatasets(next)
      setDatasetsHasMore(page.length === CATALOG_PAGE_SIZE)
    } catch (error) {
      if (requestId === catalogRequestId.current) {
        setDatasetsError(getApiErrorMessage(error))
      }
    } finally {
      if (requestId === catalogRequestId.current) setDatasetsLoading(false)
    }
  }, [datasetsHasMore, datasetsLoading])

  useEffect(() => {
    let active = true
    void Promise.resolve().then(() => {
      if (active) void refreshDatasets()
    })
    return () => {
      active = false
    }
  }, [refreshDatasets])

  useEffect(() => {
    persistState(persisted)
  }, [persisted])

  useEffect(() => {
    const datasetId = persisted.selectedDatasetId
    if (datasetId === null) return

    let active = true
    void Promise.resolve().then(() => {
      if (!active) return
      return getDatasetProfile(datasetId)
        .then((profile) => {
          if (!active) return
          if (profile.dataset_id !== datasetId) {
            setSelectedDatasetProfileError('The profile response did not match the selected dataset.')
            setProfileResult(null)
            return
          }
          setProfileResult({ datasetId, profile })
        })
        .catch((error: unknown) => {
          if (!active) return
          setProfileResult(null)
          if (isApiNotFound(error)) {
            setPersisted((current) => current.selectedDatasetId === datasetId
              ? { ...current, selectedDatasetId: null }
              : current)
            setSelectedDatasetProfileError('The previously selected dataset is no longer available.')
          } else {
            setSelectedDatasetProfileError(getApiErrorMessage(error))
          }
        })
      })
    return () => {
      active = false
    }
  }, [persisted.selectedDatasetId])

  const selectDataset = useCallback((datasetId: number | null) => {
    const normalizedId = datasetId !== null
      && Number.isSafeInteger(datasetId)
      && datasetId > 0
      ? datasetId
      : null
    if (persisted.selectedDatasetId === normalizedId) return
    setProfileResult(null)
    setSelectedDatasetProfileError('')
    setPersisted((current) => ({ ...current, selectedDatasetId: normalizedId }))
  }, [persisted.selectedDatasetId])

  const updateMonitoring = useCallback(
    (patch: Partial<MonitoringWorkspaceState>) => {
      setPersisted((current) => ({
        ...current,
        monitoring: { ...current.monitoring, ...patch },
      }))
    },
    [],
  )

  const updateRecommendationConfiguration = useCallback(
    (patch: Partial<RecommendationConfiguration>) => {
      setPersisted((current) => {
        const previous = current.recommendations
        const changed = (
          patch.taskType !== undefined && patch.taskType !== previous.taskType
        ) || (
          patch.objectiveMetric !== undefined
          && patch.objectiveMetric !== previous.objectiveMetric
        ) || (
          patch.datasetSignature !== undefined
          && patch.datasetSignature !== previous.datasetSignature
        ) || (
          patch.exactDatasetMatching !== undefined
          && patch.exactDatasetMatching !== previous.exactDatasetMatching
        ) || (
          patch.resultCount !== undefined && patch.resultCount !== previous.resultCount
        ) || (
          patch.explanations !== undefined && patch.explanations !== previous.explanations
        )
        return {
          ...current,
          recommendations: {
            ...previous,
            ...patch,
            result: changed ? null : previous.result,
          },
        }
      })
    },
    [],
  )

  const setRecommendationResult = useCallback(
    (result: RecommendationResponse | null, configuration: RecommendationConfiguration) => {
      setPersisted((current) => {
        const previous = current.recommendations
        const configurationStillMatches = previous.taskType === configuration.taskType
          && previous.objectiveMetric === configuration.objectiveMetric
          && previous.datasetSignature === configuration.datasetSignature
          && previous.exactDatasetMatching === configuration.exactDatasetMatching
          && previous.resultCount === configuration.resultCount
          && previous.explanations === configuration.explanations
        return configurationStillMatches
          ? {
              ...current,
              recommendations: { ...previous, result },
            }
          : current
      })
    },
    [],
  )

  const selectedDatasetProfile = profileResult?.datasetId === persisted.selectedDatasetId
    ? profileResult.profile
    : null
  const selectedDatasetProfileLoading = persisted.selectedDatasetId !== null
    && selectedDatasetProfile === null
    && selectedDatasetProfileError === ''
  const selectedDataset = useMemo(() => {
    if (persisted.selectedDatasetId === null) return null
    const catalogRecord = datasets.find((dataset) => dataset.id === persisted.selectedDatasetId)
    if (catalogRecord) return catalogRecord
    if (selectedDatasetProfile) {
      return {
        id: selectedDatasetProfile.dataset_id,
        filename: selectedDatasetProfile.filename,
        original_filename: selectedDatasetProfile.original_filename,
        file_format: selectedDatasetProfile.file_format,
        file_size_bytes: selectedDatasetProfile.file_size_bytes,
        status: selectedDatasetProfile.status,
        created_at: selectedDatasetProfile.created_at,
      }
    }
    return null
  }, [datasets, persisted.selectedDatasetId, selectedDatasetProfile])

  const value: WorkspaceContextValue = {
    ...persisted,
    datasets,
    datasetsLoading,
    datasetsError,
    datasetsHasMore,
    selectedDataset,
    selectedDatasetProfile,
    selectedDatasetProfileLoading,
    selectedDatasetProfileError,
    refreshDatasets,
    loadMoreDatasets,
    selectDataset,
    updateMonitoring,
    updateRecommendationConfiguration,
    setRecommendationResult,
  }

  return <WorkspaceContext.Provider value={value}>{children}</WorkspaceContext.Provider>
}
