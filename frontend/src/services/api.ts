import axios from 'axios'
import type {
  ApiHealth,
  DatasetProfile,
  DatasetUpload,
  DriftRequest,
  DriftResponse,
  MonitoringReportRequest,
  MonitoringReportResponse,
  PerformanceRequest,
  PerformanceResponse,
  RecommendationRequest,
  RecommendationResponse,
} from '../types/api'

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL ?? '/api/v1',
  headers: { Accept: 'application/json' },
  timeout: 30_000,
})

export async function getApiHealth(): Promise<ApiHealth> {
  const { data } = await api.get<ApiHealth>('/health')
  return data
}

export async function uploadDataset(file: File): Promise<DatasetUpload> {
  const body = new FormData()
  body.append('file', file)
  const { data } = await api.post<DatasetUpload>('/datasets/upload', body)
  return data
}

export async function getDatasets(
  limit = 50,
  offset = 0,
): Promise<DatasetUpload[]> {
  const { data } = await api.get<DatasetUpload[]>('/datasets', {
    params: { limit, offset },
  })
  return data
}

export async function getDatasetProfile(datasetId: number): Promise<DatasetProfile> {
  const { data } = await api.get<DatasetProfile>(`/datasets/${datasetId}/profile`)
  return data
}

export async function getMonitoringHealth(): Promise<{
  service: string
  status: string
  drift_engine: string
  performance_engine: string
}> {
  const { data } = await api.get('/monitoring/health')
  return data
}

export async function monitorDrift(request: DriftRequest): Promise<DriftResponse> {
  const { data } = await api.post<DriftResponse>('/monitoring/drift', request)
  return data
}

export async function monitorPerformance(
  request: PerformanceRequest,
): Promise<PerformanceResponse> {
  const { data } = await api.post<PerformanceResponse>('/monitoring/performance', request)
  return data
}

export async function createMonitoringReport(
  request: MonitoringReportRequest,
): Promise<MonitoringReportResponse> {
  const { data } = await api.post<MonitoringReportResponse>('/monitoring/report', request)
  return data
}

export async function getRecommendations(
  request: RecommendationRequest,
): Promise<RecommendationResponse> {
  const { data } = await api.post<RecommendationResponse>(
    '/experiments/recommendations',
    request,
  )
  return data
}

export function getApiErrorMessage(error: unknown): string {
  if (!axios.isAxiosError<{ detail?: unknown }>(error)) {
    return 'The request could not be completed.'
  }

  const status = error.response?.status
  const detail = error.response?.data?.detail
  if (typeof detail === 'string' && detail.length > 0) return detail
  if (typeof status === 'number') return `The service returned an error (${status}).`
  return 'The ARQON API could not be reached. Check the backend connection and try again.'
}

export function isApiNotFound(error: unknown): boolean {
  return axios.isAxiosError(error) && error.response?.status === 404
}
