import { beforeEach, describe, expect, it, vi } from 'vitest'
import {
  api,
  createMonitoringReport,
  getApiErrorMessage,
  getApiHealth,
  getDatasets,
  getDatasetProfile,
  getMonitoringHealth,
  getRecommendations,
  monitorDrift,
  monitorPerformance,
  uploadDataset,
} from './api'
import type { ApiHealth, RecommendationResponse } from '../types/api'

describe('ARQON API client', () => {
  beforeEach(() => {
    vi.spyOn(api, 'get').mockResolvedValue({ data: {} })
    vi.spyOn(api, 'post').mockResolvedValue({ data: {} })
  })

  it('uses the verified health route', async () => {
    const health: ApiHealth = {
      project: 'ARQON AI',
      status: 'running',
      version: '1.0',
      message: 'Backend operational',
    }
    vi.mocked(api.get).mockResolvedValueOnce({ data: health })

    await expect(getApiHealth()).resolves.toEqual(health)
    expect(api.get).toHaveBeenCalledWith('/health')
  })

  it('loads the dataset catalog with bounded pagination parameters', async () => {
    const datasets = [{
      id: 7,
      filename: 'stored.csv',
      original_filename: 'sample.csv',
      file_format: 'csv',
      file_size_bytes: 128,
      status: 'uploaded',
      created_at: '2026-12-16T00:00:00Z',
    }]
    vi.mocked(api.get).mockResolvedValueOnce({ data: datasets })

    await expect(getDatasets(25, 50)).resolves.toEqual(datasets)
    expect(api.get).toHaveBeenCalledWith('/datasets', {
      params: { limit: 25, offset: 50 },
    })
  })

  it('uses only the existing dataset and monitoring routes', async () => {
    const file = new File(['feature,value\nx,1\n'], 'sample.csv', { type: 'text/csv' })
    await uploadDataset(file)
    const uploadCall = vi.mocked(api.post).mock.calls.at(-1)
    expect(uploadCall).toBeDefined()
    if (!uploadCall) throw new Error('Dataset upload request was not sent.')
    expect(uploadCall[0]).toBe('/datasets/upload')
    expect(uploadCall[1]).toBeInstanceOf(FormData)
    if (!(uploadCall[1] instanceof FormData)) {
      throw new Error('Dataset upload did not use multipart form data.')
    }
    expect(uploadCall[1].get('file')).toBe(file)

    await getDatasetProfile(42)
    expect(api.get).toHaveBeenLastCalledWith('/datasets/42/profile')
    await getMonitoringHealth()
    expect(api.get).toHaveBeenLastCalledWith('/monitoring/health')

    const records = { records: [{ feature: 1 }] }
    const drift = { reference_data: records, current_data: records }
    await monitorDrift(drift)
    expect(api.post).toHaveBeenLastCalledWith('/monitoring/drift', drift)

    const performance = { y_true: [1], y_pred: [1], task_type: 'classification' as const }
    await monitorPerformance(performance)
    expect(api.post).toHaveBeenLastCalledWith('/monitoring/performance', performance)

    const report = { ...drift, y_true: [1], y_pred: [1], task_type: 'classification' as const }
    await createMonitoringReport(report)
    expect(api.post).toHaveBeenLastCalledWith('/monitoring/report', report)
  })

  it('sends only the supported AEI request fields', async () => {
    const response: RecommendationResponse = {
      status: 'success',
      task_type: 'classification',
      objective_metric: 'accuracy',
      data_source: 'mlflow_experiment_history',
      historical_experiment_count: 0,
      eligible_experiment_count: 0,
      excluded_experiment_count: 0,
      exclusion_reasons: {},
      cold_start: true,
      ranking_policy_version: 'aei-pareto-v1',
      recommendations: [],
      explanation_status: 'generated',
      explanation_summary: 'Approved templates are available.',
      training_started: false,
    }
    vi.mocked(api.post).mockResolvedValueOnce({ data: response })
    const request = {
      task_type: 'classification' as const,
      objective_metric: 'accuracy',
      exact_dataset_matching: false,
      result_count: 10,
      ranking_policy: 'aei-pareto-v1' as const,
      explanation_enabled: true,
    }

    await expect(getRecommendations(request)).resolves.toEqual(response)
    expect(api.post).toHaveBeenCalledWith('/experiments/recommendations', request)
  })

  it('does not expose arbitrary server errors as user-facing messages', () => {
    expect(getApiErrorMessage(new Error('internal stack trace'))).toBe(
      'The request could not be completed.',
    )
  })
})
