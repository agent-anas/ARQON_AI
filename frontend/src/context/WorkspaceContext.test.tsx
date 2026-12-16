import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { Link, MemoryRouter, Route, Routes } from 'react-router-dom'
import { DashboardPage } from '../pages/DashboardPage'
import { DatasetDetailPage } from '../pages/DatasetDetailPage'
import { DatasetsPage } from '../pages/DatasetsPage'
import { MonitoringPage } from '../pages/MonitoringPage'
import { RecommendationsPage } from '../pages/RecommendationsPage'
import type {
  DatasetProfile,
  DatasetUpload,
  DriftResponse,
  RecommendationResponse,
} from '../types/api'
import { WorkspaceProvider } from './WorkspaceContext'

const apiMocks = vi.hoisted(() => ({
  createMonitoringReport: vi.fn(),
  getApiErrorMessage: vi.fn(),
  getApiHealth: vi.fn(),
  getDatasetProfile: vi.fn(),
  getDatasets: vi.fn(),
  getMonitoringHealth: vi.fn(),
  getRecommendations: vi.fn(),
  isApiNotFound: vi.fn(),
  monitorDrift: vi.fn(),
  monitorPerformance: vi.fn(),
  uploadDataset: vi.fn(),
}))

vi.mock('../services/api', () => apiMocks)

const firstDataset: DatasetUpload = {
  id: 8,
  filename: 'stored-8.csv',
  original_filename: 'persisted.csv',
  file_format: 'csv',
  file_size_bytes: 128,
  status: 'uploaded',
  created_at: '2026-12-16T00:00:00Z',
}

const secondDataset: DatasetUpload = {
  ...firstDataset,
  id: 9,
  filename: 'stored-9.csv',
  original_filename: 'second.csv',
}

function profileFor(dataset: DatasetUpload): DatasetProfile {
  return {
    dataset_id: dataset.id,
    filename: dataset.filename,
    original_filename: dataset.original_filename,
    file_format: dataset.file_format,
    file_size_bytes: dataset.file_size_bytes,
    status: dataset.status,
    created_at: dataset.created_at,
    profiling: {
      total_rows: dataset.id,
      total_columns: 1,
      total_missing_values: 0,
      duplicate_rows: 0,
      columns: {
        value: {
          data_type: 'int64',
          missing_values: 0,
          unique_values: dataset.id,
          statistics: { mean: dataset.id, median: dataset.id, minimum: 1, maximum: dataset.id },
        },
      },
    },
    data_quality: {
      completeness_score: 100,
      uniqueness_score: 100,
      overall_quality_score: 100,
    },
  }
}

const driftResponse: DriftResponse = {
  status: 'success',
  dataset_drift: false,
  drifted_features: [],
  total_features: 1,
  drift_share: 0,
  feature_drift: {
    feature_a: {
      drift_detected: false,
      p_value: 1,
      threshold: 0.05,
      method: 'ks',
    },
  },
  monitoring_engine: 'Evidently AI',
}

const recommendationResponse: RecommendationResponse = {
  status: 'success',
  task_type: 'regression',
  objective_metric: 'rmse',
  data_source: 'mlflow_experiment_history',
  historical_experiment_count: 0,
  eligible_experiment_count: 0,
  excluded_experiment_count: 0,
  exclusion_reasons: {},
  cold_start: true,
  ranking_policy_version: 'aei-pareto-v1',
  recommendations: [],
  explanation_status: 'generated',
  explanation_summary: 'No eligible historical records.',
  training_started: false,
}

function renderWorkspace(path: string) {
  return render(
    <WorkspaceProvider>
      <MemoryRouter initialEntries={[path]}>
        <nav aria-label="Test navigation">
          <Link to="/dashboard">Dashboard</Link>
          <Link to="/datasets">Datasets</Link>
          <Link to="/monitoring">Monitoring</Link>
          <Link to="/recommendations">Recommendations</Link>
        </nav>
        <Routes>
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/datasets" element={<DatasetsPage />} />
          <Route path="/datasets/:datasetId" element={<DatasetDetailPage />} />
          <Route path="/monitoring" element={<MonitoringPage />} />
          <Route path="/recommendations" element={<RecommendationsPage />} />
        </Routes>
      </MemoryRouter>
    </WorkspaceProvider>,
  )
}

describe('global workspace persistence', () => {
  beforeEach(() => {
    window.localStorage.clear()
    vi.clearAllMocks()
    apiMocks.getApiErrorMessage.mockReturnValue('API request failed')
    apiMocks.getApiHealth.mockResolvedValue({ status: 'running' })
    apiMocks.getDatasets.mockResolvedValue([firstDataset, secondDataset])
    apiMocks.getDatasetProfile.mockImplementation(async (id: number) =>
      profileFor(id === firstDataset.id ? firstDataset : secondDataset))
    apiMocks.getMonitoringHealth.mockResolvedValue({
      status: 'available',
      drift_engine: 'Evidently AI',
      performance_engine: 'scikit-learn',
    })
    apiMocks.getRecommendations.mockResolvedValue(recommendationResponse)
    apiMocks.isApiNotFound.mockImplementation((error: unknown) =>
      typeof error === 'object'
      && error !== null
      && 'response' in error
      && typeof error.response === 'object'
      && error.response !== null
      && 'status' in error.response
      && error.response.status === 404)
    apiMocks.monitorDrift.mockResolvedValue(driftResponse)
    apiMocks.monitorPerformance.mockResolvedValue({
      task_type: 'classification',
      metrics: { accuracy: 1 },
    })
    apiMocks.createMonitoringReport.mockResolvedValue({
      monitoring_status: 'completed',
      drift_status: 'success',
      drift: driftResponse,
      performance_status: 'unavailable',
      performance: null,
      performance_available: false,
      baseline_comparison: null,
      warnings: [],
      timestamp: '2026-12-16T00:00:00Z',
    })
    apiMocks.uploadDataset.mockResolvedValue(firstDataset)
  })

  afterEach(() => cleanup())

  it('keeps an uploaded dataset selected across navigation to Monitoring and back', async () => {
    apiMocks.getDatasets
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([firstDataset])
    renderWorkspace('/datasets')

    const file = new File(['value\n1\n'], 'persisted.csv', { type: 'text/csv' })
    const input = document.querySelector<HTMLInputElement>('input[type="file"]')
    if (!input) throw new Error('Dataset file input was not rendered.')
    fireEvent.change(input, { target: { files: [file] } })

    expect(await screen.findByText('Profile loaded')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('link', { name: 'Monitoring' }))
    expect(await screen.findByText('persisted.csv')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('link', { name: 'Datasets' }))
    expect(await screen.findByText('persisted.csv')).toBeInTheDocument()
    expect(JSON.parse(window.localStorage.getItem('arqon.workspace.v1') ?? '{}').selectedDatasetId)
      .toBe(firstDataset.id)
    expect(apiMocks.getDatasets).toHaveBeenCalledTimes(2)
  })

  it('restores the selected ID and reloads its profile after a browser-style refresh', async () => {
    const firstRender = renderWorkspace('/datasets')
    expect(await screen.findByText('persisted.csv')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('link', { name: 'View details for persisted.csv' }))
    expect(await screen.findByRole('heading', { name: 'persisted.csv', level: 3 })).toBeInTheDocument()
    firstRender.unmount()

    renderWorkspace('/datasets/8')

    expect(await screen.findByRole('heading', { name: 'persisted.csv', level: 3 })).toBeInTheDocument()
    expect(apiMocks.getDatasetProfile).toHaveBeenCalledTimes(2)
    expect(apiMocks.getDatasetProfile).toHaveBeenLastCalledWith(firstDataset.id)
    expect(JSON.parse(window.localStorage.getItem('arqon.workspace.v1') ?? '{}').selectedDatasetId)
      .toBe(firstDataset.id)
  })

  it('updates the global selection when switching datasets and prevents stale profiles', async () => {
    let resolveFirst!: (profile: DatasetProfile) => void
    let resolveSecond!: (profile: DatasetProfile) => void
    apiMocks.getDatasetProfile.mockImplementation((id: number) => new Promise((resolve) => {
      if (id === firstDataset.id) resolveFirst = resolve
      else resolveSecond = resolve
    }))
    renderWorkspace('/datasets/8')
    await waitFor(() => expect(apiMocks.getDatasetProfile).toHaveBeenCalledWith(8))

    fireEvent.change(screen.getByLabelText('Switch dataset'), { target: { value: '9' } })
    await waitFor(() => expect(apiMocks.getDatasetProfile).toHaveBeenCalledWith(9))

    await act(async () => resolveFirst(profileFor(firstDataset)))
    expect(screen.getByText('Loading dataset profile...')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'persisted.csv', level: 3 })).not.toBeInTheDocument()

    await act(async () => resolveSecond(profileFor(secondDataset)))
    expect(await screen.findByRole('heading', { name: 'second.csv', level: 3 })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('link', { name: 'Monitoring' }))
    expect(await screen.findByText('second.csv')).toBeInTheDocument()
    expect(JSON.parse(window.localStorage.getItem('arqon.workspace.v1') ?? '{}').selectedDatasetId)
      .toBe(secondDataset.id)
    fireEvent.click(screen.getByRole('link', { name: 'Dashboard' }))
    expect(await screen.findByText('Active: second.csv')).toBeInTheDocument()
  })

  it('uses the selected dataset as context without sending an unsupported ID to monitoring', async () => {
    renderWorkspace('/datasets/8')
    expect(await screen.findByRole('heading', { name: 'persisted.csv', level: 3 })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('link', { name: 'Monitoring' }))
    expect(await screen.findByText('persisted.csv')).toBeInTheDocument()

    const referenceInput = screen.getByLabelText(/Reference data/)
    fireEvent.change(referenceInput, {
      target: { value: '[{"feature_a":"private-input-marker"}]' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Run drift analysis' }))

    await waitFor(() => expect(apiMocks.monitorDrift).toHaveBeenCalled())
    expect(apiMocks.monitorDrift.mock.calls[0][0]).not.toHaveProperty('dataset_id')
    expect(await screen.findByRole('heading', { name: 'Drift analysis' })).toBeInTheDocument()
    expect(window.localStorage.getItem('arqon.workspace.v1')).not.toContain('private-input-marker')

    fireEvent.click(screen.getByRole('link', { name: 'Datasets' }))
    fireEvent.click(screen.getByRole('link', { name: 'Monitoring' }))
    expect(await screen.findByRole('heading', { name: 'Drift analysis' })).toBeInTheDocument()

    cleanup()
    renderWorkspace('/monitoring')
    expect(await screen.findByRole('heading', { name: 'Drift analysis' })).toBeInTheDocument()
    expect(screen.getByText('persisted.csv')).toBeInTheDocument()
  })

  it('restores AEI configuration and valid results after navigating and remounting', async () => {
    renderWorkspace('/recommendations')
    fireEvent.click(screen.getByRole('button', { name: 'Regression' }))
    fireEvent.change(screen.getByPlaceholderText('e.g. churn-data-v2'), {
      target: { value: 'dataset-v2' },
    })
    fireEvent.change(screen.getByDisplayValue('r2'), {
      target: { value: 'rmse' },
    })
    fireEvent.click(screen.getByRole('checkbox', { name: /Exact dataset matching/ }))
    fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '3' } })
    fireEvent.click(screen.getByRole('checkbox', { name: /ARCHIVE explanations/ }))
    fireEvent.click(screen.getByRole('button', { name: 'Generate recommendations' }))

    expect(await screen.findByText('Cold-start suggestions')).toBeInTheDocument()
    expect(apiMocks.getRecommendations).toHaveBeenCalledWith({
      task_type: 'regression',
      objective_metric: 'rmse',
      dataset_signature: 'dataset-v2',
      exact_dataset_matching: true,
      result_count: 3,
      ranking_policy: 'aei-pareto-v1',
      explanation_enabled: false,
    })
    fireEvent.click(screen.getByRole('link', { name: 'Datasets' }))
    fireEvent.click(screen.getByRole('link', { name: 'Recommendations' }))
    expect(screen.getByPlaceholderText('e.g. churn-data-v2')).toHaveValue('dataset-v2')
    expect(screen.getByRole('checkbox', { name: /Exact dataset matching/ })).toBeChecked()
    expect(screen.getByRole('checkbox', { name: /ARCHIVE explanations/ })).not.toBeChecked()
    expect(screen.getByText('Cold-start suggestions')).toBeInTheDocument()

    cleanup()
    renderWorkspace('/recommendations')
    expect(screen.getByText('Cold-start suggestions')).toBeInTheDocument()
    expect(screen.getByPlaceholderText('e.g. churn-data-v2')).toHaveValue('dataset-v2')
    expect(screen.getByRole('spinbutton')).toHaveValue(3)
  })

  it('clears a deleted stored dataset ID without losing the rest of the workspace', async () => {
    window.localStorage.setItem('arqon.workspace.v1', JSON.stringify({ selectedDatasetId: 999 }))
    apiMocks.getDatasetProfile.mockRejectedValue({
      response: { status: 404 },
    })
    renderWorkspace('/monitoring')

    expect(await screen.findByText('No active dataset is selected.')).toBeInTheDocument()
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem('arqon.workspace.v1') ?? '{}').selectedDatasetId)
        .toBeNull()
    })
    expect(apiMocks.getDatasetProfile).toHaveBeenCalledWith(999)
    expect(screen.getByRole('tab', { name: /Feature drift/ })).toBeInTheDocument()
  })
})
