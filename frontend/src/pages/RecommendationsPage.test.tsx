import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { RecommendationsPage } from './RecommendationsPage'
import { WorkspaceProvider } from '../context/WorkspaceContext'
import type { RecommendationRequest, RecommendationResponse } from '../types/api'

const { getApiErrorMessage, getDatasetProfile, getDatasets, getRecommendations, isApiNotFound } = vi.hoisted(() => ({
  getApiErrorMessage: vi.fn(),
  getDatasetProfile: vi.fn(),
  getDatasets: vi.fn(),
  getRecommendations: vi.fn(),
  isApiNotFound: vi.fn(),
}))

vi.mock('../services/api', () => ({
  getApiErrorMessage,
  getDatasetProfile,
  getDatasets,
  getRecommendations,
  isApiNotFound,
}))

const coldStartResponse: RecommendationResponse = {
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
  recommendations: [
    {
      rank: null,
      relative_score: null,
      run_id: null,
      template_id: 'classification-random-forest-v1',
      source: 'approved_template',
      model_name: 'RandomForestClassifier',
      task_type: 'classification',
      objective_metric: 'accuracy',
      objective_direction: 'maximize',
      training_cv_score: null,
      runtime_seconds: null,
      trial_count: null,
      resource_cost: null,
      configuration_id: 'default-random-forest-v1',
      configuration: {},
      pareto_front: null,
      evidence_notes: ['Approved AutoML template'],
      missing_evidence: ['training_cv_score', 'runtime'],
      data_provenance: 'approved_automl_template',
      archive_explanation: 'An approved template is available, but historical scores are not.',
    },
  ],
  explanation_status: 'fallback',
  explanation_summary: 'No eligible historical records; approved templates are shown without scores.',
  training_started: false,
}

describe('AEI recommendation page', () => {
  beforeEach(() => {
    window.localStorage.clear()
    getApiErrorMessage.mockReturnValue('API request failed')
    getDatasetProfile.mockReset()
    getDatasets.mockReset().mockResolvedValue([])
    isApiNotFound.mockReset().mockReturnValue(false)
    getRecommendations.mockReset()
    getRecommendations.mockResolvedValue(coldStartResponse)
  })

  it('shows approved cold-start templates without invented ranking evidence', async () => {
    render(
      <WorkspaceProvider>
        <RecommendationsPage />
      </WorkspaceProvider>,
    )
    fireEvent.click(screen.getByRole('button', { name: 'Generate recommendations' }))

    await waitFor(() => {
      expect(screen.getByText('APPROVED COLD-START TEMPLATE')).toBeInTheDocument()
    })
    expect(screen.getByText('UNRANKED')).toBeInTheDocument()
    expect(screen.getAllByText('Not available').length).toBeGreaterThan(0)
    expect(screen.getByText(/Training not started/)).toBeInTheDocument()

    const request = getRecommendations.mock.calls[0][0] as RecommendationRequest
    expect(request).toEqual({
      task_type: 'classification',
      objective_metric: 'accuracy',
      exact_dataset_matching: false,
      result_count: 10,
      ranking_policy: 'aei-pareto-v1',
      explanation_enabled: true,
    })
  })
})
