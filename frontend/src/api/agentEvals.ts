// Agent 评测 API
import { request } from './request'
import type {
  AgentEvalMetricDoc,
  AgentEvalRun,
  AgentEvalSuite,
  AgentEvalSummary,
  AgentEvalTask,
  AgentToolDef,
  AgentTrajectory,
} from '@/types/agentEval'

export const listAgentEvalSuites = () =>
  request.get<{ suites: AgentEvalSuite[]; tools: AgentToolDef[] }>('/agent-evals/suites')

export const syncAgentEvalSuite = (suite: string) =>
  request.post<{ suite: string; total: number; created: number; updated: number }>(
    `/agent-evals/suites/${suite}/sync`,
  )

export const listAgentEvalTasks = (params: {
  suite?: string
  domain?: string
  difficulty?: string
  limit?: number
  offset?: number
}) => request.get<AgentEvalTask[]>('/agent-evals/tasks', { params })

export const listAgentEvalRuns = (params?: { limit?: number; offset?: number }) =>
  request.get<AgentEvalRun[]>('/agent-evals/runs', { params })

export interface CreateAgentEvalRunPayload {
  name: string
  description?: string
  suite: string
  model_id?: string
  agent_label?: string
  config: Record<string, any>
  sync_tasks?: boolean
  start?: boolean
}

export const createAgentEvalRun = (data: CreateAgentEvalRunPayload) =>
  request.post<AgentEvalRun>('/agent-evals/runs', data)

export const getAgentEvalRun = (id: string) => request.get<AgentEvalRun>(`/agent-evals/runs/${id}`)

export const startAgentEvalRun = (id: string) =>
  request.post<AgentEvalRun>(`/agent-evals/runs/${id}/start`)

export const cancelAgentEvalRun = (id: string) =>
  request.post<AgentEvalRun>(`/agent-evals/runs/${id}/cancel`)

export const deleteAgentEvalRun = (id: string) => request.delete(`/agent-evals/runs/${id}`)

export const listAgentTrajectories = (
  runId: string,
  params?: { only_failed?: boolean; limit?: number; offset?: number },
) => request.get<AgentTrajectory[]>(`/agent-evals/runs/${runId}/trajectories`, { params })

export const getAgentTrajectory = (id: string) =>
  request.get<AgentTrajectory>(`/agent-evals/trajectories/${id}`)

export const importAgentTrajectories = (runId: string, items: unknown[]) =>
  request.post<{
    run: AgentEvalRun
    imported: number
    errors: { index: number; error: string }[]
    summary: AgentEvalSummary
  }>(`/agent-evals/runs/${runId}/import-trajectories`, { items })

export const getAgentEvalMetrics = () =>
  request.get<{
    metrics: AgentEvalMetricDoc[]
    batch_metrics: AgentEvalMetricDoc[]
    failure_categories: string[]
  }>('/agent-evals/metrics')
