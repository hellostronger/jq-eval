// Agent 评测相关类型

export interface AgentEvalSuite {
  suite: string
  task_count: number
  domains: string[]
}

export interface AgentToolDef {
  name: string
  description: string
  parameters: Record<string, any>
}

export interface AgentEvalTask {
  id: string
  suite: string
  name: string
  instruction: string
  tools: string[]
  expected_tools: string[]
  expected_sequence: string[]
  expected_args: Record<string, any>
  success_check: Record<string, any>
  optimal_steps?: number
  difficulty?: string
  domain?: string
  created_at: string
}

export interface MetricSummary {
  mean: number
  min: number
  max: number
  count: number
}

export interface AgentEvalSummary {
  task_count: number
  trajectory_count: number
  repeats: number
  success_rate: number
  pass_at_k: number
  pass_all_k: number
  metrics: Record<string, MetricSummary>
  avg_steps: number
  avg_tool_calls: number
  avg_tokens: number
  avg_cost: number
  avg_latency: number
  tool_error_rate: number
  failure_distribution: Record<string, number>
  by_domain: Record<string, { count: number; success_rate: number }>
  by_difficulty: Record<string, { count: number; success_rate: number }>
}

export interface AgentEvalRun {
  id: string
  name: string
  description?: string
  suite: string
  model_id?: string
  agent_kind: string
  agent_label?: string
  config: Record<string, any>
  status: string
  progress: number
  total_tasks: number
  completed_tasks: number
  error?: string
  summary?: AgentEvalSummary
  started_at?: string
  completed_at?: string
  created_at: string
}

export interface AgentStep {
  idx: number
  step_type: string
  tool_name?: string
  tool_args?: Record<string, any>
  tool_result?: any
  content?: string
  latency?: number
  tokens?: number
  error?: string
}

export interface AgentTrajectory {
  id: string
  run_id: string
  task_id: string
  task_name?: string
  repeat_index: number
  status: string
  final_answer?: string
  steps_count: number
  tool_calls_count: number
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
  cost: number
  latency?: number
  success: boolean
  failure_category?: string
  scores: Record<string, number | null>
  details: Record<string, any>
  created_at: string
  steps?: AgentStep[]
  task?: AgentEvalTask
}

export interface AgentEvalMetricDoc {
  name: string
  description: string
}
