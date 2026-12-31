import { request } from './request'
import type { RAGSystem, Dataset, QARecord, Evaluation, MetricDefinition, MetricScope, DataSource, ModelConfig, SystemStats, NewsSource, HotArticle, NewsStats, InvocationBatch, InvocationResult, LoadTest, OpenSourceDataset, AnnotationCorrection, MMDataset, MMDatasetDetail, MMRun, MMQueryResultPage } from '@/types'

// 文档和分片API
export interface DocumentInfo {
  id: string
  title?: string
  content?: string
  file_type?: string
  source_type?: string
  chunk_count?: number
}

export interface ChunkInfo {
  id: string
  doc_id: string
  content: string
  chunk_index: number
  start_char?: number
  end_char?: number
  milvus_id?: string
  document_title?: string
}

// 模型API
export const getModels = (modelType: string) => {
  return request.get<ModelConfig[]>(`/models?type=${modelType}`)
}

export const createModel = (data: Partial<ModelConfig>) => {
  return request.post<ModelConfig>('/models', data)
}

export const updateModel = (id: string, data: Partial<ModelConfig>) => {
  return request.put<ModelConfig>(`/models/${id}`, data)
}

export const deleteModel = (id: string) => {
  return request.delete(`/models/${id}`)
}

export const testModel = (id: string) => {
  return request.post<{ success: boolean; error?: string }>(`/models/${id}/test`)
}

// 模型日志API
export interface ModelLog {
  id: string
  model_id: string
  model_name?: string
  session_id?: string
  request_type: string
  prompt: string
  system_prompt?: string
  params?: Record<string, any>
  response?: string
  response_metadata?: Record<string, any>
  status: string
  error_message?: string
  latency_ms?: number
  is_replay: boolean
  replay_from_log_id?: string
  replay_model_id?: string
  source?: string
  mapping_id?: string
  mapping_name?: string
  created_at: string
}

export const getModelLogs = (params?: { model_id?: string; request_type?: string; status?: string; is_replay?: boolean; source?: string; mapping_id?: string; skip?: number; limit?: number }) => {
  return request.get<{ items: ModelLog[]; total: number }>('/model-logs', { params })
}

export const replayLog = (logId: string, targetModelId: string) => {
  return request.post<{ log_id: string; replay_response?: string; replay_status: string; replay_error?: string }>(`/model-logs/${logId}/replay`, { target_model_id: targetModelId })
}

export const batchReplay = (data: { log_ids: string[]; target_model_ids: string[] }) => {
  return request.post<{ log_id: string; replay_response?: string; replay_status: string }[]>('/model-logs/batch-replay', data)
}

export const multiModelCompare = (data: { log_id: string; target_model_ids: string[] }) => {
  return request.post<{
    log_id: string
    original_prompt: string
    original_response?: string
    original_model_name?: string
    results: Array<{
      log_id: string
      replay_model_id: string
      replay_model_name?: string
      replay_response?: string
      replay_status: string
      replay_error?: string
    }>
  }>('/model-logs/multi-model-compare', data)
}

export const deleteLog = (logId: string) => {
  return request.delete(`/model-logs/${logId}`)
}

export const getLogStats = (modelId?: string) => {
  return request.get<{
    total_logs: number
    logs_by_model: Record<string, number>
    logs_by_type: Record<string, number>
    logs_by_status: Record<string, number>
    avg_latency_ms?: number
    replay_count: number
    token_usage?: { prompt_tokens: number; completion_tokens: number; total_tokens: number }
    logs_with_usage?: number
  }>('/model-logs/stats', { params: modelId ? { model_id: modelId } : undefined })
}

// 模型映射服务API
export interface ModelMapping {
  id: string
  name: string
  target_model_id: string
  target_model_name?: string
  target_model_type?: string
  auth_required: boolean
  log_enabled: boolean
  status: string
  description?: string
  api_key_masked?: string
  api_key?: string  // 仅创建/重置时返回明文
  openai_base_url?: string
  anthropic_base_url?: string
  last_called_at?: string
  created_at: string
}

export const getModelMappings = () => {
  return request.get<ModelMapping[]>('/model-mappings')
}

export const createMapping = (data: Partial<ModelMapping>) => {
  return request.post<ModelMapping>('/model-mappings', data)
}

export const updateMapping = (id: string, data: Partial<ModelMapping>) => {
  return request.put<ModelMapping>(`/model-mappings/${id}`, data)
}

export const resetMappingKey = (id: string) => {
  return request.post<{ api_key: string }>(`/model-mappings/${id}/reset-key`)
}

export const deleteMapping = (id: string) => {
  return request.delete(`/model-mappings/${id}`)
}

// RAG系统API
export const getRAGSystems = () => {
  return request.get<RAGSystem[]>('/rag-systems')
}

export const createRAGSystem = (data: Partial<RAGSystem>) => {
  return request.post<RAGSystem>('/rag-systems', data)
}

export const updateRAGSystem = (id: string, data: Partial<RAGSystem>) => {
  return request.put<RAGSystem>(`/rag-systems/${id}`, data)
}

export const deleteRAGSystem = (id: string) => {
  return request.delete(`/rag-systems/${id}`)
}

export const testRAGSystem = (id: string) => {
  return request.post(`/rag-systems/${id}/health`)
}

// 查询失败时后端仍返回 200，把失败信息放在 success/error 里
// （见 RAGResponse），所以类型里必须带上这两个字段，
// 否则前端只能看到空的 answer，真实的失败原因会被丢掉
export interface RAGQueryResult {
  answer?: string
  response?: string
  content?: string
  success?: boolean
  error?: string
  response_time?: number
}

export const queryRAGSystem = (id: string, question: string) => {
  return request.post<RAGQueryResult>(`/rag-systems/${id}/query`, { question })
}

export const getLLMModels = () => {
  return request.get<{ id: string; name: string; provider?: string; model_name?: string; endpoint?: string; has_api_key: boolean }[]>('/rag-systems/llm-models')
}

// API 全链路入库
export interface IngestCapabilities {
  list_knowledge_bases: boolean
  create_knowledge_base: boolean
  upload_documents: boolean
  parse_documents: boolean
  list_chunks: boolean
  create_chat: boolean
  ask: boolean
  verified: boolean
  docs_url: string
  notes: string
}

export interface IngestConnectorType {
  system_type: string
  display_name: string
  api_doc_url: string
  default_endpoint: string
  capabilities: IngestCapabilities
  stars?: number
  repo_url?: string
  archived?: boolean
  coverage?: string
  integration?: string
}

export interface ApiIngestTask {
  id: string
  rag_system_id: string
  dataset_id?: string
  remote_kb_id?: string
  remote_kb_name?: string
  remote_chat_id?: string
  status: 'pending' | 'running' | 'completed' | 'failed'
  stage?: string
  progress: number
  error?: string
  total_files: number
  processed_files: number
  files: { name: string; size?: number; status?: string; error?: string; chunk_count?: number }[]
  config: Record<string, any>
  created_at?: string
  started_at?: string
  completed_at?: string
}

export const getIngestTypes = () => {
  return request.get<IngestConnectorType[]>('/rag-systems/ingest-types')
}

export const getIngestCapabilities = (id: string) => {
  return request.get<{ system_type: string; display_name: string; api_doc_url: string; capabilities: IngestCapabilities }>(
    `/rag-systems/${id}/ingest/capabilities`
  )
}

export const getRemoteKnowledgeBases = (id: string) => {
  return request.get<{ items: { id: string; name: string }[]; capabilities: IngestCapabilities }>(
    `/rag-systems/${id}/knowledge-bases`
  )
}

export const createRemoteKnowledgeBase = (id: string, data: { name: string; description?: string; space_id?: string }) => {
  return request.post<{ id: string; name: string }>(`/rag-systems/${id}/knowledge-bases`, data)
}

export const startApiIngest = (id: string, formData: FormData) => {
  return request.post<ApiIngestTask>(`/rag-systems/${id}/ingest`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 300000,
  })
}

export const getApiIngestTask = (taskId: string) => {
  return request.get<ApiIngestTask>(`/rag-systems/ingest-tasks/${taskId}`)
}

export const getApiIngestTasks = (systemId: string) => {
  return request.get<ApiIngestTask[]>(`/rag-systems/${systemId}/ingest-tasks`)
}

// 数据集API
export const getDatasets = () => {
  return request.get<Dataset[]>('/datasets')
}

// 内置基准评测集：随启动自动入库，这里提供列表/一键导入（幂等）
export interface BuiltinBenchmarkQualityReport {
  total: number
  by_difficulty: Record<string, number>
  by_question_type: Record<string, number>
  by_ability: Record<string, number>
  by_subject: Record<string, number>
  by_probe: Record<string, number>
  difficulty_x_type: Record<string, number>
  duplicate_rate: number
  question_length: { min: number; avg: number; max: number }
  answer_length: { min: number; avg: number; max: number }
}

export interface BuiltinBenchmarkDataset {
  id: string
  name: string
  record_count: number
  status: string
  file_hash?: string | null
  version_match?: boolean
  quality_report?: BuiltinBenchmarkQualityReport | null
}

export interface BuiltinBenchmark {
  benchmark_id: string
  name: string
  version: string
  description: string
  language: string
  license: string
  file_hash?: string
  load_error: string | null
  dataset: BuiltinBenchmarkDataset | null
}

export const listBuiltinBenchmarks = () => {
  return request.get<{ items: BuiltinBenchmark[] }>('/datasets/builtin')
}

export const provisionBuiltinBenchmark = (benchmarkId: string) => {
  return request.post<{
    benchmark_id: string
    dataset_id: string
    record_count: number
    created: boolean
    upgraded: boolean
    upgrade_skipped: boolean
    quality_report: BuiltinBenchmarkQualityReport
    dataset: { id: string; name: string; record_count: number; status: string }
  }>(`/datasets/builtin/${benchmarkId}/provision`)
}

export const getDataset = (id: string) => {
  return request.get<Dataset>(`/datasets/${id}`)
}

export const createDataset = (data: Partial<Dataset>) => {
  return request.post<Dataset>('/datasets', data)
}

export const deleteDataset = (id: string) => {
  return request.delete(`/datasets/${id}`)
}

export const getQARecords = (datasetId: string, params?: { page?: number; size?: number }) => {
  return request.get<{ items: QARecord[]; total: number }>(`/datasets/${datasetId}/qa-records`, { params })
}

export const uploadDatasetFile = (datasetId: string, file: File) => {
  const formData = new FormData()
  formData.append('file', file)
  return request.post<{ object_name?: string; file_path?: string }>(`/datasets/${datasetId}/import`, formData)
}

// 只补齐检索 gold（target_chunk_ids）：不新增记录、不动答案，
// 所以历史调用批次与评估仍挂在同一批题目上，重跑评估就能拿到 recall/mrr
export const backfillQATargets = (
  datasetId: string,
  payload: { records: Array<Record<string, unknown>>; overwrite?: boolean; dry_run?: boolean }
) => {
  return request.post<{
    message: string
    matched: number
    filled: number
    kept_existing: number
    payload_invalid: number
    payload_ambiguous: number
    not_in_dataset: number
    examples: string[]
  }>(`/datasets/${datasetId}/qa-records/backfill-targets`, payload)
}

// 上传文件到 MinIO 指定 bucket（如 documents，供数据集生成等场景使用）

// 删除QA记录
export const deleteQARecord = (datasetId: string, recordId: string) => {
  return request.delete(`/datasets/${datasetId}/qa-records/${recordId}`)
}

// 批量删除QA记录
export const batchDeleteQARecords = (datasetId: string, recordIds: string[]) => {
  return request.post(`/datasets/${datasetId}/qa-records/batch-delete`, recordIds)
}

// 下载导入数据模板
export const downloadTemplate = (format: 'json' | 'jsonl' | 'csv') => {
  // 直接使用 fetch下载，避免 axios 拦截器处理；与 axios 同源走 '/api/v1'（开发环境由 vite 代理转发）
  const url = `/api/v1/datasets/templates/${format}`
  return fetch(url).then(async response => {
    if (!response.ok) {
      throw new Error('下载失败')
    }
    const blob = await response.blob()
    // 创建下载链接
    const downloadUrl = window.URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = downloadUrl
    a.download = `dataset_template.${format}`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    window.URL.revokeObjectURL(downloadUrl)
  })
}

// 生成测试数据集
export interface GenerateRequest {
  sources: Array<{
    source_type: 'file_upload' | 'text_input' | 'existing_doc'
    file_paths?: string[]
    texts?: string[]
    document_ids?: string[]
  }>
  test_size: number
  distributions: Record<string, number>
  llm_model_id: string
  embedding_model_id: string
}

export const generateDataset = (datasetId: string, data: GenerateRequest) => {
  return request.post<{ task_id: string; status: string; message: string }>(`/datasets/${datasetId}/generate`, data)
}

export const getGenerateStatus = (datasetId: string, taskId: string) => {
  return request.get<{
    status: string
    progress?: { progress: number }
    result?: { generated_count?: number; error?: string }
  }>(`/datasets/${datasetId}/generate/status/${taskId}`)
}

export const getCurrentGenerateTask = (datasetId: string) => {
  return request.get<{ task_id: string | null; status: string | null; has_active_task: boolean }>(`/datasets/${datasetId}/generate/current`)
}

// 评估任务API
export const getEvaluations = (params?: { status?: string; dataset_id?: string; limit?: number }) => {
  return request.get<Evaluation[]>('/evaluations', { params })
}

export const getEvaluation = (id: string) => {
  return request.get<Evaluation>(`/evaluations/${id}`)
}

export const createEvaluation = (data: Partial<Evaluation>) => {
  return request.post<Evaluation>('/evaluations', data)
}

export const startEvaluation = (id: string) => {
  return request.post(`/evaluations/${id}/run`)
}

interface EvaluationResultsResponse {
  total?: number
  results: Array<{
    id: string
    qa_record_id: string
    question: string
    answer?: string
    ground_truth?: string
    metric_scores: Record<string, { score: number; error?: string }>
    details?: Record<string, any>
    // 逐条归因：gold 分片 vs 实际命中分片，判断低分出在检索还是生成
    target_chunk_ids?: string[]
    retrieval_ids?: string[]
    contexts_count?: number | null
    gold_hit?: boolean | null
    invocation_error?: string | null
    created_at?: string
  }>
  summary?: {
    overall_score: number
    metrics: Record<string, { mean: number; std: number; min: number; max: number }>
  }
}

export const getEvaluationResults = (
  id: string,
  params?: { skip?: number; limit?: number; metric?: string; min_score?: number; max_score?: number; only_errors?: boolean; attribution?: string },
) => {
  return request.get<EvaluationResultsResponse>(`/evaluations/${id}/results`, { params })
}

interface EvaluationAttribution {
  total: number
  counts: Record<string, number>
  ratios: Record<string, number>
  retrieval_miss_rate: number
  call_failed_rate: number
}

interface RetrievalChannelStats {
  samples: number
  hit_rate: number | null
  hit_at_k?: number | null
  recall: number | null
  mean_first_rank: number | null
}

interface RetrievalTraceAnalysis {
  coverage: { total: number; with_channels: number; ratio: number | null }
  top_k: number
  channels: Record<string, RetrievalChannelStats>
  best_channel?: string | null
  step_counts: Record<string, number>
  fusion_loss_rate: number | null
  all_channel_miss_rate: number | null
}

interface EvaluationAnalysis {
  metric_means: Record<string, number>
  retrieval_analysis: { average: number | null; metrics: Record<string, number> }
  generation_analysis: { average: number | null; metrics: Record<string, number> }
  // 逐环归因分布：RAG 系统没回传检索轨迹时 retrieval_miss 等桶全为 0
  attribution?: EvaluationAttribution
  // 通道级下钻：漏召是「各通道都没捞到」还是「融合挤掉」，改法完全不同
  retrieval_trace_analysis?: RetrievalTraceAnalysis
  weak_metrics: string[]
  root_cause: { stage: string; confidence: string; evidence?: string; sub_stage?: string }
  recommendations: string[]
}

export const getEvaluationAnalysis = (id: string) => {
  return request.get<{ eval_id: string; analysis: EvaluationAnalysis }>(`/evaluations/${id}/analysis`)
}

export type { EvaluationAnalysis }

export const compareEvaluations = (evalIds: string[]) => {
  return request.post<{
    evaluations: Array<{ id: string; name: string; metrics: string[]; summary: Record<string, any> }>
    comparison: Array<{
      qa_record_id: string
      question: string
      ground_truth?: string
      scores: Record<string, Record<string, { score: number; error?: string }>>
    }>
    summary: Record<string, Record<string, any>>
  }>('/evaluations/compare', { eval_ids: evalIds })
}

export const retryEvaluationWithOption = (id: string, reuseInvocation: boolean = true) => {
  return request.post<{ message: string; eval_id: string; task_id: string; reuse_invocation: boolean }>(
    `/evaluations/${id}/retry?reuse_invocation=${reuseInvocation}`
  )
}

export const cancelEvaluation = (id: string, force = false) => {
  return request.post<{ message: string; eval_id: string; forced?: boolean }>(
    `/evaluations/${id}/cancel`, null, { params: { force } }
  )
}

// 调用批次API
export const getInvocationBatches = (params?: { dataset_id?: string; rag_system_id?: string; status?: string; skip?: number; limit?: number }) => {
  return request.get<InvocationBatch[]>('/invocations', { params })
}

export const getInvocationBatch = (id: string) => {
  return request.get<InvocationBatch>(`/invocations/${id}`)
}

export const createInvocationBatch = (data: { name: string; dataset_id: string; rag_system_id: string }) => {
  return request.post<InvocationBatch>('/invocations', data)
}

export const runInvocationBatch = (id: string) => {
  return request.post<{ message: string; batch_id: string; task_id: string }>(`/invocations/${id}/run`)
}

export const getInvocationResults = (batchId: string, params?: { skip?: number; limit?: number; status?: string }) => {
  return request.get<InvocationResult[]>(`/invocations/${batchId}/results`, { params })
}

export const deleteInvocationBatch = (id: string) => {
  return request.delete(`/invocations/${id}`)
}

export const cancelInvocationBatch = (id: string, force = false) => {
  return request.post<{ message: string; batch_id: string }>(
    `/invocations/${id}/cancel`,
    undefined,
    { params: { force } },
  )
}

export const retryInvocationBatch = (batchId: string, resultIds?: string[]) => {
  return request.post<{ message: string; batch_id: string; task_id: string; retry_count?: number }>(
    `/invocations/${batchId}/retry`,
    resultIds ? { result_ids: resultIds } : {}
  )
}

export const retrySingleResult = (batchId: string, resultId: string) => {
  return request.post<{ message: string; batch_id: string; result_id: string; task_id: string }>(
    `/invocations/${batchId}/results/${resultId}/retry`
  )
}

// 统计API
export const getSystemStats = () => {
  return request.get<SystemStats>('/evaluations/daily-stats')
}

export interface HealthStatus {
  status: 'ready' | 'degraded'
  services: Record<string, { status: string; type?: string; error?: string }>
}

// 就绪检查：/api/v1/health 只是存活探针（无依赖明细），分项状态在 /ready；
// 降级时后端按就绪探针语义返回 503，silent 跳过全局弹窗，由仪表盘标签呈现
export const getHealth = () => {
  return request.get<HealthStatus>('/ready', { silent: true })
}

// 指标市场API
// scope/data_type 用于把两套指标体系分开取：普通评估取 rag，训练数据评估取 training_data
export const getMetrics = (params?: { scope?: MetricScope; data_type?: string }) => {
  return request.get<MetricDefinition[]>('/metrics', { params })
}

// 分类清单随 scope 变化：两套体系用的分类集合不同（rag 与 training_data 对不上）
export const getMetricCategories = (scope?: MetricScope) => {
  return request.get<string[]>('/metrics/categories', { params: scope ? { scope } : undefined })
}

export const getMetricsByCategory = (category: string, scope?: MetricScope) => {
  return request.get<MetricDefinition[]>('/metrics', {
    params: { category, ...(scope ? { scope } : {}) },
  })
}

// 数据源API
export const getDataSources = () => {
  return request.get<DataSource[]>('/data-sources')
}

export const createDataSource = (data: Partial<DataSource>) => {
  return request.post<DataSource>('/data-sources', data)
}

export const deleteDataSource = (id: string) => {
  return request.delete(`/data-sources/${id}`)
}

export const testDataSourceConnection = (id: string) => {
  return request.post<{ success: boolean; message?: string }>(`/data-sources/${id}/test-connection`)
}

export const executeSync = (dataSourceId: string, data: { dataset_id: string; tables: string[]; mappings: Record<string, any> }) => {
  return request.post(`/data-sources/${dataSourceId}/sync`, data)
}

// 热点新闻API
export const getNewsSources = (params?: { domain?: string; is_active?: boolean }) => {
  return request.get<NewsSource[]>('/hot-news/sources', { params })
}

export const createNewsSource = (data: Partial<NewsSource>) => {
  return request.post<NewsSource>('/hot-news/sources', data)
}

export const updateNewsSource = (id: string, data: Partial<NewsSource>) => {
  return request.put<NewsSource>(`/hot-news/sources/${id}`, data)
}

export const deleteNewsSource = (id: string) => {
  return request.delete(`/hot-news/sources/${id}`)
}

export const testNewsSource = (id: string) => {
  return request.post<{ success: boolean; error?: string; feed_title?: string }>(`/hot-news/sources/${id}/test`)
}

export const triggerCrawl = (id: string, forceFull: boolean = false) => {
  return request.post<{ total_found: number; new_articles: number; status: string }>(
    `/hot-news/sources/${id}/crawl`,
    null,
    { params: { force_full: forceFull } }
  )
}

export const getHotArticles = (params?: { source_id?: string; domain?: string; limit?: number; offset?: number }) => {
  return request.get<HotArticle[]>('/hot-news/articles', { params })
}

export const getNewsStats = () => {
  return request.get<NewsStats>('/hot-news/stats')
}

export const getDomains = () => {
  return request.get<{ code: string; name: string }[]>('/hot-news/domains')
}

export const getSupportedTypes = () => {
  return request.get<{ type: string; display_name: string }[]>('/hot-news/supported-types')
}

export const deleteArticle = (id: string) => {
  return request.delete(`/hot-news/articles/${id}`)
}

export const batchDeleteArticles = (ids: string[]) => {
  return request.post<{ deleted_count: number }>('/hot-news/articles/batch-delete', { article_ids: ids })
}

// 文档和分片API（定义已移到文件顶部）

export const getDatasetDocuments = (datasetId: string, params?: { page?: number; size?: number }) => {
  return request.get<{ items: DocumentInfo[]; total: number }>(`/datasets/${datasetId}/documents`, { params })
}

export const getDatasetChunks = (datasetId: string, params?: { page?: number; size?: number; doc_id?: string }) => {
  return request.get<{ items: ChunkInfo[]; total: number }>(`/datasets/${datasetId}/chunks`, { params })
}

// 从文本创建文档（仅保存原文，不自动分片/解析；文档归属该数据集）
export const createDocumentFromText = (datasetId: string, data: {
  title?: string
  content: string
  source_type?: string
  file_type?: string
}) => {
  return request.post<{
    document_id: string
    title: string
    content_length: number
    chunk_count: number
  }>(`/datasets/${datasetId}/documents/text`, data)
}

// 从热点新闻创建文档（仅保存原文，不自动分片/解析）
export const createDocumentsFromNews = (datasetId: string, articleIds: string[]) => {
  return request.post<{
    created_count: number
    documents: Array<{
      document_id: string
      title: string
      content_length: number
      chunk_count: number
      article_id: string
    }>
  }>(`/datasets/${datasetId}/documents/from-news`, { article_ids: articleIds })
}

// 获取文档的所有分片
export const getDocumentChunks = (datasetId: string, docId: string, params?: { page?: number; size?: number }) => {
  return request.get<{ items: ChunkInfo[]; total: number }>(`/datasets/${datasetId}/documents/${docId}/chunks`, { params })
}

// 压测任务API
export interface LoadTestCreateParams {
  name: string
  description?: string
  rag_system_id?: string
  target_model_id?: string  // 大模型直连压测（与 rag_system_id 二选一）
  test_mode: 'qps_limit' | 'latency_dist'
  test_type: 'first_token' | 'full_response'
  latency_threshold?: number
  initial_concurrency?: number
  step?: number
  max_concurrency?: number
  concurrency_levels?: number[]
  dataset_id?: string
  questions?: string[]
}

export const getLoadTests = (params?: { rag_system_id?: string; status?: string }) => {
  return request.get<LoadTest[]>('/load-tests', { params })
}

export const createLoadTest = (data: LoadTestCreateParams) => {
  return request.post<LoadTest>('/load-tests', data)
}

export const deleteLoadTest = (id: string) => {
  return request.delete(`/load-tests/${id}`)
}

export const runLoadTest = (id: string) => {
  return request.post<{ message: string; load_test_id: string; task_id: string }>(`/load-tests/${id}/run`)
}

// 文档解析（minerU 等解析服务）API 见下方；文档 CRUD 统一在 /datasets 下

// 上传文档到数据集（仅保存原文，不自动分片/解析）
export const uploadDatasetDocument = (datasetId: string, file: File) => {
  const formData = new FormData()
  formData.append('file', file)
  return request.post<{ document_id: string; title: string; content_length: number; chunk_count: number }>(
    `/datasets/${datasetId}/documents/upload`, formData)
}

// ---------- 文档解析（minerU 等解析服务） ----------

export interface DocParseSourceFile {
  object_name: string
  file_name: string
  size: number
  parseable: boolean
  last_modified?: string
  etag?: string
  content_type?: string
  dataset_id?: string
}

export interface DocParseBatchInfo {
  id: string
  name: string
  parser_model_id: string
  parser_model_name?: string
  dataset_id?: string
  status: 'pending' | 'running' | 'completed' | 'failed'
  progress: number
  error?: string
  config: Record<string, any>
  total_files: number
  success_files: number
  failed_files: number
  evaluation_summary?: {
    total: number
    avg_score: number
    max_score: number
    min_score: number
    good_count: number
    poor_count: number
    files: { file_name: string; score: number }[]
  }
  started_at?: string
  completed_at?: string
  created_at?: string
}

export interface DocParseResultInfo {
  id: string
  batch_id: string
  file_name: string
  object_name: string
  file_size?: number
  status: 'pending' | 'running' | 'success' | 'failed'
  error?: string
  md_content?: string
  has_content_list: boolean
  doc_id?: string
  duration?: number
  evaluation?: {
    score: number
    metrics: Record<string, number>
    stats: Record<string, any>
    suggestions: string[]
  }
  completed_at?: string
  created_at?: string
}

// 列出可解析的源文件（MinIO documents bucket；datasetId 填写时只返回该数据集前缀下的源文件）
export const getParseSourceFiles = (datasetId?: string) => {
  return request.get<{ items: DocParseSourceFile[]; total: number }>('/doc-parser/files', {
    params: datasetId ? { dataset_id: datasetId } : undefined,
  })
}

// 上传源文件（保存待解析，仅存储原文件，不做分片；datasetId 填写时归属该数据集前缀）
export const uploadParseSourceFile = (file: File, datasetId?: string) => {
  const formData = new FormData()
  formData.append('file', file)
  return request.post<DocParseSourceFile & { success: boolean; object_name: string; dataset_id?: string }>(
    datasetId ? `/doc-parser/files/upload?dataset_id=${encodeURIComponent(datasetId)}` : '/doc-parser/files/upload',
    formData
  )
}

// 删除源文件
export const deleteParseSourceFile = (objectName: string) => {
  return request.delete(`/doc-parser/files/${objectName.split('/').map(encodeURIComponent).join('/')}`)
}

// 创建解析批次（挑选源文件提交解析；datasetId 表示数据集内触发，产物归属该数据集）
export const createDocParseBatch = (data: { name?: string; parser_model_id: string; object_names: string[]; config?: Record<string, any>; dataset_id?: string }) => {
  return request.post<DocParseBatchInfo>('/doc-parser/batches', data)
}

// 解析批次列表（datasetId 过滤数据集内的解析任务）
export const getDocParseBatches = (datasetId?: string) => {
  return request.get<DocParseBatchInfo[]>('/doc-parser/batches', {
    params: datasetId ? { dataset_id: datasetId } : undefined,
  })
}

// 解析批次详情

// 批次解析结果列表（with_content=true 时返回完整 Markdown）
export const getDocParseResults = (batchId: string, withContent?: boolean) => {
  return request.get<DocParseResultInfo[]>(`/doc-parser/batches/${batchId}/results`, {
    params: withContent ? { with_content: true } : undefined,
  })
}

// 单条解析结果详情（含完整 Markdown）
export const getDocParseResult = (resultId: string) => {
  return request.get<DocParseResultInfo>(`/doc-parser/results/${resultId}`)
}

// 删除解析批次
export const deleteDocParseBatch = (id: string) => {
  return request.delete(`/doc-parser/batches/${id}`)
}

// 评估解析批次结果
export const evaluateDocParseBatch = (batchId: string) => {
  return request.post<{ message: string; evaluated: number; evaluation_summary: DocParseBatchInfo['evaluation_summary'] }>(`/doc-parser/batches/${batchId}/evaluate`)
}

// 开源数据集API
export const getOpenSourceDatasets = (params?: { page?: number; size?: number; dataset_type?: string; language?: string; status?: string; is_public?: boolean; search?: string }) => {
  return request.get<{ items: OpenSourceDataset[]; total: number }>('/open-source-datasets', { params })
}

export const createOpenSourceDataset = (data: Partial<OpenSourceDataset>) => {
  return request.post<OpenSourceDataset>('/open-source-datasets', data)
}

export const updateOpenSourceDataset = (id: string, data: Partial<OpenSourceDataset>) => {
  return request.put<OpenSourceDataset>(`/open-source-datasets/${id}`, data)
}

export const deleteOpenSourceDataset = (id: string) => {
  return request.delete(`/open-source-datasets/${id}`)
}

// HuggingFace 数据集搜索 API
export interface HFDatasetSearchResult {
  id: string
  name: string
  url: string
  description: string
  downloads: number
  likes: number
  tags: string[]
  language: string
  task_categories: string[]
  size_info: string
}

export const searchHFDatasets = (params: { query: string; limit?: number; author?: string; tags?: string; language?: string }) => {
  return request.get<{ items: HFDatasetSearchResult[]; total: number }>('/open-source-datasets/hf-search', { params })
}

export const importHFDataset = (hfDatasetId: string) => {
  return request.post<OpenSourceDataset>('/open-source-datasets/hf-import', { hf_dataset_id: hfDatasetId })
}

// 标注矫正API
export interface SingleCorrectionRequest {
  invocation_result_id: string
  qa_record_id: string
  batch_id?: string
  llm_model_id: string
}

export const analyzeSingleCorrection = (data: SingleCorrectionRequest) => {
  return request.post<AnnotationCorrection>('/annotation-corrections/single', data)
}

export const confirmCorrection = (
  correctionId: string,
  data: { is_doubtful: boolean; doubt_reason?: string }
) => {
  return request.put<{ message: string; correction_id: string }>(
    `/annotation-corrections/${correctionId}/confirm`,
    data
  )
}

// 训练数据评估API
export interface TrainingDataEvalCreateParams {
  name: string
  description?: string
  dataset_id: string
  data_type: 'llm' | 'embedding' | 'reranker' | 'reward_model' | 'dpo' | 'vlm' | 'vla'
  config?: Record<string, any>
  metrics: string[]
  metric_configs?: Array<{
    metric_name: string
    metric_type: string
    params?: Record<string, any>
    weight?: number
    enabled?: boolean
    threshold?: number
    threshold_type?: string
  }>
  // 评估用模型（指标 requires_llm / requires_embedding 时由前端必填校验）
  llm_model_id?: string
  embedding_model_id?: string
}

export const getTrainingDataEvals = (params?: { status?: string; dataset_id?: string; data_type?: string }) => {
  return request.get<import('@/types').TrainingDataEval[]>('/training-data-evals', { params })
}

export const createTrainingDataEval = (data: TrainingDataEvalCreateParams) => {
  return request.post<import('@/types').TrainingDataEval>('/training-data-evals', data)
}

export const deleteTrainingDataEval = (id: string) => {
  return request.delete(`/training-data-evals/${id}`)
}

export const runTrainingDataEval = (id: string) => {
  return request.post<{ message: string; eval_id: string; task_id: string }>(`/training-data-evals/${id}/run`)
}

export const getTrainingDataEvalStatus = (id: string) => {
  return request.get<{
    eval_id: string
    status: string
    progress: number
    total_samples: number
    passed_samples: number
    failed_samples: number
    pass_rate: number
    error?: string
  }>(`/training-data-evals/${id}/status`)
}

export const getTrainingDataEvalResults = (id: string, params?: { status?: string; skip?: number; limit?: number }) => {
  return request.get<{
    eval_id: string
    summary?: Record<string, any>
    total?: number
    results: import('@/types').TrainingDataEvalResult[]
  }>(`/training-data-evals/${id}/results`, { params })
}

// 训练数据页的指标同样取自指标市场（scope=training_data），与普通评估共用一套指标定义
export const getAvailableTrainingDataMetrics = (dataType?: string) => {
return request.get<{ metrics: import('@/types').TrainingDataMetricDefinition[] }>(
    '/training-data-evals/metrics/available',
    { params: dataType ? { data_type: dataType } : undefined },
  )
}
// ---------------------------------------------------------------------------
// 训练数据画像 API
// ---------------------------------------------------------------------------
export interface TrainingDataProfileCreateParams {
  dataset_id: string
  name?: string
  description?: string
  llm_mode?: 'off' | 'sample' | 'full'
  llm_model_id?: string
  llm_sample_size?: number
}

export const getTrainingDataProfiles = (params?: { dataset_id?: string; status?: string }) => {
  return request.get<import('@/types').TrainingDataProfile[]>('/training-data-profiles', { params })
}

export const createTrainingDataProfile = (data: TrainingDataProfileCreateParams) => {
  return request.post<import('@/types').TrainingDataProfile>('/training-data-profiles', data)
}

export const getTrainingDataProfile = (id: string) => {
  return request.get<import('@/types').TrainingDataProfile>(`/training-data-profiles/${id}`)
}

export const getTrainingDataProfileStatus = (id: string) => {
  return request.get<{ profile_id: string; status: string; progress: number; total_samples: number; error?: string }>(
    `/training-data-profiles/${id}/status`
  )
}

export const runTrainingDataProfile = (
  id: string,
  body?: { llm_mode?: 'off' | 'sample' | 'full'; llm_model_id?: string; llm_sample_size?: number }
) => {
  return request.post<import('@/types').TrainingDataProfile>(`/training-data-profiles/${id}/run`, body ?? {})
}

export const deleteTrainingDataProfile = (id: string) => {
  return request.delete(`/training-data-profiles/${id}`)
}

export const getTrainingDataProfileRecords = (
  id: string,
  params?: { skip?: number; limit?: number; format?: string; label?: string }
) => {
  return request.get<{ total: number; records: Array<Record<string, any>> }>(
    `/training-data-profiles/${id}/records`,
    { params }
  )
}

export const getUltraDataSamples = () => {
  return request.get<{ items: import('@/types').UltraDataSampleItem[]; total: number }>(
    '/training-data-profiles/ultradata/samples'
  )
}

export const importUltraDataSample = (data: {
  sample: string
  name?: string
  llm_mode?: 'off' | 'sample' | 'full'
  llm_model_id?: string
  llm_sample_size?: number
}) => {
  return request.post<{ dataset_id: string; dataset_name: string; imported: number; profile: Record<string, any> }>(
    '/training-data-profiles/ultradata/import',
    data
  )
}

// ---------------------------------------------------------------------------
// 多模态嵌入评测 API
// ---------------------------------------------------------------------------
export const getMMDatasets = () => {
  return request.get<MMDataset[]>('/mm-embeddings/datasets')
}

export const getMMDataset = (id: string, limit = 20) => {
  return request.get<MMDatasetDetail>(`/mm-embeddings/datasets/${id}`, { params: { limit } })
}

// 导入可能包含上千张图片，后端要逐张下载/校验/入库，30s 默认超时不够
export const importMMDataset = (data: { file: File; name: string; description?: string }) => {
  const formData = new FormData()
  formData.append('file', data.file)
  formData.append('name', data.name)
  formData.append('description', data.description || '')
  return request.post<MMDataset>('/mm-embeddings/datasets', formData, { timeout: 600000 })
}

export const deleteMMDataset = (id: string) => {
  return request.delete<{ deleted: boolean; images_removed: number }>(`/mm-embeddings/datasets/${id}`)
}

export const getMMRuns = (params?: { dataset_id?: string; status?: string; limit?: number }) => {
  return request.get<MMRun[]>('/mm-embeddings/runs', { params })
}

export const getMMRun = (id: string) => {
  return request.get<MMRun>(`/mm-embeddings/runs/${id}`)
}

export const createMMRun = (data: {
  name?: string
  dataset_id: string
  model_id: string
  params?: Record<string, any>
}) => {
  return request.post<MMRun>('/mm-embeddings/runs', data)
}

export const cancelMMRun = (id: string, force = false) => {
  return request.post<{ cancelled: boolean; forced: boolean; message: string }>(
    `/mm-embeddings/runs/${id}/cancel`,
    null,
    { params: { force } },
  )
}

export const rerunMMRun = (id: string) => {
  return request.post<MMRun>(`/mm-embeddings/runs/${id}/rerun`)
}

export const getMMRunQueries = (
  id: string,
  params?: { page?: number; page_size?: number; subset?: string; only_missed?: boolean },
) => {
  return request.get<MMQueryResultPage>(`/mm-embeddings/runs/${id}/queries`, { params })
}

