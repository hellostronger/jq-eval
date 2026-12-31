// 类型定义

export type ModelType = 'llm' | 'embedding' | 'reranker' | 'doc_parser'

// 文档解析服务提供商
export interface ModelConfig {
  id: string
  name: string
  model_type: ModelType
  provider: string
  model_name: string
  endpoint: string
  api_key_masked?: string  // 掩码显示，如 "sk-***abc"
  params: {
    temperature?: number
    max_tokens?: number
    // 出站超时（秒）与重试次数：留空由 llm_client 取默认值 300 / 2
    timeout?: number
    max_retries?: number
    // 额外请求参数，顶层透传给LLM API（如关闭思考）
    extra_params?: Record<string, any>
    // 文档解析服务配置（doc_parser 类型）
    output_format?: string
    language?: string
    backend_url?: string
  }
  api_key?: string  // 仅用于创建/更新时传递
  dimension?: number
  max_input_length?: number
  is_vlm?: boolean  // 是否为视觉语言模型（支持识别图片）
  is_default: boolean
  status: string
  save_logs?: boolean  // 是否保存请求响应日志
}

export interface RAGSystem {
  id: string
  name: string
  system_type: string
  description?: string
  connection_config: Record<string, any>
  llm_config?: Record<string, any>
  retrieval_config?: Record<string, any>
  status: string
  health_status?: string
  total_calls: number
  created_at: string
}

export interface Dataset {
  id: string
  name: string
  description?: string
  source_type?: string
  record_count: number
  has_ground_truth: boolean
  has_contexts: boolean
  status: string
  created_at?: string
}

export interface QARecord {
  id: string
  question: string
  answer?: string
  contexts?: string[]
  ground_truth?: string
  question_type?: string
  difficulty?: string
  target_chunk_ids?: string[]  // 检索指标 ground truth（基准数据集标注）
  metadata?: Record<string, any>
  created_at: string
}

export interface Evaluation {
  id: string
  name: string
  description?: string
  dataset_id?: string  // 可选，如果选择调用批次可从中获取
  rag_system_id?: string
  llm_model_id?: string
  embedding_model_id?: string
  invocation_batch_id?: string  // 关联的调用批次
  reuse_invocation?: boolean  // 是否复用存量调用结果
  metrics: string[]
  batch_size: number
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'
  progress?: number  // 0-100，运行中由后端上报
  error?: string     // 失败原因（failed 时由后端返回）
  // 协作式取消已置位但 worker 没动 → 页面需要给出「强制取消」入口
  cancel_requested?: boolean
  started_at?: string
  completed_at?: string
  summary?: Record<string, any>
  created_at: string
}

// 调用批次类型
export interface InvocationBatch {
  id: string
  name: string
  dataset_id: string
  rag_system_id: string
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'
  total_count: number
  completed_count: number
  failed_count: number
  error?: string
  // 取消请求已提交（worker 在下一条 QA 边界才真正停下，界面据此提示）
  cancel_requested?: boolean
  // 取样范围：非空表示这批只跑数据集中的一段，进度分母也随之变小
  qa_limit?: number | null
  qa_offset?: number | null
  started_at?: string
  completed_at?: string
  created_at: string
}

// 调用结果类型
export interface InvocationResult {
  id: string
  batch_id: string
  qa_record_id: string
  rag_system_id: string
  question: string
  answer?: string
  contexts?: string[]
  latency?: number
  status: 'pending' | 'success' | 'failed'
  error?: string
  created_at: string
  ground_truth?: string  // 标准答案
}

export interface EvalResult {
  id: string
  evaluation_id: string
  qa_record_id: string
  metric_scores: Record<string, { score: number; error?: string }>
  created_at: string
}

export interface MetricDefinition {
  id: string
  name: string
  display_name: string
  category: string
  framework: string
  description: string
  requires_llm: boolean
  requires_embedding: boolean
  requires_ground_truth: boolean
  requires_contexts: boolean
  params_schema?: Record<string, any>
  // 作用域：rag=检索/生成评估，training_data=训练数据质量评估
  scope?: MetricScope
  // 适用的训练数据类型，仅 training_data 作用域有值
  data_types?: string[] | null
  default_threshold?: number | null
  threshold_type?: string | null
}

/** 指标市场收录的两套指标体系 */
export type MetricScope = 'rag' | 'training_data'

export interface DataSource {
  id: string
  name: string
  source_type?: string
  system_type: string
  connection_config: Record<string, any>
  rag_system_id?: string
  created_at: string
}

// 生成测试数据集请求
export interface GenerateRequest {
  sources: Array<{
    source_type: 'text_input' | 'existing_doc'
    texts?: string[]
    document_ids?: string[]
  }>
  test_size: number
  distributions: Record<string, number>
  llm_model_id: string
  embedding_model_id: string
}

export interface SystemStats {
  total_datasets: number
  total_qa_records: number
  evaluations: {
    total: number
    completed: number
    running: number
    pending: number
    failed: number
  }
  total_rag_systems: number
  models: {
    llm: number
    embedding: number
    reranker: number
  }
}

// 热点新闻相关类型
export interface NewsSource {
  id: string
  name: string
  domain: string
  source_url: string
  source_type: string
  crawl_config: Record<string, any>
  crawl_frequency: string
  is_active: boolean
  last_crawl_at?: string
  last_crawl_status?: string
  total_articles: number
}

export interface HotArticle {
  id: string
  source_id: string
  title: string
  content?: string
  author?: string
  published_at?: string
  crawled_at: string
  source_url?: string
  category?: string
  tags: string[]
  content_length?: number
  language?: string
}

export interface NewsStats {
  sources: {
    total: number
    active: number
  }
  articles: {
    total: number
    today: number
  }
  by_domain: Record<string, number>
}

// 文档类型
export interface DocumentInfo {
  id: string
  title?: string
  content?: string
  file_type?: string
  source_type?: string
  dataset_id?: string
  chunk_count?: number
}

// 分片类型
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

// 压测任务类型
export interface LoadTest {
  id: string
  name: string
  description?: string
  rag_system_id?: string
  target_model_id?: string  // 大模型直连压测（与 rag_system_id 二选一）
  test_mode: 'qps_limit' | 'latency_dist'
  test_type: 'first_token' | 'full_response'
  latency_threshold?: number  // latency_dist模式下可选
  initial_concurrency?: number  // qps_limit模式
  step?: number  // qps_limit模式
  max_concurrency?: number  // qps_limit模式
  concurrency_levels?: number[]  // latency_dist模式
  dataset_id?: string
  questions?: string[]
  status: 'pending' | 'running' | 'completed' | 'failed'
  progress: number
  error?: string
  result?: LoadTestResult
  started_at?: string
  completed_at?: string
  created_at: string
}

// 压测结果类型
export type LoadTestResult = LoadTestQpsLimitResult | LoadTestLatencyDistResult

// 错误分类汇总（压测失败原因）
export interface LoadTestErrorSummary {
  error_categories: Record<string, number>  // 分类 -> 次数（如 请求超时/连接失败/限流(429)/延迟超阈值）
  failed_samples: Array<{
    index: number
    fail_type: 'exception' | 'request_error' | 'slow'
    latency?: number
    error: string
  }>
  top_errors: string[]
  slow_count: number
  request_fail_count: number
}

// QPS上限测试结果
export interface LoadTestStepResult {
  concurrency: number
  qps: number
  success_rate: number
  latency_stats: LatencyStats
  meets_threshold?: boolean
  failed_count?: number
  error_summary?: LoadTestErrorSummary
}

// QPS上限测试结果
export interface LoadTestQpsLimitResult {
  test_mode: 'qps_limit'
  max_qps: number
  max_concurrency: number
  latency_threshold: number
  test_type: string
  stopped_at_concurrency?: number | null
  stop_reason?: 'request_failed' | 'latency_exceeded' | 'max_concurrency_reached' | string
  step_results: LoadTestStepResult[]
}

// 响应时间分布测试结果
export interface LoadTestLatencyDistResult {
  test_mode: 'latency_dist'
  test_type: string
  latency_threshold?: number
  levels: LoadTestStepResult[]
}

// 延迟统计
export interface LatencyStats {
  mean: number
  median: number
  min: number
  max: number
  p50: number
  p90: number
  p99: number
}

// 开源数据集类型
export interface OpenSourceDataset {
  id: string
  name: string
  url: string
  description?: string
  dataset_type?: string
  size_info?: string
  language?: string
  is_public: boolean
  tags: string[]
  status: string
  created_at: string
  updated_at: string
}

// 标注矫正类型
export interface AnnotationCorrection {
  id: string
  invocation_result_id?: string
  qa_record_id?: string
  batch_id?: string
  status: 'pending' | 'analyzing' | 'completed' | 'failed'
  different_statements: Array<{
    statement: string
    source: 'system' | 'ground_truth'
    type: 'unique' | 'conflicting'
    verification_question?: string
    supported?: boolean
    conflict_with?: string
    conflict_description?: string
  }>
  evidence_results: Array<{
    statement: string
    question: string
    supported: boolean
    supporting_chunks: Array<{
      chunk_id?: string
      content: string
      relevance_score?: number
    }>
    reason?: string
  }>
  is_doubtful: boolean
  doubt_reason?: string
  is_confirmed: boolean
  confirmed_at?: string
  summary?: string
  analysis_duration?: string
  error?: string
  created_at?: string
}

// 训练数据评估相关类型
export interface TrainingDataEval {
  id: string
  name: string
  description?: string
  dataset_id: string
  data_type: TrainingDataType
  config: Record<string, any>
  metrics: string[]
  status: 'pending' | 'running' | 'completed' | 'failed'
  progress: number
  total_samples: number
  passed_samples: number
  failed_samples: number
  pass_rate: number
  summary?: Record<string, any>
  quality_distribution?: Record<string, number>
  started_at?: string
  completed_at?: string
  created_at?: string
}

export interface TrainingDataEvalResult {
  id: string
  eval_id: string
  qa_record_id: string
  question: string
  answer?: string
  scores: Record<string, { score: number; passed: boolean }>
  details?: Record<string, any>
  quality_tags: string[]
  issues: string[]
  suggestions: string[]
  status: 'passed' | 'failed' | 'warning'
  overall_score: number
  created_at?: string
}

// 训练数据类型
export type TrainingDataType = 'llm' | 'embedding' | 'reranker' | 'reward_model' | 'dpo' | 'vlm' | 'vla'

export interface TrainingDataMetricDefinition {
  // 指标市场（metric_definitions）里的记录 id，提交时用于建立外键
  id?: string
  name: string
  display_name: string
  description: string
  category: string
  data_types: string[]
  requires_llm: boolean
  requires_embedding: boolean
  requires_ground_truth: boolean
  range_min: number
  range_max: number
  higher_is_better: boolean
  default_threshold: number
  threshold_type: string
}

// ---------------------------------------------------------------------------
// 训练数据画像
// ---------------------------------------------------------------------------
export interface TrainingDataProfile {
  id: string
  name: string
  description?: string
  dataset_id: string
  source: string
  format?: string
  level?: string
  tags: string[]
  status: 'pending' | 'running' | 'completed' | 'failed'
  progress: number
  error?: string
  total_samples: number
  unique_samples: number
  duplicate_rate: number
  sampled: boolean
  overview?: {
    total: number
    unique: number
    duplicate_count: number
    duplicate_rate: number
    char_length: { min: number; max: number; avg: number; p50: number; p90: number }
    tokens: { total: number; avg: number }
    avg_turns: number
    scored_ratio: number
    score_mean?: number
  }
  schema_profile?: Array<{
    name: string
    coverage: number
    types: Record<string, number>
    example?: string
    values?: Array<{ value: string | number | boolean; count: number; ratio: number }>
    numeric?: { min: number; max: number; mean: number }
    text?: { avg_len: number; max_len: number }
  }>
  classification?: {
    formats: Array<{ key: string; label: string; count: number; ratio: number }>
    languages: Array<{ key: string; count: number; ratio: number }>
    domains: Array<{ key: string; count: number; ratio: number }>
    top_domains?: Array<{ key: string; count: number; ratio: number }>
    length_buckets: Array<{ key: string; count: number }>
    structure: {
      // 对话轮次画像（均值会骗人，务必看 p50/p90 与分布）
      round_field?: string
      round_stats?: { min: number; max: number; avg: number; p50: number; p90: number; samples?: number }
      round_distribution?: Array<{ key: string; count: number }>
      round_observations?: string[]
      single_turn_ratio?: number
      multi_turn_ratio?: number
      deep_turn_ratio?: number
      // 旧口径：消息条数，保留兼容
      avg_turns: number
      multi_turn_ratio_msgs?: number
      tool_call_ratio: number
      thinking_ratio: number
    }
    // 通用层：schema 探测 + 按能力分派的统计器
    generic?: {
      schema?: {
        fields?: Array<{ field: string; kind: string; roles: string[]; coverage: number }>
        role_fields?: Record<string, string>
        capabilities?: string[]
      }
      capabilities?: string[]
      applied?: string[]
      skipped?: Array<{ name: string; reason: string }>
      dimensions?: Record<string, any>
    }
    primary_format: string
    primary_format_label: string
    level: string
    level_reason: string
  }
  quality?: {
    score: number
    grade: string
    empty_rate: number
    duplicate_rate: number
    overlong_rate: number
    too_short_rate: number
    score_mean?: number
    score_p50?: number
    score_min?: number
    score_max?: number
    issues: string[]
  }
  samples?: Array<Record<string, any>>
  summary?: string
  llm_mode: 'off' | 'sample' | 'full'
  llm_model_id?: string
  llm_sample_size: number
  llm_analysis?: {
    mode?: string
    status?: string
    reason?: string
    error?: string
    what_is_it?: string
    content_summary?: string
    style_and_format?: string
    quality_impression?: string
    strengths?: string[]
    weaknesses?: string[]
    suggested_uses?: string[]
    risks?: string[]
    notes?: string
    analyzed_records?: number
    topic_counts?: Record<string, number>
    quality_hist?: Record<string, number>
    issues?: string[]
    per_record?: Array<{ batch: number; idx?: number; topics: string[]; quality: number; issue?: string }>
    truncated?: boolean
  }
  source_meta?: Record<string, any>
  completed_at?: string
  created_at?: string
}

export interface UltraDataSampleItem {
  key: string
  title: string
  repo: string
  level: string
  description?: string
  format?: string
  available: boolean
  count?: number
}

// ---------- 多模态嵌入评测 ----------
// 数据集是 (query, candidate) 对，指标为候选池内排序的 Recall@k/MRR/nDCG
export interface MMDataset {
  id: string
  name: string
  description?: string
  status: 'importing' | 'ready' | 'failed'
  record_count: number
  query_count: number
  image_count: number
  // subset -> { queries, candidates }
  subset_stats?: Record<string, { queries: number; candidates: number }>
  source_meta?: Record<string, any>
  error?: string
  created_at?: string
}

export interface MMSamplePreview {
  qid: string
  subset?: string
  query_text?: string
  query_image_url?: string
  target_text?: string
  target_image_url?: string
  label: number
}

export interface MMDatasetDetail extends MMDataset {
  samples: MMSamplePreview[]
}

export interface MMMetrics {
  query_count?: number
  'recall@1'?: number
  'recall@5'?: number
  'recall@10'?: number
  'mrr@10'?: number
  'ndcg@10'?: number
}

export interface MMRetrievedItem {
  label: number
  score: number
  text?: string | null
  image?: string | null
  image_url?: string | null
}

export interface MMQueryResult {
  id: string
  qid: string
  subset?: string
  rank?: number | null
  candidate_count: number
  positive_count: number
  metrics?: MMMetrics
  retrieved_top: MMRetrievedItem[]
}

export interface MMQueryResultPage {
  items: MMQueryResult[]
  total: number
  page: number
  page_size: number
  top_k: number
}

export interface MMRun {
  id: string
  name: string
  dataset_id: string
  dataset_name?: string
  model_id: string
  model_name?: string
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'
  progress: number
  error?: string
  params?: {
    image_transport?: 'data_url' | 'url'
    request_format?: 'content_array' | 'messages' | 'text_only'
    batch_size?: number
    top_k?: number
    timeout?: number
    max_retries?: number
  }
  metrics?: MMMetrics
  // subset -> 汇总指标（含 query_count）
  subset_metrics?: Record<string, MMMetrics>
  query_count: number
  skipped_queries: number
  encoded_items: number
  started_at?: string
  completed_at?: string
  created_at?: string
}

