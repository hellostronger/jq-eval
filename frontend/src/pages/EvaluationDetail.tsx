import React, { useEffect, useState } from 'react'
import { Card, Descriptions, Table, Tag, Tabs, Row, Col, Statistic, Button, message, Space, Modal, Switch, Alert, Select, InputNumber, Tooltip, Popconfirm } from 'antd'
import { useParams } from 'react-router-dom'
import { ReloadOutlined, StopOutlined } from '@ant-design/icons'
import { formatShortTime, formatTime } from '@/utils/format'
import ReactECharts from 'echarts-for-react'
import { getEvaluation, getEvaluationResults, getEvaluationAnalysis, retryEvaluationWithOption, cancelEvaluation } from '@/api'
import { usePollingWhenRunning } from '@/hooks/usePollingWhenRunning'
import type { EvaluationAnalysis } from '@/api'
import type { Evaluation } from '@/types'

interface EvalResult {
  id: string
  qa_record_id: string
  question: string
  answer?: string
  ground_truth?: string
  metric_scores: Record<string, { score: number; error?: string }>
  details?: Record<string, any>
  // 逐条归因字段（后端 /results 直出，前端不再自己猜低分来源）
  target_chunk_ids?: string[]
  retrieval_ids?: string[]
  contexts_count?: number | null
  gold_hit?: boolean | null
  attribution?: string
  invocation_error?: string | null
  created_at?: string
}

interface Summary {
  overall_score: number
  metrics: Record<string, { mean: number; std: number; min: number; max: number; count?: number; failed_count?: number }>
  // 计算失败的指标及其原因（去重后的样本）。此前这些失败被静默丢弃，
  // 指标会直接从汇总里消失，用户看不出是系统出了问题还是没配这个指标。
  metric_errors?: Record<string, string[]>
  // RAG 调用本身失败的样本数与原因。与"指标算不出来"是两回事：
  // 分数低/算不出可能只是 RAG 挂了，不该读成模型质量问题。
  invocation_failed_count?: number
  invocation_errors?: string[]
  // 分母口径：total_records 是 QA 总数，scored_records 才是真正参与统计的
  // 条数（调用失败的被剔除），两者之差必须能被用户看到
  scored_records?: number
  total_records?: number
}

// 后端归因分桶 → 中文标签。口径与 app/api/v1/evaluations.py:ATTRIBUTION_BUCKETS 一致，
// 改一边必须同步另一边，否则筛选下拉和列里的标签会指不同的样本集。
const ATTRIBUTION_LABELS: Record<string, { text: string; color: string }> = {
  call_failed: { text: '调用失败', color: 'volcano' },
  retrieval_miss: { text: '检索漏召', color: 'red' },
  retrieved_but_answer_weak: { text: '召回了没答好', color: 'orange' },
  retrieved_ok: { text: '链路正常', color: 'green' },
  no_retrieval_trace: { text: '无检索轨迹', color: 'default' },
  no_gold: { text: '缺 gold 分片', color: 'default' },
}

const RETRIEVAL_STEP_LABELS: Record<string, { text: string; color: string; hint: string }> = {
  gold_in_final: { text: '检索命中', color: 'green', hint: 'gold 已在最终返回列表里，低分要往下游看' },
  lost_in_fusion: { text: '融合挤掉', color: 'magenta', hint: '某一路已捞到 gold，融合/重排把它排出了列表——调配比或加 reranker' },
  lost_in_truncation: { text: '被 top-k 截断', color: 'orange', hint: 'gold 在通道里排在最终列表长度之外——把 top-k 调大才有效，改配比没用' },
  channel_all_miss: { text: '各通道都没捞到', color: 'red', hint: '所有召回通道都没有 gold——动分片、索引或 query 理解' },
  no_trace: { text: '无通道轨迹', color: 'default', hint: '被测系统没回传轨迹，只能判到「漏召」这一层' },
  no_gold: { text: '缺 gold', color: 'default', hint: '数据集没有检索 gold，检索指标无从判断' },
}

const EvaluationDetail: React.FC = () => {
  const { id } = useParams<{ id: string }>()
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null)
  const [results, setResults] = useState<EvalResult[]>([])
  const [total, setTotal] = useState(0)
  const [summary, setSummary] = useState<Summary | null>(null)
  const [analysis, setAnalysis] = useState<EvaluationAnalysis | null>(null)
  const [loading, setLoading] = useState(false)
  const [resultPage, setResultPage] = useState(1)
  const [resultPageSize, setResultPageSize] = useState(50)
  const [retrying, setRetrying] = useState(false)
  const [cancelling, setCancelling] = useState(false)
  const [retryModalVisible, setRetryModalVisible] = useState(false)
  const [reuseInvocation, setReuseInvocation] = useState(true)
  // badcase 视图：按指标低分阈值筛样本（默认阈值与根因分析里的 0.6 一致）
  const [badcaseMetric, setBadcaseMetric] = useState<string>('')
  const [badcaseMax, setBadcaseMax] = useState<number | null>(null)
  // 按环节筛 badcase：检索漏召 / 召回了没答好 是两类完全不同的修法
  const [badcaseAttribution, setBadcaseAttribution] = useState<string>('')
  // 漏召再下一层：各通道都没捞到（改索引）还是融合挤掉（调配比）
  const [badcaseStep, setBadcaseStep] = useState<string>('')

  // 返回取到的状态，供轮询判断"是否刚刚跑完"（闭包里的 evaluation 是旧值，不能用）
  const fetchEvaluation = async (): Promise<string | undefined> => {
    if (!id) return
    try {
      const data = await getEvaluation(id)
      setEvaluation(data)
      return data?.status
    } catch (e) {
      // 错误已在拦截器处理
    }
  }

  // 服务端分页：不传参后端 limit 封顶 100，>100 条时旧实现第 3 页起永远空白
  const fetchResults = async (page = 1, pageSize = 50) => {
    if (!id) return
    setLoading(true)
    try {
      const filters: Record<string, any> = { skip: (page - 1) * pageSize, limit: pageSize }
      // 只看 badcase：按所选指标的低分阈值筛，后端筛所以 total 与翻页口径一致
      if (badcaseMetric && badcaseMax != null) {
        filters.metric = badcaseMetric
        filters.max_score = badcaseMax
      }
      if (badcaseAttribution) {
        filters.attribution = badcaseAttribution
      }
      if (badcaseStep) {
        filters.step = badcaseStep
      }
      const data = await getEvaluationResults(id, filters)
      // 后端返回 { results: [...], total, summary }，提取 results 数组和 summary
      setResults(data?.results || [])
      setTotal(data?.total || data?.results?.length || 0)
      setSummary(data?.summary || null)
      // 有结果时拉取根因分析（无结果后端返 400，静默忽略）
      if (data?.results?.length) {
        try {
          const res = await getEvaluationAnalysis(id)
          setAnalysis(res?.analysis || null)
        } catch {
          setAnalysis(null)
        }
      }
    } catch (e) {
      // 错误已在拦截器处理
    } finally {
      setLoading(false)
    }
  }

  const handleRetry = async () => {
    if (!id || !evaluation) return
    setRetryModalVisible(true)
    setReuseInvocation(evaluation.reuse_invocation ?? true)
  }

  const handleCancel = async (force = false) => {
    if (!id) return
    setCancelling(true)
    try {
      const res = await cancelEvaluation(id, force)
      message.success(res?.message || '取消请求已提交')
      if (force) {
        // 强制取消是纯库侧终结，状态已经落成 cancelled，立刻刷新
        await fetchEvaluation()
      } else {
        // 协作式取消：worker 在批次边界停止后状态才变 cancelled，稍后轮询刷新
        setEvaluation((prev) => (prev ? { ...prev, cancel_requested: true } : prev))
        setTimeout(() => fetchEvaluation(), 3000)
      }
    } catch (e) {
      // 错误已在拦截器处理
    } finally {
      setCancelling(false)
    }
  }

  const confirmRetry = async () => {
    if (!id) return
    setRetrying(true)
    try {
      await retryEvaluationWithOption(id, reuseInvocation)
      message.success('评估任务已重新启动')
      setRetryModalVisible(false)
      // 刷新评估信息
      await fetchEvaluation()
      setResults([])
      setSummary(null)
      setAnalysis(null)
    } catch (e) {
      message.error('重试失败')
    } finally {
      setRetrying(false)
    }
  }

  useEffect(() => {
    fetchEvaluation()
    fetchResults()
  }, [id])

  // 归因分桶是后端筛的，换桶必须重新拉：否则页面上还是上一个桶的样本
  useEffect(() => {
    if (!evaluation) return
    setResultPage(1)
    fetchResults(1, resultPageSize)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [badcaseAttribution])

  // 运行中轮询：否则停在详情页时状态和进度永远不更新，
  // 任务跑完了也看不到结果，只能手动刷新。
  // 用 fetchEvaluation 返回的状态判断是否刚跑完（不能用闭包里的旧 evaluation）
  usePollingWhenRunning(
    evaluation?.status === 'running',
    async () => {
      const status = await fetchEvaluation()
      if (status && status !== 'running') await fetchResults()
    },
    5000,
    [id]
  )

  const getStatusType = (status: string) => {
    const types: Record<string, 'success' | 'warning' | 'processing' | 'error' | 'default'> = {
      completed: 'success',
      running: 'processing',
      pending: 'default',
      failed: 'error',
      cancelled: 'warning',
    }
    return types[status] || 'default'
  }

  // 未完成状态没有结果可看，但必须说清楚"为什么没有"，不能整页留白
  const NON_COMPLETED_HINT: Record<string, string> = {
    pending: '任务已创建但尚未启动：请回到「评估任务」列表点击「启动」',
    running: '任务正在运行，完成后刷新本页即可查看结果',
    failed: '评估失败',
    cancelled: '任务已取消',
  }

  const metricsColumns = [
    {
      title: '问题',
      dataIndex: 'question',
      key: 'question',
      width: 200,
      ellipsis: true,
      render: (text: string) => <span title={text}>{text}</span>,
    },
    {
      title: '参考答案',
      dataIndex: 'ground_truth',
      key: 'ground_truth',
      width: 150,
      ellipsis: true,
      render: (text?: string) => text ? <span title={text}>{text}</span> : '-',
    },
    ...((evaluation?.metrics || []).map(metric => ({
      title: metric,
      key: metric,
      width: 100,
      render: (record: EvalResult) => {
        const score = record.metric_scores?.[metric]
        if (!score) return <Tag color="default">无</Tag>
        if (score.error) return <Tag color="error">错误</Tag>
        return <span>{typeof score.score === 'number' ? score.score.toFixed(4) : score.score}</span>
      },
    }))),
    {
      title: '低分归因',
      key: 'attribution',
      width: 170,
      // 一眼区分"检索没召回"和"召回了没答好"，不必再翻调用结果。
      // 后端没给 attribution（旧评估）时退回 gold_hit 判断
      render: (record: EvalResult) => {
        const key = record.attribution || (
          record.invocation_error ? 'call_failed'
            : record.gold_hit === true ? 'retrieved_ok'
              : record.gold_hit === false ? 'retrieval_miss'
                : 'no_retrieval_trace'
        )
        const label = ATTRIBUTION_LABELS[key] || { text: key, color: 'default' }
        const summary = (record as any).trace_summary
        const step = summary?.retrieval_step
        const stepLabel = step ? RETRIEVAL_STEP_LABELS[step] || { text: step, color: 'default', hint: '' } : null
        const ranks = summary?.gold_channel_ranks || {}
        return (
          <Space size={4} wrap>
            <Tag color={label.color} title={record.invocation_error || undefined}>{label.text}</Tag>
            {stepLabel && step !== 'gold_in_final' && (
              // 漏召再下一层：某一路第几名捞到过 gold
              <Tooltip title={Object.keys(ranks).length
                ? 'gold 在各通道的最好名次：' + Object.entries(ranks).map(([c, r]) => `${c}#${r}`).join('，')
                : stepLabel.hint}>
                <Tag color={stepLabel.color}>{stepLabel.text}</Tag>
              </Tooltip>
            )}
          </Space>
        )
      },
    },
    {
      title: '时间',
      dataIndex: 'created_at',
      key: 'created_at',
      width: 100,
      render: (date?: string) => formatShortTime(date),
    },
  ]

  // 详细结果表总宽 = 问题 200 + 参考答案 150 + 归因 170 + 每个指标列 100 + 时间 100
  const metricsTableWidth = 200 + 150 + 170 + (evaluation?.metrics?.length || 0) * 100 + 100

  const barOption = {
    tooltip: { trigger: 'axis' },
    xAxis: {
      type: 'category',
      data: Object.keys(summary?.metrics || {}),
    },
    yAxis: { type: 'value', max: 1 },
    series: [
      {
        type: 'bar',
        data: Object.entries(summary?.metrics || {}).map(([_, v]) => ({
          value: v.mean,
          itemStyle: { color: '#1890ff' },
        })),
      },
    ],
  }

  const tabItems = [
    {
      key: 'summary',
      label: '评估摘要',
      children: (
        <>
          <Row gutter={16}>
            <Col span={8}>
              <Card>
                <Statistic
                  title="综合得分"
                  value={summary?.overall_score || 0}
                  precision={4}
                  suffix="/ 1.0"
                />
              </Card>
            </Col>
            <Col span={16}>
              <Card title="指标得分分布">
                <ReactECharts option={barOption} style={{ height: 200 }} />
              </Card>
            </Col>
          </Row>
          {summary && summary.metrics && (
            <Card title="详细统计" style={{ marginTop: 16 }}>
              <Row gutter={16}>
                {Object.entries(summary.metrics).map(([metric, stats]) => (
                  <Col span={6} key={metric}>
                    <Card size="small" title={metric}>
                      <Statistic title="平均值" value={stats.mean} precision={4} />
                      <Statistic title="标准差" value={stats.std} precision={4} />
                      <Statistic title="最小值" value={stats.min} precision={4} />
                      <Statistic title="最大值" value={stats.max} precision={4} />
                      {stats.failed_count ? (
                        <Statistic
                          title="计算失败"
                          value={stats.failed_count}
                          valueStyle={{ color: '#cf1322' }}
                        />
                      ) : null}
                    </Card>
                  </Col>
                ))}
              </Row>
            </Card>
          )}
          {summary && summary.invocation_failed_count ? (
            <Alert
              type="error"
              showIcon
              style={{ marginTop: 16 }}
              message={`${summary.invocation_failed_count} 条样本的 RAG 调用失败`}
              description={
                <div>
                  {(summary.invocation_errors || []).map((e, i) => (
                    <div key={i} style={{ marginTop: 4 }}>{e}</div>
                  ))}
                  <div style={{ marginTop: 8, color: '#666' }}>
                    这些样本没有 RAG 输出，已从所有指标统计中剔除
                    （{summary.scored_records ?? '-'} / {summary.total_records ?? '-'} 条参与计算），
                    不应解读为 RAG 系统回答质量差。
                  </div>
                </div>
              }
            />
          ) : null}
          {summary && summary.metric_errors && Object.keys(summary.metric_errors).length > 0 && (
            <Alert
              type="warning"
              showIcon
              style={{ marginTop: 16 }}
              message="部分指标未能计算完成"
              description={
                <div>
                  {Object.entries(summary.metric_errors).map(([metric, errs]) => (
                    <div key={metric} style={{ marginTop: 4 }}>
                      <strong>{metric}</strong>：{errs.join('；')}
                    </div>
                  ))}
                  <div style={{ marginTop: 8, color: '#666' }}>
                    这些指标的有效分数已从统计中剔除，报告里的均值仅基于成功计算的记录。
                  </div>
                </div>
              }
            />
          )}
        </>
      ),
    },
    {
      key: 'analysis',
      label: '根因分析',
      children: analysis ? (
        <>
          <Card title="根因定位" style={{ marginBottom: 16 }}>
            <Space direction="vertical">
              <span>
                瓶颈环节：
                <Tag color={analysis.root_cause.stage === 'none' ? 'green' : 'volcano'}>
                  {{
                    retrieval: '检索', generation: '生成', knowledge: '知识覆盖',
                    invocation: '上游调用', unknown: '无法判定', none: '无明显瓶颈',
                  }[analysis.root_cause.stage] || analysis.root_cause.stage}
                </Tag>
                置信度：
                <Tag color={{ high: 'red', medium: 'orange' }[analysis.root_cause.confidence] || 'default'}>
                  {{ high: '高', medium: '中', low: '低' }[analysis.root_cause.confidence] || analysis.root_cause.confidence}
                </Tag>
              </span>
              {analysis.root_cause.evidence && (
                <span style={{ color: '#888' }}>判定依据：{analysis.root_cause.evidence}</span>
              )}
              <span>
                阶段均值：
                <Tag>检索 {analysis.retrieval_analysis.average ?? '-'}</Tag>
                <Tag>生成 {analysis.generation_analysis.average ?? '-'}</Tag>
              </span>
              {/* 逐环归因分布：均值好看但一半样本漏召时，这里才是真相 */}
              {analysis.attribution && analysis.attribution.total > 0 && (
                <Space wrap size={4}>
                  <span>逐环分布：</span>
                  {Object.entries(analysis.attribution.counts)
                    .filter(([, n]) => n > 0)
                    .map(([k, n]) => {
                      const label = ATTRIBUTION_LABELS[k] || { text: k, color: 'default' }
                      return (
                        <Tag
                          key={k}
                          color={label.color}
                          style={{ cursor: 'pointer' }}
                          onClick={() => {
                            setBadcaseAttribution(k)
                            setResultPage(1)
                          }}
                        >
                          {label.text} {n}（{(analysis.attribution!.ratios[k] * 100).toFixed(0)}%）
                        </Tag>
                      )
                    })}
                </Space>
              )}
              {analysis.weak_metrics.length > 0 && (
                <span>
                  未达标指标：
                  {analysis.weak_metrics.map(m => <Tag key={m} color="error">{m}</Tag>)}
                </span>
              )}
            </Space>
          </Card>
          {/* 通道级下钻：只有 retrieval_ids 时归因止步于「漏召」，
              这里才说清是各通道都没捞到，还是捞到了被融合挤掉 */}
          {analysis.retrieval_trace_analysis && analysis.retrieval_trace_analysis.coverage.with_channels > 0 && (
            <Card
              title={`检索通道下钻（有轨迹 ${analysis.retrieval_trace_analysis.coverage.with_channels}/${analysis.retrieval_trace_analysis.coverage.total} 条）`}
            >
              <Table
                size="small"
                pagination={false}
                rowKey="channel"
                dataSource={Object.entries(analysis.retrieval_trace_analysis.channels).map(
                  ([channel, s]) => ({ channel, ...s })
                )}
                columns={[
                  { title: `通道`, dataIndex: 'channel' },
                  { title: '样本', dataIndex: 'samples' },
                  {
                    title: `hit@${analysis.retrieval_trace_analysis.top_k}`,
                    dataIndex: 'hit_at_k',
                    render: (v: number | null) => (v == null ? '-' : `${(v * 100).toFixed(1)}%`),
                  },
                  {
                    title: 'recall',
                    dataIndex: 'recall',
                    render: (v: number | null) => (v == null ? '-' : v.toFixed(3)),
                  },
                  { title: 'gold 首个名次均值', dataIndex: 'mean_first_rank', render: (v: number | null) => v ?? '-' },
                  {
                    title: '',
                    dataIndex: 'channel',
                    key: 'best',
                    render: (c: string) =>
                      c === analysis.retrieval_trace_analysis?.best_channel ? <Tag color="blue">最好的一路</Tag> : null,
                  },
                ]}
              />
              <Space wrap size={4} style={{ marginTop: 12 }}>
                <span>漏召断在哪一步（点击筛出这些样本）：</span>
                {Object.entries(analysis.retrieval_trace_analysis.step_counts)
                  .filter(([, n]) => n > 0)
                  .map(([k, n]) => {
                    const label = RETRIEVAL_STEP_LABELS[k] || { text: k, color: 'default', hint: '' }
                    return (
                      <Tooltip key={k} title={label.hint}>
                        <Tag
                          color={label.color}
                          style={{ cursor: 'pointer' }}
                          onClick={() => {
                            setBadcaseStep(k)
                            setResultPage(1)
                            fetchResults(1, resultPageSize)
                          }}
                        >
                          {label.text} {n}
                        </Tag>
                      </Tooltip>
                    )
                  })}
                {badcaseStep && (
                  <Tag
                    style={{ cursor: 'pointer' }}
                    onClick={() => {
                      setBadcaseStep('')
                      setResultPage(1)
                      fetchResults(1, resultPageSize)
                    }}
                  >
                    清除筛选（{badcaseStep}）
                  </Tag>
                )}
              </Space>
              {analysis.retrieval_trace_analysis.coverage.total >
                analysis.retrieval_trace_analysis.coverage.with_channels && (
                <div style={{ color: '#888', marginTop: 8 }}>
                  有 {analysis.retrieval_trace_analysis.coverage.total - analysis.retrieval_trace_analysis.coverage.with_channels} 条没有通道轨迹，
                  这部分只能判到「漏召」，判不出断在索引还是融合。
                </div>
              )}
            </Card>
          )}
          <Card title="调参建议">
            <ol style={{ margin: 0, paddingLeft: 20 }}>
              {analysis.recommendations.map((r, i) => <li key={i}>{r}</li>)}
            </ol>
          </Card>
        </>
      ) : (
        <Card>暂无分析结果（评估完成后自动加载）</Card>
      ),
    },
    {
      key: 'results',
      label: '详细结果',
      children: (
        <>
          <Space style={{ marginBottom: 12 }} wrap>
            <span>只看 badcase：</span>
            <Select
              size="small"
              style={{ width: 200 }}
              placeholder="选择指标"
              allowClear
              value={badcaseMetric || undefined}
              options={(evaluation?.metrics || []).map(m => ({ label: m, value: m }))}
              onChange={(v?: string) => {
                setBadcaseMetric(v || '')
                setResultPage(1)
                fetchResults(1, resultPageSize)
              }}
            />
            <InputNumber
              size="small"
              style={{ width: 110 }}
              min={0}
              max={1}
              step={0.05}
              placeholder="分数上限"
              value={badcaseMax ?? undefined}
              disabled={!badcaseMetric}
              onChange={(v) => {
                setBadcaseMax(typeof v === 'number' ? v : null)
                setResultPage(1)
                fetchResults(1, resultPageSize)
              }}
            />
            <Tooltip title="不选指标时展示全部样本；选中指标并给出分数上限后，后端按该阈值筛选，total 与翻页同步收窄">
              <span style={{ color: '#888' }}>低分阈值默认 0.6，与根因分析口径一致</span>
            </Tooltip>
            <span>按环节：</span>
            <Select
              size="small"
              style={{ width: 150 }}
              placeholder="归因分桶"
              allowClear
              value={badcaseAttribution || undefined}
              options={Object.keys(ATTRIBUTION_LABELS).map(k => ({ label: ATTRIBUTION_LABELS[k].text, value: k }))}
              onChange={(v?: string) => {
                setBadcaseAttribution(v || '')
                setResultPage(1)
              }}
            />
          </Space>
          <Table
            dataSource={results}
            columns={metricsColumns}
            rowKey="id"
            loading={loading}
            expandable={{
              // 展开行给出检索轨迹与明细：gold / retrieval / contexts / details
              expandedRowRender: (record: EvalResult) => (
                <div style={{ fontSize: 12, lineHeight: 1.8 }}>
                  <div><b>RAG 答案：</b>{record.answer || '-'}</div>
                  <div><b>gold 分片：</b>{(record.target_chunk_ids || []).join(', ') || '-'}</div>
                  <div><b>命中分片：</b>{(record.retrieval_ids || []).join(', ') || '-'}</div>
                  <div><b>上下文档数：</b>{record.contexts_count ?? '-'}</div>
                  {record.details?.context_budget && (
                    // 证据被预算截断时必须说明，否则低分读起来像模型质量问题
                    <div style={{ color: '#d46b08' }}>
                      <b>上下文已按预算截断：</b>
                      {`原 ${record.details.context_budget.context_chunks_original} 段 / ${record.details.context_budget.context_chars_original} 字符 → 使用 ${record.details.context_budget.context_chunks_used} 段 / ${record.details.context_budget.context_chars_used} 字符`}
                    </div>
                  )}
                </div>
              ),
            }}
            pagination={{
              current: resultPage,
              pageSize: resultPageSize,
              total,
              showSizeChanger: true,
            }}
            onChange={(pag) => {
              // 服务端分页：翻页时按 skip/limit 重新拉取
              const p = pag.current || 1
              const s = pag.pageSize || 50
              setResultPage(p)
              setResultPageSize(s)
              fetchResults(p, s)
            }}
            // 用具体数值而不是 'max-content'：max-content 会按内容自然宽度撑开表格，
            // 长问题/参考答案把各列的 ellipsis 顶掉，整张表横向拉出屏幕
            scroll={{ x: metricsTableWidth }}
          />
        </>
      ),
    },
  ]

  return (
    <Card
      title={evaluation?.name || '评估详情'}
      extra={
        <Space>
          {evaluation?.status === 'running' && (
            <Popconfirm
              title="取消该评估任务"
              description="评估在当前这条样本跑完后停止，并把状态落成已取消。"
              onConfirm={() => handleCancel(false)}
              disabled={evaluation?.cancel_requested}
            >
              <Button
                danger
                icon={<StopOutlined />}
                loading={cancelling}
                disabled={evaluation?.cancel_requested}
              >
                {evaluation?.cancel_requested ? '取消中…' : '取消'}
              </Button>
            </Popconfirm>
          )}
          {/* worker 没领取（broker 抖动后 "Couldn't ack"）时取消标志没人读，
              状态会永久停在 running，而重试只收 failed/cancelled → 必须给库侧出口 */}
          {evaluation?.status === 'running' && evaluation?.cancel_requested && (
            <Popconfirm
              title="强制取消"
              description="worker 不在运行时取消标志没人读，评估会永远停在 running 并挡死重试。确认后立即落库 cancelled。"
              onConfirm={() => handleCancel(true)}
            >
              <Button danger type="primary" icon={<StopOutlined />} loading={cancelling}>
                强制取消
              </Button>
            </Popconfirm>
          )}
          {(evaluation?.status === 'failed' || evaluation?.status === 'cancelled') && (
            <Button
              type="primary"
              icon={<ReloadOutlined />}
              loading={retrying}
              onClick={handleRetry}
            >
              重试
            </Button>
          )}
        </Space>
      }
    >
      <Descriptions bordered column={4} style={{ marginBottom: 16 }}>
        <Descriptions.Item label="状态">
          <Tag color={getStatusType(evaluation?.status || '')}>{evaluation?.status}</Tag>
        </Descriptions.Item>
        <Descriptions.Item label="数据集ID">{evaluation?.dataset_id}</Descriptions.Item>
        <Descriptions.Item label="RAG系统ID">{evaluation?.rag_system_id || '-'}</Descriptions.Item>
        <Descriptions.Item label="LLM模型ID">{evaluation?.llm_model_id}</Descriptions.Item>
        <Descriptions.Item label="调用批次ID">{evaluation?.invocation_batch_id || '-'}</Descriptions.Item>
        <Descriptions.Item label="复用调用结果">
          <Tag color={evaluation?.reuse_invocation ? 'green' : 'orange'}>
            {evaluation?.reuse_invocation ? '是' : '否'}
          </Tag>
        </Descriptions.Item>
        <Descriptions.Item label="批次大小">{evaluation?.batch_size}</Descriptions.Item>
        <Descriptions.Item label="评估指标">
          {evaluation?.metrics?.map(m => <Tag key={m}>{m}</Tag>)}
        </Descriptions.Item>
        <Descriptions.Item label="开始时间">
          {formatTime(evaluation?.started_at)}
        </Descriptions.Item>
        <Descriptions.Item label="完成时间">
          {formatTime(evaluation?.completed_at)}
        </Descriptions.Item>
      </Descriptions>

      {evaluation?.status === 'completed' ? (
        <Tabs items={tabItems} />
      ) : (
        <Alert
          type={evaluation?.status === 'failed' ? 'error' : 'info'}
          showIcon
          message={NON_COMPLETED_HINT[evaluation?.status || ''] || '该评估尚未完成'}
          // 失败原因后端一直存着（/status 接口有返回），只是详情响应里没带出来，
          // 之前这里整块空白，用户点进失败任务却看不到任何失败原因
          description={
            evaluation?.status === 'failed'
              ? (evaluation.error || '评估失败，但没有记录失败原因，请到后端日志查看')
              : undefined
          }
        />
      )}

      <Modal
        title="重试评估任务"
        open={retryModalVisible}
        onCancel={() => setRetryModalVisible(false)}
        onOk={confirmRetry}
        confirmLoading={retrying}
      >
        <div style={{ marginBottom: 16 }}>
          <p>请选择重试时的调用结果处理方式：</p>
          <Space>
            <span>复用存量调用结果：</span>
            <Switch checked={reuseInvocation} onChange={setReuseInvocation} />
          </Space>
          <p style={{ marginTop: 8, color: '#666' }}>
            {reuseInvocation
              ? '开启后将使用已有的调用结果进行评估，仅重新计算指标得分。'
              : '关闭后将重新调用RAG系统获取新的答案和上下文，然后再进行评估。'}
          </p>
        </div>
      </Modal>
    </Card>
  )
}

export default EvaluationDetail