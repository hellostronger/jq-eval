import React, { useEffect, useState } from 'react'
import { Card, Table, Tag, Tabs, Row, Col, Statistic, Button, Space, message, Alert } from 'antd'
import { useSearchParams, useNavigate } from 'react-router-dom'
import { ArrowLeftOutlined } from '@ant-design/icons'
import ReactECharts from 'echarts-for-react'
import { compareEvaluations } from '@/api'

interface EvalInfo {
  id: string
  name: string
  metrics: string[]
  summary: Record<string, any>
  rag_system_name?: string | null
  attribution?: {
    total: number
    counts: Record<string, number>
    ratios: Record<string, number>
  }
}

interface ComparisonItem {
  qa_record_id: string
  question: string
  ground_truth?: string
  scores: Record<string, Record<string, { score: number; error?: string }>>
  attribution?: Record<string, string>
}

// 与后端 ATTRIBUTION_BUCKETS、EvaluationDetail 里的同一张表保持一致
const ATTRIBUTION_LABELS: Record<string, { text: string; color: string }> = {
  call_failed: { text: '调用失败', color: 'volcano' },
  retrieval_miss: { text: '检索漏召', color: 'red' },
  retrieved_but_answer_weak: { text: '召回了没答好', color: 'orange' },
  retrieved_ok: { text: '链路正常', color: 'green' },
  no_retrieval_trace: { text: '无检索轨迹', color: 'default' },
  no_gold: { text: '缺 gold 分片', color: 'default' },
}

const attributionTag = (key?: string) => {
  if (!key) return <Tag color="default">无</Tag>
  const label = ATTRIBUTION_LABELS[key] || { text: key, color: 'default' }
  return <Tag color={label.color}>{label.text}</Tag>
}

interface CompareResult {
  evaluations: EvalInfo[]
  comparison: ComparisonItem[]
  summary: Record<string, Record<string, any>>
}

const EvaluationCompare: React.FC = () => {
  const [searchParams] = useSearchParams()
  const navigate = useNavigate()
  const [data, setData] = useState<CompareResult | null>(null)
  const [loading, setLoading] = useState(false)

  const ids = searchParams.get('ids')?.split(',').filter(Boolean) || []

  const fetchCompareData = async () => {
    if (ids.length < 2) {
      message.error('至少需要选择2个评估任务进行对比')
      return
    }
    setLoading(true)
    try {
      const result = await compareEvaluations(ids)
      setData(result)
    } catch (e) {
      // 错误已在拦截器处理
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchCompareData()
  }, [ids.join(',')])

  // 获取所有评估名称
  const evalNames = data?.evaluations.map(e => e.name) || []

  // 获取所有指标
  const allMetrics = data?.evaluations.flatMap(e => e.metrics) || []
  const uniqueMetrics = [...new Set(allMetrics)]

  // 表格总宽 = 问题 200 + 参考答案 150 + 每个评估（归因 120 + 指标列 80 × n）
  const compareTableWidth = 200 + 150 + evalNames.length * (120 + uniqueMetrics.length * 80)

  // 构建对比表格列
  const columns = [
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
    ...evalNames.map(name => ({
      title: name,
      key: name,
      children: [
        // 分数之外先给一环结论：跨系统对比要看的是"同一道题各自断在哪"
        {
          title: '归因',
          key: `${name}-attribution`,
          width: 120,
          render: (record: ComparisonItem) => attributionTag(record.attribution?.[name]),
        },
        ...uniqueMetrics.map(metric => ({
          title: metric,
          key: `${name}-${metric}`,
          width: 80,
          render: (record: ComparisonItem) => {
            const scoreData = record.scores?.[name]?.[metric]
            if (!scoreData) return <Tag color="default">无</Tag>
            if (scoreData.error) return <Tag color="error">错误</Tag>
            const score = scoreData.score
            // 根据分数高低显示颜色
            const color = score >= 0.8 ? '#52c41a' : score >= 0.6 ? '#1890ff' : score >= 0.4 ? '#faad14' : '#ff4d4f'
            return <span style={{ color }}>{typeof score === 'number' ? score.toFixed(4) : score}</span>
          },
        })),
      ],
    })),
  ]

  // 汇总里没有的指标 = 没算出来（可能全样本失败，也可能没配）。
  // 不能用 `?? 0`：那会让"没算"和"得了 0 分"在图上一模一样，
  // 等于凭空造一个从没测过的测量值出来。null 让 ECharts 留空档。
  const missingMetrics = evalNames.flatMap(name =>
    uniqueMetrics
      .filter(metric => data?.summary?.[name]?.metrics?.[metric] === undefined)
      .map(metric => `${name} / ${metric}`)
  )
  const meanOf = (name: string, metric: string): number | null =>
    data?.summary?.[name]?.metrics?.[metric]?.mean ?? null

  // 构建汇总对比图表
  const barOption = {
    tooltip: { trigger: 'axis' },
    legend: { data: evalNames },
    xAxis: {
      type: 'category',
      data: uniqueMetrics,
    },
    yAxis: { type: 'value', max: 1 },
    series: evalNames.map(name => ({
      name,
      type: 'bar',
      data: uniqueMetrics.map(metric => meanOf(name, metric)),
    })),
  }

  // 构建雷达图
  const radarOption = {
    tooltip: {},
    legend: { data: evalNames },
    radar: {
      indicator: uniqueMetrics.map(m => ({ name: m, max: 1 })),
    },
    series: [{
      type: 'radar',
      data: evalNames.map(name => ({
        name,
        value: uniqueMetrics.map(metric => meanOf(name, metric)),
      })),
    }],
  }

  const tabItems = [
    {
      key: 'summary',
      label: '汇总对比',
      children: (
        <>
          <Row gutter={16}>
            {data?.evaluations.map(evalInfo => (
              <Col span={Math.floor(24 / data.evaluations.length)} key={evalInfo.id}>
                <Card>
                  <Statistic
                    title={`${evalInfo.name} 综合得分`}
                    value={evalInfo.summary?.overall_score || 0}
                    precision={4}
                    suffix="/ 1.0"
                  />
                </Card>
              </Col>
            ))}
          </Row>
          <Row gutter={16} style={{ marginTop: 16 }}>
            {data?.evaluations.map(evalInfo => {
              const buckets = Object.entries(evalInfo.attribution?.counts || {}).filter(([, n]) => n > 0)
              return (
                <Col span={Math.floor(24 / data.evaluations.length)} key={`${evalInfo.id}-attr`}>
                  <Card
                    size="small"
                    title={`逐环归因${evalInfo.rag_system_name ? `（${evalInfo.rag_system_name}）` : ''}`}
                  >
                    {buckets.length === 0 ? (
                      <span style={{ color: '#888' }}>无结果</span>
                    ) : (
                      <Space wrap size={4}>
                        {buckets.map(([k, n]) => (
                          <span key={k} title={`${((n / (evalInfo.attribution?.total || 1)) * 100).toFixed(1)}%`}>
                            {attributionTag(k)} {n}
                          </span>
                        ))}
                      </Space>
                    )}
                  </Card>
                </Col>
              )
            })}
          </Row>
          <Row gutter={16} style={{ marginTop: 16 }}>
            <Col span={12}>
              <Card title="指标均值对比（柱状图）">
                <ReactECharts option={barOption} style={{ height: 300 }} />
              </Card>
            </Col>
            <Col span={12}>
              <Card title="指标均值对比（雷达图）">
                <ReactECharts option={radarOption} style={{ height: 300 }} />
              </Card>
            </Col>
          </Row>
          {missingMetrics.length > 0 && (
            <Alert
              type="warning"
              showIcon
              style={{ marginTop: 16 }}
              message="部分指标没有可比数据"
              description={
                <div>
                  下列指标在对应评估里没有有效分数，图中已留空（不是 0 分）：
                  {missingMetrics.join('、')}
                </div>
              }
            />
          )}
        </>
      ),
    },
    {
      key: 'detail',
      label: '详细对比',
      children: (
        <Table
          dataSource={data?.comparison || []}
          columns={columns}
          rowKey="qa_record_id"
          loading={loading}
          // 用具体数值而不是 'max-content'：max-content 会让表格按内容自然宽度
          // 撑开，长问题/参考答案把各列的 ellipsis 顶掉，整张表横向拉出屏幕
          scroll={{ x: compareTableWidth }}
          bordered
        />
      ),
    },
  ]

  return (
    <Card
      title="评估结果对比"
      extra={
        <Space>
          <Button icon={<ArrowLeftOutlined />} onClick={() => navigate('/evaluations')}>
            返回评估列表
          </Button>
        </Space>
      }
    >
      {data && (
        <>
          <Card size="small" style={{ marginBottom: 16 }}>
            <Space>
              <span>对比评估任务：</span>
              {data.evaluations.map(e => (
                <Tag key={e.id} color="blue">
                  {e.name}{e.rag_system_name ? ` · ${e.rag_system_name}` : ''}
                </Tag>
              ))}
            </Space>
          </Card>
          <Tabs items={tabItems} />
        </>
      )}
    </Card>
  )
}

export default EvaluationCompare