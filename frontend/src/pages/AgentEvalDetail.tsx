import React, { useCallback, useEffect, useState } from 'react'
import { Button, Card, Col, Descriptions, Modal, Progress, Row, Space, Statistic, Table, Tag, message } from 'antd'
import { ArrowLeftOutlined, PlayCircleOutlined, ReloadOutlined, StopOutlined } from '@ant-design/icons'
import { useNavigate, useParams } from 'react-router-dom'
import { formatTime } from '@/utils/format'
import {
  cancelAgentEvalRun,
  getAgentEvalRun,
  getAgentTrajectory,
  listAgentTrajectories,
  startAgentEvalRun,
} from '@/api/agentEvals'
import type { AgentEvalRun, AgentStep, AgentTrajectory } from '@/types/agentEval'

const STATUS_COLOR: Record<string, string> = {
  pending: 'default',
  running: 'processing',
  completed: 'success',
  failed: 'error',
  cancelled: 'warning',
}

const STEP_LABEL: Record<string, { text: string; color: string }> = {
  thought: { text: '思考', color: 'blue' },
  tool_call: { text: '工具调用', color: 'purple' },
  tool_result: { text: '工具返回', color: 'green' },
  final: { text: '最终答复', color: 'gold' },
}

const FAILURE_LABEL: Record<string, string> = {
  model_reasoning: '模型推理',
  context_missing: '上下文缺失',
  tool_error: '工具错误',
  execution_env: '执行环境',
  timeout: '超时',
}

const pct = (v?: number) => (v === undefined || v === null ? '-' : `${(v * 100).toFixed(1)}%`)

const StepView: React.FC<{ step: AgentStep }> = ({ step }) => {
  const meta = STEP_LABEL[step.step_type] || { text: step.step_type, color: 'default' }
  return (
    <div style={{ marginBottom: 14, paddingLeft: 8, borderLeft: '2px solid #f0f0f0' }}>
      <Space>
        <Tag color={meta.color}>{meta.text}</Tag>
        <span style={{ color: '#999' }}>#{step.idx}</span>
        {step.tool_name && <code>{step.tool_name}</code>}
        {step.latency !== null && step.latency !== undefined && (
          <span style={{ color: '#999' }}>{step.latency}s</span>
        )}
      </Space>
      {step.tool_args && Object.keys(step.tool_args).length > 0 && (
        <pre style={{ margin: '6px 0', background: '#fafafa', padding: 8, fontSize: 12 }}>
          {JSON.stringify(step.tool_args, null, 2)}
        </pre>
      )}
      {step.content && <div style={{ marginTop: 6, whiteSpace: 'pre-wrap' }}>{step.content}</div>}
      {step.tool_result !== null && step.tool_result !== undefined && (
        <pre style={{ margin: '6px 0', background: '#f6ffed', padding: 8, fontSize: 12 }}>
          {typeof step.tool_result === 'string'
            ? step.tool_result
            : JSON.stringify(step.tool_result, null, 2)}
        </pre>
      )}
      {step.error && <div style={{ color: '#ff4d4f', marginTop: 4 }}>错误：{step.error}</div>}
    </div>
  )
}

const AgentEvalDetail: React.FC = () => {
  const { id } = useParams<{ id: string }>()
  const navigate = useNavigate()
  const [run, setRun] = useState<AgentEvalRun | null>(null)
  const [trajectories, setTrajectories] = useState<AgentTrajectory[]>([])
  const [loading, setLoading] = useState(false)
  const [detail, setDetail] = useState<AgentTrajectory | null>(null)
  const [detailVisible, setDetailVisible] = useState(false)

  const fetchData = useCallback(async () => {
    if (!id) return
    setLoading(true)
    try {
      const [runData, trajData] = await Promise.all([
        getAgentEvalRun(id),
        listAgentTrajectories(id, { limit: 200 }).catch(() => []),
      ])
      setRun(runData)
      setTrajectories(trajData)
    } finally {
      setLoading(false)
    }
  }, [id])

  useEffect(() => {
    fetchData()
  }, [fetchData])

  useEffect(() => {
    if (!run || run.status !== 'running') return
    const timer = setInterval(fetchData, 5000)
    return () => clearInterval(timer)
  }, [run, fetchData])

  const openDetail = async (trajectoryId: string) => {
    const data = await getAgentTrajectory(trajectoryId)
    setDetail(data)
    setDetailVisible(true)
  }

  if (!run) {
    return <Card loading={loading}>加载中…</Card>
  }

  const summary = run.summary
  const metricRows = Object.entries(summary?.metrics || {}).map(([name, m]) => ({
    name,
    mean: m.mean,
    min: m.min,
    max: m.max,
    count: m.count,
  }))

  const groupRows = (groups?: Record<string, { count: number; success_rate: number }>) =>
    Object.entries(groups || {}).map(([name, g]) => ({ name, ...g }))

  return (
    <Space direction="vertical" size="middle" style={{ width: '100%' }}>
      <Card
        title={
          <Space>
            <Button icon={<ArrowLeftOutlined />} onClick={() => navigate('/agent-evals')}>
              返回
            </Button>
            {run.name}
            <Tag color={STATUS_COLOR[run.status] || 'default'}>{run.status}</Tag>
          </Space>
        }
        extra={
          <Space>
            <Button icon={<ReloadOutlined />} onClick={fetchData}>
              刷新
            </Button>
            {run.status === 'pending' && run.model_id && (
              <Button
                type="primary"
                icon={<PlayCircleOutlined />}
                onClick={async () => {
                  await startAgentEvalRun(run.id)
                  message.success('已派发执行')
                  fetchData()
                }}
              >
                启动
              </Button>
            )}
            {(run.status === 'running' || run.status === 'pending') && (
              <Button
                icon={<StopOutlined />}
                onClick={async () => {
                  await cancelAgentEvalRun(run.id)
                  message.success('已请求取消')
                  fetchData()
                }}
              >
                取消
              </Button>
            )}
          </Space>
        }
      >
        <Progress percent={run.progress || 0} status={run.status === 'failed' ? 'exception' : undefined} />
        <Descriptions size="small" column={3} style={{ marginTop: 12 }}>
          <Descriptions.Item label="任务集">{run.suite}</Descriptions.Item>
          <Descriptions.Item label="被测对象">{run.agent_label || '-'}</Descriptions.Item>
          <Descriptions.Item label="任务数">
            {run.completed_tasks} / {run.total_tasks}
          </Descriptions.Item>
          <Descriptions.Item label="创建时间">{formatTime(run.created_at)}</Descriptions.Item>
          <Descriptions.Item label="完成时间">
            {run.completed_at ? formatTime(run.completed_at) : '-'}
          </Descriptions.Item>
          <Descriptions.Item label="配置">{JSON.stringify(run.config || {})}</Descriptions.Item>
        </Descriptions>
        {run.error && <div style={{ color: '#ff4d4f', marginTop: 8 }}>错误：{run.error}</div>}
      </Card>

      {summary && (
        <Card title="指标汇总">
          <Row gutter={16}>
            <Col span={4}>
              <Statistic title="任务成功率" value={pct(summary.success_rate)} />
            </Col>
            <Col span={4}>
              <Statistic title={`pass@${summary.repeats}`} value={pct(summary.pass_at_k)} />
            </Col>
            <Col span={4}>
              <Statistic title="pass^k（稳定性）" value={pct(summary.pass_all_k)} />
            </Col>
            <Col span={4}>
              <Statistic title="平均工具调用" value={summary.avg_tool_calls} />
            </Col>
            <Col span={4}>
              <Statistic title="平均 tokens" value={summary.avg_tokens} />
            </Col>
            <Col span={4}>
              <Statistic title="工具报错率" value={pct(summary.tool_error_rate)} />
            </Col>
          </Row>
          <Row gutter={16} style={{ marginTop: 16 }}>
            <Col span={12}>
              <Table
                size="small"
                pagination={false}
                rowKey="name"
                title={() => '失败归因分布'}
                dataSource={Object.entries(summary.failure_distribution || {}).map(([name, count]) => ({
                  name: FAILURE_LABEL[name] || name,
                  count,
                }))}
                columns={[
                  { title: '归因类别', dataIndex: 'name' },
                  { title: '轨迹数', dataIndex: 'count', width: 100 },
                ]}
              />
            </Col>
            <Col span={12}>
              <Table
                size="small"
                pagination={false}
                rowKey="name"
                title={() => '分域成功率'}
                dataSource={groupRows(summary.by_domain)}
                columns={[
                  { title: '领域', dataIndex: 'name' },
                  { title: '轨迹数', dataIndex: 'count', width: 90 },
                  {
                    title: '成功率',
                    dataIndex: 'success_rate',
                    width: 100,
                    render: (v: number) => pct(v),
                  },
                ]}
              />
            </Col>
          </Row>
          <Table
            size="small"
            style={{ marginTop: 16 }}
            pagination={false}
            rowKey="name"
            title={() => '逐指标统计'}
            dataSource={metricRows}
            columns={[
              { title: '指标', dataIndex: 'name' },
              { title: '均值', dataIndex: 'mean', width: 100, render: (v: number) => v?.toFixed?.(3) ?? v },
              { title: '最小', dataIndex: 'min', width: 100 },
              { title: '最大', dataIndex: 'max', width: 100 },
              { title: '样本数', dataIndex: 'count', width: 90 },
            ]}
          />
        </Card>
      )}

      <Card title="轨迹明细">
        <Table
          rowKey="id"
          size="small"
          loading={loading}
          dataSource={trajectories}
          pagination={{ pageSize: 20 }}
          columns={[
            { title: '任务', dataIndex: 'task_name', key: 'task_name' },
            { title: '#', dataIndex: 'repeat_index', key: 'repeat_index', width: 60 },
            {
              title: '结果',
              dataIndex: 'success',
              key: 'success',
              width: 90,
              render: (ok: boolean) => <Tag color={ok ? 'success' : 'error'}>{ok ? '成功' : '失败'}</Tag>,
            },
            { title: '步数', dataIndex: 'steps_count', key: 'steps_count', width: 80 },
            { title: '工具调用', dataIndex: 'tool_calls_count', key: 'tool_calls_count', width: 90 },
            { title: 'tokens', dataIndex: 'total_tokens', key: 'total_tokens', width: 100 },
            {
              title: '耗时',
              dataIndex: 'latency',
              key: 'latency',
              width: 90,
              render: (v: number) => (v ? `${v.toFixed(1)}s` : '-'),
            },
            {
              title: '失败归因',
              dataIndex: 'failure_category',
              key: 'failure_category',
              width: 120,
              render: (v: string) => (v ? <Tag color="volcano">{FAILURE_LABEL[v] || v}</Tag> : '-'),
            },
            {
              title: '操作',
              key: 'action',
              width: 100,
              render: (_: unknown, tr: AgentTrajectory) => (
                <a onClick={() => openDetail(tr.id)}>查看轨迹</a>
              ),
            },
          ]}
        />
      </Card>

      <Modal
        title={`轨迹详情 · ${detail?.task?.name || ''}`}
        open={detailVisible}
        onCancel={() => setDetailVisible(false)}
        footer={null}
        width={820}
      >
        {detail && (
          <>
            <Descriptions size="small" column={2} bordered style={{ marginBottom: 12 }}>
              <Descriptions.Item label="结果">
                <Tag color={detail.success ? 'success' : 'error'}>{detail.success ? '成功' : '失败'}</Tag>
              </Descriptions.Item>
              <Descriptions.Item label="失败归因">
                {detail.failure_category ? FAILURE_LABEL[detail.failure_category] || detail.failure_category : '-'}
              </Descriptions.Item>
              <Descriptions.Item label="工具序列" span={2}>
                <code>{(detail.details?.tool_sequence || []).join(' → ') || '（无）'}</code>
              </Descriptions.Item>
              <Descriptions.Item label="期望序列" span={2}>
                <code>{(detail.details?.expected_sequence || []).join(' → ') || '（无）'}</code>
              </Descriptions.Item>
              <Descriptions.Item label="任务指令" span={2}>
                {detail.task?.instruction}
              </Descriptions.Item>
              <Descriptions.Item label="验收明细" span={2}>
                <pre style={{ margin: 0, fontSize: 12 }}>
                  {JSON.stringify(detail.details?.check || [], null, 2)}
                </pre>
              </Descriptions.Item>
            </Descriptions>
            <div style={{ maxHeight: 460, overflowY: 'auto' }}>
              {(detail.steps || []).map((s) => (
                <StepView key={s.idx} step={s} />
              ))}
            </div>
          </>
        )}
      </Modal>
    </Space>
  )
}

export default AgentEvalDetail
