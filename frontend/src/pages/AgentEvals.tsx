import React, { useEffect, useState } from 'react'
import {
  Button,
  Card,
  Form,
  Input,
  InputNumber,
  Modal,
  Progress,
  Select,
  Space,
  Switch,
  Table,
  Tag,
  message,
} from 'antd'
import { PlusOutlined, PlayCircleOutlined, StopOutlined } from '@ant-design/icons'
import { useNavigate } from 'react-router-dom'
import { getModels } from '@/api'
import { formatTime } from '@/utils/format'
import { usePollingWhenRunning } from '@/hooks/usePollingWhenRunning'
import {
  cancelAgentEvalRun,
  createAgentEvalRun,
  listAgentEvalRuns,
  listAgentEvalSuites,
  startAgentEvalRun,
} from '@/api/agentEvals'
import type { AgentEvalRun, AgentEvalSuite } from '@/types/agentEval'
import type { ModelConfig } from '@/types'

const STATUS_COLOR: Record<string, string> = {
  pending: 'default',
  running: 'processing',
  completed: 'success',
  failed: 'error',
  cancelled: 'warning',
}

const STATUS_LABEL: Record<string, string> = {
  pending: '待执行',
  running: '运行中',
  completed: '已完成',
  failed: '失败',
  cancelled: '已取消',
}

const percent = (v?: number) => (v === undefined || v === null ? '-' : `${(v * 100).toFixed(1)}%`)

const AgentEvals: React.FC = () => {
  const navigate = useNavigate()
  const [runs, setRuns] = useState<AgentEvalRun[]>([])
  const [suites, setSuites] = useState<AgentEvalSuite[]>([])
  const [models, setModels] = useState<ModelConfig[]>([])
  const [loading, setLoading] = useState(false)
  const [modalVisible, setModalVisible] = useState(false)
  const [saving, setSaving] = useState(false)
  const [form] = Form.useForm()

  const fetchData = async () => {
    setLoading(true)
    try {
      const [runData, suiteData, modelData] = await Promise.all([
        listAgentEvalRuns().catch(() => []),
        listAgentEvalSuites().catch(() => ({ suites: [], tools: [] })),
        getModels('llm').catch(() => []),
      ])
      setRuns(runData)
      setSuites(suiteData.suites)
      setModels(modelData)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchData()
  }, [])

  usePollingWhenRunning(
    runs.some((r) => r.status === 'running' || r.status === 'pending'),
    fetchData,
    5000,
  )

  const handleCreate = async () => {
    const values = await form.validateFields()
    setSaving(true)
    try {
      const run = await createAgentEvalRun({
        name: values.name,
        suite: values.suite,
        model_id: values.model_id,
        config: {
          max_steps: values.max_steps,
          repeats: values.repeats,
          task_limit: values.task_limit || undefined,
          attribution: values.attribution,
          temperature: 0,
        },
        sync_tasks: true,
        start: values.start,
      })
      message.success(values.start ? '已创建并开始执行' : '已创建')
      setModalVisible(false)
      form.resetFields()
      await fetchData()
      if (!values.start) {
        navigate(`/agent-evals/${run.id}`)
      }
    } finally {
      setSaving(false)
    }
  }

  const handleStart = async (run: AgentEvalRun) => {
    await startAgentEvalRun(run.id)
    message.success('已派发执行')
    fetchData()
  }

  const handleCancel = async (run: AgentEvalRun) => {
    await cancelAgentEvalRun(run.id)
    message.success('已请求取消')
    fetchData()
  }

  const columns = [
    {
      title: '批次名称',
      dataIndex: 'name',
      key: 'name',
      render: (name: string, run: AgentEvalRun) => (
        <a onClick={() => navigate(`/agent-evals/${run.id}`)}>{name}</a>
      ),
    },
    { title: '任务集', dataIndex: 'suite', key: 'suite', width: 180 },
    {
      title: '被测对象',
      dataIndex: 'agent_label',
      key: 'agent_label',
      width: 160,
      render: (v: string, run: AgentEvalRun) => v || (run.agent_kind === 'external' ? '外部轨迹' : '-'),
    },
    {
      title: '状态',
      dataIndex: 'status',
      key: 'status',
      width: 110,
      render: (status: string) => (
        <Tag color={STATUS_COLOR[status] || 'default'}>{STATUS_LABEL[status] || status}</Tag>
      ),
    },
    {
      title: '进度',
      key: 'progress',
      width: 160,
      render: (_: unknown, run: AgentEvalRun) => (
        <Progress percent={run.progress || 0} size="small" status={run.status === 'failed' ? 'exception' : undefined} />
      ),
    },
    {
      title: '成功率',
      key: 'success_rate',
      width: 100,
      render: (_: unknown, run: AgentEvalRun) => percent(run.summary?.success_rate),
    },
    {
      title: 'pass@k',
      key: 'pass_at_k',
      width: 100,
      render: (_: unknown, run: AgentEvalRun) => percent(run.summary?.pass_at_k),
    },
    {
      title: '创建时间',
      dataIndex: 'created_at',
      key: 'created_at',
      width: 170,
      render: (v: string) => formatTime(v),
    },
    {
      title: '操作',
      key: 'action',
      width: 160,
      render: (_: unknown, run: AgentEvalRun) => (
        <Space>
          {run.status === 'pending' && run.model_id && (
            <Button size="small" icon={<PlayCircleOutlined />} onClick={() => handleStart(run)}>
              启动
            </Button>
          )}
          {(run.status === 'running' || run.status === 'pending') && (
            <Button size="small" icon={<StopOutlined />} onClick={() => handleCancel(run)}>
              取消
            </Button>
          )}
        </Space>
      ),
    },
  ]

  return (
    <Card
      title="Agent 评测批次"
      extra={
        <Button type="primary" icon={<PlusOutlined />} onClick={() => setModalVisible(true)}>
          新建评测
        </Button>
      }
    >
      <Table
        rowKey="id"
        loading={loading}
        dataSource={runs}
        columns={columns as any}
        pagination={{ pageSize: 20 }}
      />

      <Modal
        title="新建 Agent 评测"
        open={modalVisible}
        onCancel={() => setModalVisible(false)}
        onOk={handleCreate}
        confirmLoading={saving}
        okText="创建"
        width={560}
      >
        <Form
          form={form}
          layout="vertical"
          initialValues={{
            suite: 'agent_bench_zh_v1',
            max_steps: 10,
            repeats: 1,
            attribution: false,
            start: true,
          }}
        >
          <Form.Item name="name" label="批次名称" rules={[{ required: true, message: '请输入名称' }]}>
            <Input placeholder="如：M4 基线 v1" />
          </Form.Item>
          <Form.Item name="suite" label="任务集" rules={[{ required: true }]}>
            <Select
              options={suites.map((s) => ({
                value: s.suite,
                label: `${s.suite}（${s.task_count} 条 · ${s.domains.join('/')}）`,
              }))}
            />
          </Form.Item>
          <Form.Item name="model_id" label="被测模型" rules={[{ required: true, message: '请选择模型' }]}>
            <Select
              placeholder="选择 LLM"
              options={models.map((m) => ({ value: m.id, label: `${m.name}（${m.model_name}）` }))}
            />
          </Form.Item>
          <Space size="large">
            <Form.Item name="max_steps" label="最大步数">
              <InputNumber min={1} max={30} />
            </Form.Item>
            <Form.Item name="repeats" label="每任务采样次数 k">
              <InputNumber min={1} max={10} />
            </Form.Item>
            <Form.Item name="task_limit" label="只跑前 N 条（可选）">
              <InputNumber min={1} placeholder="全量" />
            </Form.Item>
          </Space>
          <Form.Item
            name="attribution"
            label="启用 LLM 失败归因（额外调用裁判模型）"
            valuePropName="checked"
          >
            <Switch />
          </Form.Item>
          <Form.Item name="start" label="创建后立即执行" valuePropName="checked">
            <Switch />
          </Form.Item>
        </Form>
      </Modal>
    </Card>
  )
}

export default AgentEvals
