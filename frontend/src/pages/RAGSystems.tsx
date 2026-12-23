import React, { useEffect, useState } from 'react'
import { Card, Table, Button, Tag, Modal, Form, Input, Select, Switch, message, Popconfirm, Spin, List } from 'antd'
import { PlusOutlined, MessageOutlined, SendOutlined, CloudUploadOutlined } from '@ant-design/icons'
import { formatDate } from '@/utils/format'
import { getRAGSystems, createRAGSystem, updateRAGSystem, deleteRAGSystem, testRAGSystem, queryRAGSystem, getLLMModels, getIngestTypes } from '@/api'
import type { IngestConnectorType } from '@/api'
import type { RAGSystem } from '@/types'
import ApiIngestModal from '@/components/ApiIngestModal'

const INGEST_TYPES = new Set([
  'ragflow', 'dify', 'fastgpt', 'coze', 'custom', 'generic',
  'pageindex', 'llm_wiki',
  // 开源 RAG / 知识库系统
  'anythingllm', 'open_webui', 'maxkb', 'lightrag', 'langchain_chatchat',
  'qanything', 'privategpt', 'docsgpt', 'r2r', 'khoj',
  'flowise', 'dbgpt', 'langflow',
  // 云平台
  'baidu_qianfan', 'aliyun_bailian', 'tencent_hunyuan', 'tencent_yuanqi',
  'volcengine_ark', 'xfyun_spark', 'openai_compatible',
])

interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
}

interface LLMModel {
  id: string
  name: string
  provider?: string
  model_name?: string
  endpoint?: string
  has_api_key: boolean
}

const RAGSystems: React.FC = () => {
  const [systems, setSystems] = useState<RAGSystem[]>([])
  const [loading, setLoading] = useState(false)
  const [modalVisible, setModalVisible] = useState(false)
  const [editingSystem, setEditingSystem] = useState<RAGSystem | null>(null)
  const [saving, setSaving] = useState(false)
  const [form] = Form.useForm()

  // LLM模型列表（用于直连LLM类型）
  const [llmModels, setLLMModels] = useState<LLMModel[]>([])
  const [selectedSystemType, setSelectedSystemType] = useState<string>('dify')
  // 后端 /ingest-types 是接入类型的单一数据源：新增开源连接器不需要再改前端常量
  const [connectorTypes, setConnectorTypes] = useState<IngestConnectorType[]>([])

  // 聊天状态
  const [chatModalVisible, setChatModalVisible] = useState(false)
  const [chattingSystem, setChattingSystem] = useState<RAGSystem | null>(null)
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([])
  const [chatInput, setChatInput] = useState('')
  const [chatLoading, setChatLoading] = useState(false)

  // API 全链路入库
  const [ingestOpen, setIngestOpen] = useState(false)
  const [ingestSystem, setIngestSystem] = useState<RAGSystem | null>(null)

  const fetchSystems = async () => {
    setLoading(true)
    try {
      const data = await getRAGSystems()
      setSystems(data)
    } finally {
      setLoading(false)
    }
  }

  const fetchLLMModels = async () => {
    try {
      const data = await getLLMModels()
      setLLMModels(data)
    } catch (e) {
      // 错误已在拦截器处理
    }
  }

  useEffect(() => {
    fetchSystems()
    getIngestTypes()
      .then(setConnectorTypes)
      .catch(() => {
        // 接口失败时保留内置静态选项，不影响原有系统的新增/编辑
      })
  }, [])

  const showCreateDialog = () => {
    setEditingSystem(null)
    form.resetFields()
    form.setFieldsValue({
      system_type: 'dify',
      is_active: true,
    })
    setSelectedSystemType('dify')
    fetchLLMModels()
    setModalVisible(true)
  }

  const editSystem = (system: RAGSystem) => {
    setEditingSystem(system)
    // 从 connection_config 中提取字段
    const config = system.connection_config || {}
    setSelectedSystemType(system.system_type)
    fetchLLMModels()
    form.setFieldsValue({
      name: system.name,
      display_name: config.display_name || system.name,
      system_type: system.system_type,
      api_endpoint: config.api_endpoint || '',
      api_key: config.api_key || '',
      dataset_api_key: config.dataset_api_key || '',
      chat_id: config.chat_id || '',
      bot_id: config.bot_id || '',
      dataset_id: config.dataset_id || '',
      space_id: config.space_id || '',
      app_id: config.app_id || '',
      application_id: config.application_id || '',
      chatflow_id: config.chatflow_id || '',
      flow_id: config.flow_id || '',
      user_id: config.user_id || '',
      model: config.model || '',
      pipeline_ids: Array.isArray(config.pipeline_ids) ? config.pipeline_ids.join(',') : (config.pipeline_ids || ''),
      ingest_profile: config.ingest_profile ? JSON.stringify(config.ingest_profile, null, 2) : '',
      llm_model_id: config.llm_model_id || '',
      // jq-memory 记忆网关字段（scope / top_k / budget_tokens）
      ...(config.scope ? { scope: config.scope } : {}),
      ...(config.top_k ? { top_k: config.top_k } : {}),
      ...(config.budget_tokens ? { budget_tokens: config.budget_tokens } : {}),
      model_name: config.model_name || '',
      provider: config.provider || 'openai',
      is_active: config.is_active ?? true,
      // 思考型模型的单次生成可能远超默认 300s，编辑时必须回填，
      // 否则 saveSystem 重建 connection_config 会把它悄悄丢掉
      ...(config.llm_timeout ? { llm_timeout: config.llm_timeout } : {}),
    })
    setModalVisible(true)
  }

  const saveSystem = async () => {
    try {
      const values = await form.validateFields()
      setSaving(true)

      // 构建connection_config
      let connectionConfig: Record<string, any> = {}

      if (values.system_type === 'direct_llm') {
        // 直连LLM类型 - 从选中的LLM模型获取配置
        const selectedModel = llmModels.find(m => m.id === values.llm_model_id)
        if (selectedModel) {
          connectionConfig = {
            api_endpoint: selectedModel.endpoint,
            api_key: selectedModel.has_api_key ? 'use_model_config' : '', // 标记使用模型配置的key
            model_name: selectedModel.model_name || selectedModel.name,
            provider: selectedModel.provider || 'openai',
            llm_model_id: selectedModel.id,
            display_name: values.display_name,
            is_active: values.is_active,
            temperature: values.temperature ?? 0.7,
            max_tokens: values.max_tokens ?? 2048,
            // 仅在填写时写入，避免把 null/undefined 存进 JSON 配置
            ...(values.llm_timeout ? { llm_timeout: Number(values.llm_timeout) } : {}),
          }
        }
      } else {
        // 其他系统类型：保留各家的可选连接字段（知识库 key / bot / space / profile）
        let ingestProfile: Record<string, any> | undefined
        if (values.ingest_profile) {
          try {
            ingestProfile = JSON.parse(values.ingest_profile)
          } catch {
            message.error('ingest_profile 不是合法 JSON')
            return
          }
        }
        const pipelineIds = typeof values.pipeline_ids === 'string'
          ? values.pipeline_ids.split(',').map((item: string) => item.trim()).filter(Boolean)
          : values.pipeline_ids

        connectionConfig = {
          api_endpoint: values.api_endpoint,
          api_key: values.api_key,
          display_name: values.display_name,
          is_active: values.is_active,
          ...(values.dataset_api_key ? { dataset_api_key: values.dataset_api_key } : {}),
          ...(values.chat_id ? { chat_id: values.chat_id } : {}),
          ...(values.bot_id ? { bot_id: values.bot_id } : {}),
          ...(values.dataset_id ? { dataset_id: values.dataset_id } : {}),
          ...(values.space_id ? { space_id: values.space_id } : {}),
          ...(values.app_id ? { app_id: values.app_id } : {}),
          ...(values.application_id ? { application_id: values.application_id } : {}),
          ...(values.chatflow_id ? { chatflow_id: values.chatflow_id } : {}),
          ...(values.flow_id ? { flow_id: values.flow_id } : {}),
          ...(values.user_id ? { user_id: values.user_id } : {}),
          ...(values.model ? { model: values.model } : {}),
          ...(pipelineIds && pipelineIds.length ? { pipeline_ids: pipelineIds } : {}),
          ...(ingestProfile ? { ingest_profile: ingestProfile } : {}),
          ...(values.llm_timeout ? { llm_timeout: Number(values.llm_timeout) } : {}),
          // jq-memory 记忆网关：答题 LLM 复用 jq-eval 的 Model 配置（只存 id，不存明文 Key）
          ...(values.system_type === 'jq_memory'
            ? {
                ...(values.llm_model_id ? { llm_model_id: values.llm_model_id } : {}),
                ...(values.scope ? { scope: values.scope } : {}),
                ...(values.top_k ? { top_k: Number(values.top_k) } : {}),
                ...(values.budget_tokens ? { budget_tokens: Number(values.budget_tokens) } : {}),
                ...(values.temperature !== undefined && values.temperature !== '' ? { temperature: Number(values.temperature) } : {}),
                ...(values.max_tokens ? { max_tokens: Number(values.max_tokens) } : {}),
              }
            : {}),
        }
      }

      // 转换数据格式以匹配后端API
      const payload = {
        name: values.name,
        system_type: values.system_type,
        description: values.display_name,
        connection_config: connectionConfig,
        llm_config: {},
        retrieval_config: {},
      }
      if (editingSystem) {
        await updateRAGSystem(editingSystem.id, payload)
        message.success('更新成功')
      } else {
        await createRAGSystem(payload)
        message.success('创建成功')
      }
      setModalVisible(false)
      fetchSystems()
    } finally {
      setSaving(false)
    }
  }

  const handleTestSystem = async (system: RAGSystem) => {
    try {
      await testRAGSystem(system.id)
      message.success('连接测试成功')
    } catch (e) {
      // 错误已在拦截器处理
    }
  }

  const handleDeleteSystem = async (system: RAGSystem) => {
    try {
      await deleteRAGSystem(system.id)
      message.success('删除成功')
      fetchSystems()
    } catch (e) {
      // 错误已在拦截器处理
    }
  }

  // 打开聊天窗口
  const openChat = (system: RAGSystem) => {
    setChattingSystem(system)
    setChatMessages([])
    setChatInput('')
    setChatModalVisible(true)
  }

  // 发送聊天消息
  const sendChatMessage = async () => {
    if (!chatInput.trim() || !chattingSystem) return

    const userMessage = chatInput.trim()
    setChatMessages(prev => [...prev, { role: 'user', content: userMessage }])
    setChatInput('')
    setChatLoading(true)

    try {
      const res = await queryRAGSystem(chattingSystem.id, userMessage)
      // 查询失败时后端照样返回 200，失败原因在 success/error 里。
      // 不看这两个字段，所有失败（连不上、鉴权错、上游超时）都会显示成
      // 一句「无响应」，跟"模型真的没说话"完全分不开，也无从排查。
      if (res.success === false) {
        setChatMessages(prev => [...prev, {
          role: 'assistant',
          content: `查询失败：${res.error || '未知原因'}（请检查该系统的 API 地址、密钥与网络连通性）`
        }])
      } else {
        const assistantContent = res.answer || res.response || res.content
        setChatMessages(prev => [...prev, {
          role: 'assistant',
          content: assistantContent || 'RAG 系统返回了空响应（调用成功，但没有内容）'
        }])
      }
    } catch (e) {
      setChatMessages(prev => [...prev, { role: 'assistant', content: '查询失败，请检查连接配置' }])
    } finally {
      setChatLoading(false)
    }
  }

  const columns = [
    { title: '名称', dataIndex: 'name', key: 'name' },
    {
      title: '显示名称',
      key: 'display_name',
      render: (_: unknown, record: RAGSystem) => record.connection_config?.display_name || record.name,
    },
    {
      title: '类型',
      dataIndex: 'system_type',
      key: 'system_type',
      render: (type: string) => <Tag color="blue">{type.toUpperCase()}</Tag>,
    },
    {
      title: 'API地址',
      key: 'api_endpoint',
      render: (_: unknown, record: RAGSystem) => record.connection_config?.api_endpoint || '-',
    },
    {
      title: '状态',
      dataIndex: 'status',
      key: 'status',
      render: (v: string) => <Tag color={v === 'active' ? 'success' : 'default'}>{v === 'active' ? '启用' : '禁用'}</Tag>,
    },
    {
      title: '健康状态',
      dataIndex: 'health_status',
      key: 'health_status',
      render: (v?: string) => {
        if (!v) return <Tag color="default">未检查</Tag>
        return <Tag color={v === 'healthy' ? 'green' : 'red'}>{v}</Tag>
      },
    },
    {
      title: '创建时间',
      dataIndex: 'created_at',
      key: 'created_at',
      render: (date: string) => formatDate(date),
    },
    {
      title: '操作',
      key: 'action',
      render: (_: unknown, record: RAGSystem) => (
        <>
          {(INGEST_TYPES.has(record.system_type) || connectorTypes.some(t => t.system_type === record.system_type)) && (
            <Button
              type="link"
              size="small"
              icon={<CloudUploadOutlined />}
              onClick={() => { setIngestSystem(record); setIngestOpen(true) }}
            >
              API入库
            </Button>
          )}
          <Button type="link" size="small" icon={<MessageOutlined />} onClick={() => openChat(record)}>
            聊天
          </Button>
          <Button type="link" size="small" onClick={() => handleTestSystem(record)}>
            测试连接
          </Button>
          <Button type="link" size="small" onClick={() => editSystem(record)}>
            编辑
          </Button>
          <Popconfirm title="确定删除此RAG系统?" onConfirm={() => handleDeleteSystem(record)}>
            <Button type="link" size="small" danger>
              删除
            </Button>
          </Popconfirm>
        </>
      ),
    },
  ]

  const systemTypes = [
    { value: 'dify', label: 'Dify' },
    { value: 'ragflow', label: 'RAGFlow' },
    { value: 'fastgpt', label: 'FastGPT' },
    { value: 'coze', label: 'Coze / 扣子' },
    { value: 'pageindex', label: 'PageIndex（树索引，无向量）' },
    { value: 'llm_wiki', label: 'LLM Wiki（本地桌面版 API）' },
    { value: 'anythingllm', label: 'AnythingLLM' },
    { value: 'open_webui', label: 'Open WebUI' },
    { value: 'maxkb', label: 'MaxKB' },
    { value: 'lightrag', label: 'LightRAG' },
    { value: 'langchain_chatchat', label: 'Langchain-Chatchat' },
    { value: 'qanything', label: 'QAnything' },
    { value: 'privategpt', label: 'PrivateGPT' },
    { value: 'docsgpt', label: 'DocsGPT' },
    { value: 'r2r', label: 'R2R' },
    { value: 'khoj', label: 'Khoj' },
    { value: 'flowise', label: 'Flowise（已归档）' },
    { value: 'dbgpt', label: 'DB-GPT' },
    { value: 'langflow', label: 'Langflow（流程编排）' },
    { value: 'baidu_qianfan', label: '百度千帆 AppBuilder' },
    { value: 'aliyun_bailian', label: '阿里云百炼' },
    { value: 'tencent_hunyuan', label: '腾讯混元' },
    { value: 'tencent_yuanqi', label: '腾讯元器' },
    { value: 'volcengine_ark', label: '火山引擎方舟' },
    { value: 'xfyun_spark', label: '讯飞星火' },
    { value: 'openai_compatible', label: 'OpenAI 兼容 RAG' },
    { value: 'n8n', label: 'n8n' },
    { value: 'custom', label: '自定义' },
    { value: 'generic', label: '通用 HTTP（自定义 profile）' },
    { value: 'jq_memory', label: 'jq-memory 记忆网关（记忆评测）' },
    { value: 'direct_llm', label: '直连LLM' },
    // 后端接入清单里的新类型自动出现，避免新增连接器还要改前端
    ...connectorTypes.map(t => ({
      value: t.system_type,
      label: `${t.display_name}${t.archived ? '（已归档）' : ''}`,
    })),
  ].filter((item, index, arr) => arr.findIndex(x => x.value === item.value) === index)

  const providerOptions = [
    { value: 'openai', label: 'OpenAI' },
    { value: 'azure', label: 'Azure OpenAI' },
    { value: 'zhipuai', label: '智谱AI' },
    { value: 'baidu', label: '百度千帆' },
    { value: 'aliyun', label: '阿里云百炼' },
    { value: 'volcengine', label: '火山引擎' },
  ]

  return (
    <Card
      title="RAG系统"
      extra={
        <Button type="primary" icon={<PlusOutlined />} onClick={showCreateDialog}>
          新增系统
        </Button>
      }
    >
      <Table dataSource={systems} columns={columns} rowKey="id" loading={loading} />

      <Modal
        title={editingSystem ? '编辑RAG系统' : '新增RAG系统'}
        open={modalVisible}
        onCancel={() => setModalVisible(false)}
        onOk={saveSystem}
        confirmLoading={saving}
        width={600}
      >
        <Form form={form} labelCol={{ span: 6 }}>
          <Form.Item name="name" label="名称" rules={[{ required: true }]}>
            <Input placeholder="系统标识名称" disabled={editingSystem !== null} />
          </Form.Item>
          <Form.Item name="display_name" label="显示名称" rules={[{ required: true }]}>
            <Input placeholder="展示名称" />
          </Form.Item>
          <Form.Item name="system_type" label="系统类型" rules={[{ required: true }]}>
            <Select
              options={systemTypes}
              disabled={editingSystem !== null}
              onChange={(value) => {
                setSelectedSystemType(value)
                if (value === 'direct_llm') {
                  fetchLLMModels()
                }
                // 新形态系统给一个可直接改的默认地址，避免用户填错协议/端口
                const defaults: Record<string, string> = {
                  pageindex: 'https://api.pageindex.ai',
                  llm_wiki: 'http://127.0.0.1:19828',
                  anythingllm: 'http://localhost:3001',
                  open_webui: 'http://localhost:3000',
                  maxkb: 'http://localhost:8080',
                  lightrag: 'http://localhost:9621',
                  langchain_chatchat: 'http://localhost:7861',
                  qanything: 'http://localhost:8777',
                  privategpt: 'http://localhost:8001',
                  docsgpt: 'http://localhost:5001',
                  r2r: 'http://localhost:7272',
                  khoj: 'http://localhost:42110',
                  flowise: 'http://localhost:3000',
                  dbgpt: 'http://localhost:5670',
                  langflow: 'http://localhost:7860',
                  jq_memory: 'http://127.0.0.1:8787',
                }
                if (defaults[value] && !form.getFieldValue('api_endpoint')) {
                  form.setFieldValue('api_endpoint', defaults[value])
                }
              }}
            />
          </Form.Item>

          {/* 直连LLM类型的表单字段 */}
          {selectedSystemType === 'direct_llm' && (
            <>
              <Form.Item name="llm_model_id" label="LLM模型" rules={[{ required: true, message: '请选择LLM模型' }]}>
                <Select
                  placeholder="选择已配置的LLM模型"
                  options={llmModels.map(m => ({
                    value: m.id,
                    label: `${m.name} (${m.provider || 'openai'} - ${m.model_name || m.name})`,
                    disabled: !m.has_api_key
                  }))}
                />
              </Form.Item>
              <Form.Item name="provider" label="供应商">
                <Select options={providerOptions} placeholder="默认使用模型配置的供应商" />
              </Form.Item>
              <Form.Item name="temperature" label="Temperature">
                <Input type="number" placeholder="0.7" min={0} max={2} step={0.1} />
              </Form.Item>
              <Form.Item name="max_tokens" label="Max Tokens">
                <Input type="number" placeholder="2048" min={1} />
              </Form.Item>
              <Form.Item
                name="llm_timeout"
                label="请求超时（秒）"
                tooltip="思考型模型单次生成可能超过默认的 300 秒，此处可放宽。留空使用默认值。注意：若报错为「上游服务返回 504」，说明是网关自身超时，调大这里无效。"
              >
                <Input type="number" placeholder="300" min={1} />
              </Form.Item>
            </>
          )}

          {/* 其他系统类型的表单字段 */}
          {selectedSystemType !== 'direct_llm' && (
            <>
              <Form.Item name="api_endpoint" label="API地址" rules={[{ required: true }]}>
                <Input placeholder="API Endpoint URL（Dify 填到 /v1，RAGFlow 填到主机:端口，PageIndex 填 https://api.pageindex.ai，LLM Wiki 填 http://127.0.0.1:19828）" />
              </Form.Item>
              <Form.Item
                name="api_key"
                label={
                  selectedSystemType === 'coze'
                    ? 'Access Token'
                    : selectedSystemType === 'llm_wiki'
                      ? '本地 API Token'
                      : selectedSystemType === 'jq_memory'
                        ? 'Bearer Token'
                        : 'API Key'
                }
                rules={[{ required: true }]}
              >
                <Input.Password
                  placeholder={
                    selectedSystemType === 'coze'
                      ? 'pat_xxx'
                      : selectedSystemType === 'llm_wiki'
                        ? 'Settings → API + MCP 里生成的 token'
                        : selectedSystemType === 'jq_memory'
                          ? 'tok_xxx（由 jq-memory 的 auth 配置签发）'
                          : 'API Key'
                  }
                />
              </Form.Item>

              {(selectedSystemType === 'dify' || selectedSystemType === 'fastgpt' || selectedSystemType === 'maxkb') && (
                <Form.Item
                  name="dataset_api_key"
                  label="知识库 Key"
                  tooltip="Dify/FastGPT/MaxKB 的知识库维护与应用问答是两把 key；留空则复用上面的 API Key"
                >
                  <Input.Password placeholder="dataset-xxx / 知识库 API Key" />
                </Form.Item>
              )}

              {(selectedSystemType === 'ragflow' || selectedSystemType === 'fastgpt' || selectedSystemType === 'anythingllm' || selectedSystemType === 'open_webui') && (
                <Form.Item
                  name="chat_id"
                  label="会话 / 知识库 ID"
                  tooltip="RAGFlow 填会话 ID（可由入库任务自动创建）；FastGPT 填应用 chatId；AnythingLLM 填 workspace slug；Open WebUI 填 knowledge collection ID"
                >
                  <Input placeholder="可选；入库后也可回填" />
                </Form.Item>
              )}

              {selectedSystemType === 'coze' && (
                <>
                  <Form.Item name="bot_id" label="Bot ID" rules={[{ required: true }]}>
                    <Input placeholder="智能体 ID" />
                  </Form.Item>
                  <Form.Item name="dataset_id" label="知识库 ID" tooltip="Coze 无列库接口；可在此填写，或用入库弹窗新建">
                    <Input placeholder="dataset_id" />
                  </Form.Item>
                  <Form.Item name="space_id" label="Space ID" tooltip="新建知识库时必填">
                    <Input placeholder="空间 URL /w/{space_id}" />
                  </Form.Item>
                </>
              )}

              {['aliyun_bailian', 'tencent_yuanqi'].includes(selectedSystemType) && (
                <Form.Item name="app_id" label="应用 ID" rules={[{ required: true }]}>
                  <Input placeholder="百炼 APP_ID / 元器 assistant_id" />
                </Form.Item>
              )}

              {selectedSystemType === 'maxkb' && (
                <Form.Item name="application_id" label="应用 ID" rules={[{ required: true }]}>
                  <Input placeholder="MaxKB 应用 ID（用于问答）" />
                </Form.Item>
              )}

              {selectedSystemType === 'flowise' && (
                <Form.Item name="chatflow_id" label="Chatflow ID" rules={[{ required: true }]}>
                  <Input placeholder="Flowise 聊天流 ID" />
                </Form.Item>
              )}

              {selectedSystemType === 'langflow' && (
                <Form.Item name="flow_id" label="Flow ID" rules={[{ required: true }]}>
                  <Input placeholder="Langflow flow ID" />
                </Form.Item>
              )}

              {selectedSystemType === 'qanything' && (
                <Form.Item name="user_id" label="User ID" tooltip="QAnything 用 user_id + kb_id 隔离文档；留空默认 jq-eval">
                  <Input placeholder="jq-eval" />
                </Form.Item>
              )}

              {['baidu_qianfan', 'aliyun_bailian', 'tencent_hunyuan', 'volcengine_ark', 'xfyun_spark', 'openai_compatible', 'open_webui', 'privategpt', 'r2r', 'dbgpt', 'langchain_chatchat'].includes(selectedSystemType) && (
                <Form.Item
                  name="model"
                  label="模型 / Bot ID"
                  rules={selectedSystemType === 'open_webui' ? [{ required: true, message: 'Open WebUI 问答必须指定模型 ID' }] : undefined}
                >
                  <Input placeholder="例如 qwen-plus / doubao-xxx / qwen2.5:7b" />
                </Form.Item>
              )}

              {selectedSystemType === 'aliyun_bailian' && (
                <Form.Item name="pipeline_ids" label="知识库 ID" tooltip="多个用英文逗号分隔，作为 rag_options.pipeline_ids">
                  <Input placeholder="pipeline_id1,pipeline_id2" />
                </Form.Item>
              )}

              {selectedSystemType === 'generic' && (
                <Form.Item
                  name="ingest_profile"
                  label="接入 Profile"
                  tooltip="JSON 描述建库/上传/解析/分片/问答的请求与响应路径；结构见后端 api_ingest/generic.py"
                >
                  <Input.TextArea rows={6} placeholder='{"ask":{"method":"POST","path":"/v1/chat","body":{"question":"{{question}}"},"answer_path":"answer"}}' />
                </Form.Item>
              )}

              {selectedSystemType === 'jq_memory' && (
                <>
                  <Form.Item
                    name="llm_model_id"
                    label="答题 LLM"
                    rules={[{ required: true, message: '请选择答题 LLM 模型' }]}
                    tooltip="jq-memory 只负责召回，答案由这里选定的 LLM 依据召回记忆生成；评测时固定它才能隔离框架与模型能力"
                  >
                    <Select
                      placeholder="选择已配置的LLM模型"
                      options={llmModels.map(m => ({
                        value: m.id,
                        label: `${m.name} (${m.provider || 'openai'} - ${m.model_name || m.name})`,
                        disabled: !m.has_api_key
                      }))}
                    />
                  </Form.Item>
                  <Form.Item
                    name="scope"
                    label="默认 Scope"
                    tooltip="未在数据集/题目 metadata 中指定 memory_scope 时使用的写入与召回范围，如 project:locomo"
                  >
                    <Input placeholder="project:jq-memory" />
                  </Form.Item>
                  <Form.Item name="top_k" label="召回 Top-K" tooltip="单次 /v1/recall 最多返回的条目数，默认 12">
                    <Input type="number" placeholder="12" min={1} max={100} />
                  </Form.Item>
                  <Form.Item name="budget_tokens" label="注入预算（tokens）" tooltip="召回块注入答题 LLM 的 token 上限，默认 1600">
                    <Input type="number" placeholder="1600" min={100} />
                  </Form.Item>
                  <Form.Item name="temperature" label="Temperature" tooltip="答题 LLM 温度；记忆评测建议 0">
                    <Input type="number" placeholder="0" min={0} max={2} step={0.1} />
                  </Form.Item>
                  <Form.Item name="max_tokens" label="Max Tokens" tooltip="答题 LLM 单次生成上限，默认 1024">
                    <Input type="number" placeholder="1024" min={1} />
                  </Form.Item>
                </>
              )}

              <Form.Item
                name="llm_timeout"
                label="请求超时（秒）"
                tooltip="思考型模型单次生成可能超过默认的 300 秒；留空使用默认值。"
              >
                <Input type="number" placeholder="300" min={1} />
              </Form.Item>
            </>
          )}

          <Form.Item name="is_active" label="启用状态" valuePropName="checked">
            <Switch />
          </Form.Item>
        </Form>
      </Modal>

      {/* 聊天弹窗 */}
      <Modal
        title={`与 ${chattingSystem?.connection_config?.display_name || chattingSystem?.name} 聊天`}
        open={chatModalVisible}
        onCancel={() => setChatModalVisible(false)}
        footer={null}
        width={700}
      >
        <div style={{ height: 400, display: 'flex', flexDirection: 'column' }}>
          <div style={{ flex: 1, overflow: 'auto', marginBottom: 16 }}>
            {chatMessages.length === 0 && (
              <div style={{ textAlign: 'center', color: '#999', padding: 20 }}>
                输入问题开始对话
              </div>
            )}
            <List
              dataSource={chatMessages}
              renderItem={(msg) => (
                <List.Item style={{ border: 'none', padding: '8px 0' }}>
                  <div style={{
                    maxWidth: '80%',
                    padding: '8px 12px',
                    borderRadius: 8,
                    backgroundColor: msg.role === 'user' ? '#e6f7ff' : '#f5f5f5',
                    alignSelf: msg.role === 'user' ? 'flex-end' : 'flex-start',
                  }}>
                    <div style={{ fontSize: 12, color: '#666', marginBottom: 4 }}>
                      {msg.role === 'user' ? '你' : '系统'}
                    </div>
                    <div>{msg.content}</div>
                  </div>
                </List.Item>
              )}
            />
            {chatLoading && (
              <div style={{ textAlign: 'center', padding: 10 }}>
                <Spin size="small" />
              </div>
            )}
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <Input
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="输入问题..."
              onPressEnter={sendChatMessage}
              disabled={chatLoading}
            />
            <Button
              type="primary"
              icon={<SendOutlined />}
              onClick={sendChatMessage}
              loading={chatLoading}
            >
              发送
            </Button>
          </div>
        </div>
      </Modal>

      <ApiIngestModal
        system={ingestSystem}
        open={ingestOpen}
        onClose={() => setIngestOpen(false)}
        onCompleted={fetchSystems}
      />
    </Card>
  )
}

export default RAGSystems