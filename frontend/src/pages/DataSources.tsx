import React, { useEffect, useState } from 'react'
import { Alert, Card, Table, Button, Tag, Modal, Form, Input, Select, message, Popconfirm } from 'antd'
import { PlusOutlined } from '@ant-design/icons'
import { formatDate } from '@/utils/format'
import { getDataSources, createDataSource, testDataSourceConnection, deleteDataSource } from '@/api'
import type { DataSource } from '@/types'

const DataSources: React.FC = () => {
  const [dataSources, setDataSources] = useState<DataSource[]>([])
  const [loading, setLoading] = useState(false)
  const [modalVisible, setModalVisible] = useState(false)
  const [saving, setSaving] = useState(false)
  const [form] = Form.useForm()

  const fetchDataSources = async () => {
    setLoading(true)
    try {
      const data = await getDataSources()
      setDataSources(data)
    } catch (e) {
      // 错误已在拦截器处理
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchDataSources()
  }, [])

  const showCreateDialog = () => {
    form.resetFields()
    form.setFieldsValue({
      system_type: 'dify',
    })
    setModalVisible(true)
  }

  const saveDataSource = async () => {
    try {
      const values = await form.validateFields()
      setSaving(true)
      await createDataSource(values)
      message.success('创建成功')
      setModalVisible(false)
      fetchDataSources()
    } catch (e) {
      if ((e as { errorFields?: unknown })?.errorFields) return
      // 错误已在拦截器处理
    } finally {
      setSaving(false)
    }
  }

  const handleTestConnection = async (dataSource: DataSource) => {
    try {
      await testDataSourceConnection(dataSource.id)
      message.success('连接测试成功')
    } catch (e) {
      // 错误已在拦截器处理
    }
  }

  const handleDeleteDataSource = async (dataSource: DataSource) => {
    try {
      await deleteDataSource(dataSource.id)
      message.success('删除成功')
      fetchDataSources()
    } catch (e) {
      // 错误已在拦截器处理
    }
  }

  const columns = [
    { title: '名称', dataIndex: 'name', key: 'name' },
    {
      title: '类型',
      dataIndex: 'system_type',
      key: 'system_type',
      render: (type: string) => <Tag color="blue">{type.toUpperCase()}</Tag>,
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
      render: (_: unknown, record: DataSource) => (
        <>
          <Button type="link" size="small" onClick={() => handleTestConnection(record)}>
            测试连接
          </Button>
          <Popconfirm title="确定删除此数据源?" onConfirm={() => handleDeleteDataSource(record)}>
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
    { value: 'coze', label: 'Coze' },
    { value: 'fastgpt', label: 'FastGPT' },
    { value: 'n8n', label: 'n8n' },
    { value: 'custom', label: '自定义' },
  ]

  return (
    <Card
      title="数据源"
      extra={
        <Button type="primary" icon={<PlusOutlined />} onClick={showCreateDialog}>
          新增数据源
        </Button>
      }
    >
      <Alert
        type="warning"
        showIcon
        style={{ marginBottom: 16 }}
        message="数据库同步模式已废弃"
        description="该模式只是离线拷贝一份数据，不会触发被测系统解析，也拿不到标准答案与远端分片的对应关系，评测结果容易与实际检索漂移。新接入请到「RAG系统」页使用「API 全链路入库」。历史数据源暂时保留，可继续查看和删除。"
      />
      <Table dataSource={dataSources} columns={columns} rowKey="id" loading={loading} />

      <Modal
        title="新增数据源"
        open={modalVisible}
        onCancel={() => setModalVisible(false)}
        onOk={saveDataSource}
        confirmLoading={saving}
        width={600}
      >
        <Form form={form} labelCol={{ span: 6 }}>
          <Form.Item name="name" label="名称" rules={[{ required: true }]}>
            <Input placeholder="数据源名称" />
          </Form.Item>
          <Form.Item name="system_type" label="系统类型" rules={[{ required: true }]}>
            <Select options={systemTypes} />
          </Form.Item>
          <Form.Item name={['connection_config', 'api_endpoint']} label="API地址" rules={[{ required: true }]}>
            <Input placeholder="API Endpoint URL" />
          </Form.Item>
          <Form.Item name={['connection_config', 'api_key']} label="API Key" rules={[{ required: true }]}>
            <Input.Password placeholder="API Key" />
          </Form.Item>
        </Form>
      </Modal>
    </Card>
  )
}

export default DataSources