import React, { useEffect, useState } from 'react'
import { Card, Table, Upload, Button, message, Tabs, Tag, Space, Divider, Popconfirm, Modal, Descriptions, Input, Select, Spin, Alert, Typography, Checkbox } from 'antd'
import { UploadOutlined, DownloadOutlined, DeleteOutlined, EyeOutlined, PlusOutlined, FileTextOutlined, EnvironmentOutlined } from '@ant-design/icons'
import { useParams } from 'react-router-dom'
import { formatShortTime } from '@/utils/format'
import { getDataset, getQARecords, uploadDatasetFile, backfillQATargets, downloadTemplate, deleteQARecord, batchDeleteQARecords, getDatasetDocuments, getDatasetChunks, uploadDatasetDocument, createDocumentFromText, createDocumentsFromNews, getDocumentChunks, getHotArticles } from '@/api'
import GeneratePanel from '@/components/GeneratePanel'
import DatasetDocParse from '@/components/DatasetDocParse'
import type { Dataset, QARecord, DocumentInfo, ChunkInfo, HotArticle } from '@/types'

const DatasetDetail: React.FC = () => {
  const { id } = useParams<{ id: string }>()
  const [dataset, setDataset] = useState<Dataset | null>(null)
  const [qaRecords, setQARecords] = useState<QARecord[]>([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(false)
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(10)
  const [selectedRowKeys, setSelectedRowKeys] = useState<React.Key[]>([])

  // 文档和分片状态
  const [documents, setDocuments] = useState<DocumentInfo[]>([])
  const [docTotal, setDocTotal] = useState(0)
  const [docLoading, setDocLoading] = useState(false)
  const [docPage, setDocPage] = useState(1)
  const [docPageSize, setDocPageSize] = useState(10)

  const [chunks, setChunks] = useState<ChunkInfo[]>([])
  const [chunkTotal, setChunkTotal] = useState(0)
  const [chunkLoading, setChunkLoading] = useState(false)
  const [chunkPage, setChunkPage] = useState(1)
  const [chunkPageSize, setChunkPageSize] = useState(10)
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null)

  // 只补齐检索 gold：数据集有题目但 target_chunk_ids 是空的（导入时没认出 gold 字段，
  // 或 gold 只有页码没跟被测系统返回的 chunk id 对齐）。这种库只能重传 gold——
  // 重传整份文件会把记录数翻倍，重建数据集又让历史调用批次和评估结果作废。
  const [goldOnly, setGoldOnly] = useState(false)

  // 详情弹窗
  const [docDetailVisible, setDocDetailVisible] = useState(false)
  const [chunkDetailVisible, setChunkDetailVisible] = useState(false)
  const [selectedDoc, setSelectedDoc] = useState<DocumentInfo | null>(null)
  const [selectedChunk, setSelectedChunk] = useState<ChunkInfo | null>(null)

  // 创建文档相关
  const [createDocModalVisible, setCreateDocModalVisible] = useState(false)
  const [createDocType, setCreateDocType] = useState<'upload' | 'text' | 'news'>('upload')
  const [newDocTitle, setNewDocTitle] = useState('')
  const [newDocContent, setNewDocContent] = useState('')
  const [creatingDoc, setCreatingDoc] = useState(false)

  // 热点新闻选择
  const [newsArticles, setNewsArticles] = useState<HotArticle[]>([])
  const [newsLoading, setNewsLoading] = useState(false)
  const [selectedNewsIds, setSelectedNewsIds] = useState<string[]>([])

  // 文档分片详情查看
  const [docChunksVisible, setDocChunksVisible] = useState(false)
  const [docChunks, setDocChunks] = useState<ChunkInfo[]>([])
  const [docChunksTotal, setDocChunksTotal] = useState(0)
  const [docChunksLoading, setDocChunksLoading] = useState(false)
  const [docChunksPage, setDocChunksPage] = useState(1)

  const fetchDataset = async () => {
    if (!id) return
    try {
      const data = await getDataset(id)
      setDataset(data)
    } catch (e) {
      // 错误已在拦截器处理
    }
  }

  // 竞态保护：快速翻页时慢的旧响应不得覆盖新页
  const qaSeqRef = React.useRef(0)

  const fetchQARecords = async () => {
    if (!id) return
    const seq = ++qaSeqRef.current
    setLoading(true)
    try {
      const data = await getQARecords(id, { page, size: pageSize })
      if (seq !== qaSeqRef.current) return
      setQARecords(data.items)
      setTotal(data.total)
    } catch (e) {
      // 错误已在拦截器处理
    } finally {
      if (seq === qaSeqRef.current) setLoading(false)
    }
  }

  const docSeqRef = React.useRef(0)

  const fetchDocuments = async () => {
    if (!id) return
    const seq = ++docSeqRef.current
    setDocLoading(true)
    try {
      const data = await getDatasetDocuments(id, { page: docPage, size: docPageSize })
      if (seq !== docSeqRef.current) return
      setDocuments(data.items)
      setDocTotal(data.total)
    } catch (e) {
      // 错误已在拦截器处理
    } finally {
      if (seq === docSeqRef.current) setDocLoading(false)
    }
  }

  const chunkSeqRef = React.useRef(0)

  const fetchChunks = async () => {
    if (!id) return
    const seq = ++chunkSeqRef.current
    setChunkLoading(true)
    try {
      const params: { page: number; size: number; doc_id?: string } = { page: chunkPage, size: chunkPageSize }
      if (selectedDocId) {
        params.doc_id = selectedDocId
      }
      const data = await getDatasetChunks(id, params)
      if (seq !== chunkSeqRef.current) return
      setChunks(data.items)
      setChunkTotal(data.total)
    } catch (e) {
      // 错误已在拦截器处理
    } finally {
      if (seq === chunkSeqRef.current) setChunkLoading(false)
    }
  }

  useEffect(() => {
    fetchDataset()
    fetchQARecords()
  }, [id, page, pageSize])

  useEffect(() => {
    fetchDocuments()
  }, [id, docPage, docPageSize])

  useEffect(() => {
    fetchChunks()
  }, [id, chunkPage, chunkPageSize, selectedDocId])

  // 加载热点新闻
  const fetchNewsArticles = async () => {
    setNewsLoading(true)
    try {
      const data = await getHotArticles({ limit: 50 })
      setNewsArticles(data)
    } finally {
      setNewsLoading(false)
    }
  }

  // 上传文档（仅保存原文，不自动分片；归属当前数据集）
  const handleUploadDocument = async (file: File) => {
    if (!id) return
    setCreatingDoc(true)
    try {
      const result = await uploadDatasetDocument(id, file)
      void result
      message.success('文档上传成功（未分片；分片在数据集构建环节处理）')
      setCreateDocModalVisible(false)
      fetchDocuments()
    } catch (e) {
      // 错误已在拦截器处理
    } finally {
      setCreatingDoc(false)
    }
    return false
  }

  // 从文本创建文档（归属当前数据集）
  const handleCreateFromText = async () => {
    if (!id || !newDocContent) {
      message.error('请输入文档内容')
      return
    }
    setCreatingDoc(true)
    try {
      const result = await createDocumentFromText(id, {
        title: newDocTitle,
        content: newDocContent,
        source_type: 'text_input',
        file_type: 'text'
      })
      void result
      message.success('文档创建成功（未分片；分片在数据集构建环节处理）')
      setCreateDocModalVisible(false)
      setNewDocTitle('')
      setNewDocContent('')
      fetchDocuments()
    } catch (e) {
      // 错误已在拦截器处理
    } finally {
      setCreatingDoc(false)
    }
  }

  // 从热点新闻创建文档
  const handleCreateFromNews = async () => {
    if (!id || selectedNewsIds.length === 0) {
      message.error('请选择至少一篇新闻')
      return
    }
    setCreatingDoc(true)
    try {
      const result = await createDocumentsFromNews(id, selectedNewsIds)
      message.success(`成功创建 ${result.created_count} 个文档`)
      setCreateDocModalVisible(false)
      setSelectedNewsIds([])
      fetchDocuments()
    } catch (e) {
      // 错误已在拦截器处理
    } finally {
      setCreatingDoc(false)
    }
  }

  // 查看文档分片详情
  const handleViewDocChunks = async (doc: DocumentInfo) => {
    if (!id) return
    setSelectedDoc(doc)
    setDocChunksVisible(true)
    setDocChunksLoading(true)
    setDocChunksPage(1)
    try {
      const data = await getDocumentChunks(id, doc.id, { page: 1, size: 20 })
      setDocChunks(data.items)
      setDocChunksTotal(data.total)
    } finally {
      setDocChunksLoading(false)
    }
  }

  // 加载更多分片
  const loadMoreChunks = async (page: number) => {
    if (!id || !selectedDoc) return
    setDocChunksLoading(true)
    setDocChunksPage(page)
    try {
      const data = await getDocumentChunks(id, selectedDoc.id, { page, size: 20 })
      setDocChunks(data.items)
    } finally {
      setDocChunksLoading(false)
    }
  }

  // 只补齐 gold 走 JSON/JSONL：CSV 的表头→字段映射在后端导入分支里，
  // 前端再实现一遍只会和后端慢慢走偏
  const parseGoldRecords = (text: string, fileName: string): Record<string, unknown>[] | null => {
    if (fileName.toLowerCase().endsWith('.csv')) return null
    const trimmed = text.trim()
    if (!trimmed) return null
    if (trimmed.startsWith('[')) {
      try {
        return JSON.parse(trimmed)
      } catch {
        return null
      }
    }
    const rows: Record<string, unknown>[] = []
    for (const line of trimmed.split('\n')) {
      if (!line.trim()) continue
      try {
        rows.push(JSON.parse(line))
      } catch {
        return null
      }
    }
    return rows
  }

  const handleUpload = async (file: File) => {
    if (!id) return
    if (!goldOnly) {
      try {
        await uploadDatasetFile(id, file)
        message.success('导入成功')
        fetchQARecords()
      } catch (e) {
        // 错误已在拦截器处理
      }
      return false
    }

    const records = parseGoldRecords(await file.text(), file.name)
    if (!records) {
      message.error('补齐检索 gold 只支持 JSON / JSONL（CSV 请先转成 JSONL）')
      return false
    }
    try {
      const res = await backfillQATargets(id, { records })
      Modal.info({
        title: res.message,
        width: 560,
        content: (
          <div style={{ fontSize: 13 }}>
            <p>匹配到 {res.matched} 条，本次写入 {res.filled} 条，已存在不动 {res.kept_existing} 条。</p>
            <p>
              文件里数据集没有的题目 {res.not_in_dataset} 条；缺 gold {res.payload_invalid} 条；
              同题不同 gold（已跳过）{res.payload_ambiguous} 条。
            </p>
            {res.examples?.length > 0 && (
              <pre style={{ background: '#f6f6f6', padding: 8, fontSize: 12, whiteSpace: 'pre-wrap' }}>
                {res.examples.join('\n')}
              </pre>
            )}
            <p style={{ color: '#666' }}>gold 补齐后重跑评估，recall/mrr 这类检索指标才会出数。</p>
          </div>
        ),
      })
      fetchQARecords()
    } catch (e) {
      // 错误已在拦截器处理
    }
    return false
  }

  const handleDeleteRecord = async (recordId: string) => {
    if (!id) return
    try {
      await deleteQARecord(id, recordId)
      message.success('删除成功')
      fetchQARecords()
    } catch (e) {
      // 错误已在拦截器处理
    }
  }

  const handleBatchDelete = async () => {
    if (!id || selectedRowKeys.length === 0) return
    try {
      await batchDeleteQARecords(id, selectedRowKeys as string[])
      message.success(`成功删除 ${selectedRowKeys.length} 条记录`)
      setSelectedRowKeys([])
      fetchQARecords()
    } catch (e) {
      // 错误已在拦截器处理
    }
  }

  const columns = [
    { title: 'ID', dataIndex: 'id', key: 'id', width: 60 },
    {
      title: '问题',
      dataIndex: 'question',
      key: 'question',
      ellipsis: true,
    },
    {
      title: '回答',
      dataIndex: 'answer',
      key: 'answer',
      ellipsis: true,
      render: (v: string) => v || <Tag color="default">无</Tag>,
    },
    {
      title: '参考上下文',
      dataIndex: 'contexts',
      key: 'contexts',
      ellipsis: true,
      render: (contexts: string[]) => {
        if (!contexts || contexts.length === 0) return <Tag color="default">无</Tag>
        return (
          <div style={{ maxWidth: 200 }}>
            {contexts.slice(0, 2).map((c, i) => (
              <div key={i} style={{
                overflow: 'hidden',
                textOverflow: 'ellipsis',
                whiteSpace: 'nowrap',
                fontSize: 12,
                color: '#666',
                marginBottom: 2
              }}>
                [{i + 1}] {c.substring(0, 50)}...
              </div>
            ))}
            {contexts.length > 2 && <span style={{ fontSize: 12, color: '#999' }}>+{contexts.length - 2}条</span>}
          </div>
        )
      },
    },
    {
      title: 'Ground Truth',
      dataIndex: 'ground_truth',
      key: 'ground_truth',
      ellipsis: true,
      render: (v: string) => v || <Tag color="default">无</Tag>,
    },
    {
      title: '创建时间',
      dataIndex: 'created_at',
      key: 'created_at',
      width: 120,
      render: (date: string) => formatShortTime(date),
    },
    {
      title: '操作',
      key: 'action',
      width: 80,
      render: (_: unknown, record: QARecord) => (
        <Popconfirm
          title="确定删除此记录？"
          onConfirm={() => handleDeleteRecord(record.id)}
        >
          <Button type="link" size="small" danger icon={<DeleteOutlined />}>
            删除
          </Button>
        </Popconfirm>
      ),
    },
  ]

  const rowSelection = {
    selectedRowKeys,
    onChange: (newSelectedRowKeys: React.Key[]) => {
      setSelectedRowKeys(newSelectedRowKeys)
    },
  }

  // 文档表格列
  const docColumns = [
    { title: 'ID', dataIndex: 'id', key: 'id', width: 80, ellipsis: true },
    {
      title: '标题',
      dataIndex: 'title',
      key: 'title',
      ellipsis: true,
      render: (v: string) => v || <Tag color="default">无标题</Tag>,
    },
    {
      title: '内容预览',
      dataIndex: 'content',
      key: 'content',
      ellipsis: true,
      // 给内容预览定宽，把空间让给标题；否则两列都按内容撑开，
      // 右侧「操作」列会被挤出可视区
      width: 400,
      render: (v: string) => v ? `${v.substring(0, 100)}...` : <Tag color="default">无</Tag>,
    },
    {
      title: '文件类型',
      dataIndex: 'file_type',
      key: 'file_type',
      width: 100,
      render: (v: string) => v ? <Tag>{v}</Tag> : '-',
    },
    {
      title: '来源',
      dataIndex: 'source_type',
      key: 'source_type',
      width: 100,
      render: (v: string) => v || '-',
    },
    {
      title: '分片数',
      dataIndex: 'chunk_count',
      key: 'chunk_count',
      width: 80,
      render: (v: number) => v || 0,
    },
    {
      // 宽度要放得下「查看/分片详情/分片列表」三个按钮（约 264px），
      // 否则「分片列表」会溢出单元格被裁掉，点不到
      title: '操作',
      key: 'action',
      width: 270,
      render: (_: unknown, record: DocumentInfo) => (
        <Space>
          <Button
            type="link"
            size="small"
            icon={<EyeOutlined />}
            onClick={() => {
              setSelectedDoc(record)
              setDocDetailVisible(true)
            }}
          >
            查看
          </Button>
          <Button
            type="link"
            size="small"
            icon={<FileTextOutlined />}
            onClick={() => handleViewDocChunks(record)}
          >
            分片详情
          </Button>
          <Button
            type="link"
            size="small"
            onClick={() => {
              setSelectedDocId(record.id)
              setChunkPage(1)
            }}
          >
            分片列表
          </Button>
        </Space>
      ),
    },
  ]

  // 分片表格列
  const chunkColumns = [
    { title: 'ID', dataIndex: 'id', key: 'id', width: 80, ellipsis: true },
    {
      title: '文档',
      dataIndex: 'document_title',
      key: 'document_title',
      width: 150,
      ellipsis: true,
      render: (v: string) => v || <Tag color="default">未知</Tag>,
    },
    {
      title: '序号',
      dataIndex: 'chunk_index',
      key: 'chunk_index',
      width: 60,
    },
    {
      title: '内容预览',
      dataIndex: 'content',
      key: 'content',
      ellipsis: true,
      render: (v: string) => v ? `${v.substring(0, 80)}...` : '-',
    },
    {
      title: '字符范围',
      key: 'char_range',
      width: 100,
      render: (_: unknown, record: ChunkInfo) => {
        if (record.start_char && record.end_char) {
          return `${record.start_char}-${record.end_char}`
        }
        return '-'
      },
    },
    {
      title: 'Milvus ID',
      dataIndex: 'milvus_id',
      key: 'milvus_id',
      width: 100,
      ellipsis: true,
      render: (v: string) => v ? <Tag color="blue">{v.substring(0, 8)}...</Tag> : '-',
    },
    {
      title: '操作',
      key: 'action',
      width: 80,
      render: (_: unknown, record: ChunkInfo) => (
        <Button
          type="link"
          size="small"
          icon={<EyeOutlined />}
          onClick={() => {
            setSelectedChunk(record)
            setChunkDetailVisible(true)
          }}
        >
          查看
        </Button>
      ),
    },
  ]

  const tabItems = [
    {
      key: 'records',
      label: 'QA记录',
      children: (
        <div>
          {selectedRowKeys.length > 0 && (
            <div style={{ marginBottom: 16 }}>
              <Popconfirm
                title={`确定删除选中的 ${selectedRowKeys.length} 条记录？`}
                onConfirm={handleBatchDelete}
              >
                <Button danger icon={<DeleteOutlined />}>
                  批量删除 ({selectedRowKeys.length})
                </Button>
              </Popconfirm>
            </div>
          )}
          <Table
            dataSource={qaRecords}
            columns={columns}
            rowKey="id"
            loading={loading}
            rowSelection={rowSelection}
            pagination={{
              current: page,
              pageSize,
              total,
              onChange: (p, ps) => {
                // pageSize 变化时重置到第 1 页
                setPage(ps !== pageSize ? 1 : p)
                setPageSize(ps)
                setSelectedRowKeys([]) // 切换页码时清空选择
              },
            }}
          />
        </div>
      ),
    },
    {
      key: 'generate',
      label: '生成数据',
      children: (
        <GeneratePanel
          datasetId={id || ''}
          onGenerateSuccess={fetchQARecords}
        />
      ),
    },
    {
      key: 'import',
      label: '导入数据',
      children: (
        <Card>
          <Space direction="vertical" size="large" style={{ width: '100%' }}>
            <div>
              <div style={{ marginBottom: 8, fontWeight: 500 }}>下载模板</div>
              <Space>
                <Button
                  icon={<DownloadOutlined />}
                  onClick={() => downloadTemplate('json')}
                >
                  JSON 模板
                </Button>
                <Button
                  icon={<DownloadOutlined />}
                  onClick={() => downloadTemplate('jsonl')}
                >
                  JSONL 模板
                </Button>
                <Button
                  icon={<DownloadOutlined />}
                  onClick={() => downloadTemplate('csv')}
                >
                  CSV 模板
                </Button>
              </Space>
              <p style={{ marginTop: 8, color: '#666', fontSize: 12 }}>
                选择合适的模板格式下载，按模板格式填写数据后上传导入
              </p>
            </div>

            <Divider />

            <div>
              <div style={{ marginBottom: 8, fontWeight: 500 }}>上传文件</div>
              {/* 开源基准常见状态：题目导进来了、gold 却是空的（或只有页码没对齐成
                  被测系统返回的 chunk id）。这类库只能补 gold，不能重传整份文件——
                  重传记录翻倍，重建数据集又会让历史调用批次和评估作废 */}
              <Checkbox
                checked={goldOnly}
                onChange={(e) => setGoldOnly(e.target.checked)}
                style={{ marginBottom: 8 }}
              >
                只补齐检索 gold（按题目匹配写 target_chunk_ids，不新增记录）
              </Checkbox>
              <Upload
                beforeUpload={handleUpload}
                accept={goldOnly ? '.json,.jsonl' : '.json,.jsonl,.csv'}
                showUploadList={false}
              >
                <Button icon={<UploadOutlined />}>
                  {goldOnly ? '上传 gold 文件' : '上传文件导入'}
                </Button>
              </Upload>
              <p style={{ marginTop: 8, color: '#666', fontSize: 12 }}>
                {goldOnly
                  ? '文件每行形如 {"question": "...", "target_chunk_ids": ["mh_0001:p0076"]}，gold_chunk_ids / positive_ids 也认；补完后重跑评估才有 recall/mrr'
                  : '支持 JSON、JSONL、CSV 格式文件'}
              </p>
            </div>
          </Space>
        </Card>
      ),
    },
    {
      key: 'parse',
      label: '文档解析',
      children: (
        <DatasetDocParse
          datasetId={id || ''}
          onDocsChanged={fetchDocuments}
        />
      ),
    },
    {
      key: 'documents',
      label: '文档查看',
      children: (
        <div>
          <div style={{ marginBottom: 16 }}>
            <Space>
              <Button
                type="primary"
                icon={<PlusOutlined />}
                onClick={() => {
                  setCreateDocType('upload')
                  setCreateDocModalVisible(true)
                  fetchNewsArticles()
                }}
              >
                创建文档
              </Button>
            </Space>
          </div>
          <Table
            dataSource={documents}
            columns={docColumns}
            rowKey="id"
            loading={docLoading}
            pagination={{
              current: docPage,
              pageSize: docPageSize,
              total: docTotal,
              onChange: (p, ps) => {
                // pageSize 变化时重置到第 1 页
                setDocPage(ps !== docPageSize ? 1 : p)
                setDocPageSize(ps)
              },
            }}
          />
        </div>
      ),
    },
    {
      key: 'chunks',
      label: '分片查看',
      children: (
        <div>
          {selectedDocId && (
            <div style={{ marginBottom: 16 }}>
              <Space>
                <Tag color="blue">筛选文档: {selectedDocId}</Tag>
                <Button size="small" onClick={() => setSelectedDocId(null)}>
                  清除筛选
                </Button>
              </Space>
            </div>
          )}
          <Table
            dataSource={chunks}
            columns={chunkColumns}
            rowKey="id"
            loading={chunkLoading}
            pagination={{
              current: chunkPage,
              pageSize: chunkPageSize,
              total: chunkTotal,
              onChange: (p, ps) => {
                // pageSize 变化时重置到第 1 页
                setChunkPage(ps !== chunkPageSize ? 1 : p)
                setChunkPageSize(ps)
              },
            }}
          />
        </div>
      ),
    },
  ]

  return (
    <Card title={dataset?.name || '数据集详情'}>
      <Tabs items={tabItems} />

      {/* 创建文档弹窗 */}
      <Modal
        title="创建文档"
        open={createDocModalVisible}
        onCancel={() => setCreateDocModalVisible(false)}
        footer={null}
        width={700}
      >
        <Space direction="vertical" size="large" style={{ width: '100%' }}>
          <div>
            <div style={{ marginBottom: 8 }}>选择创建方式：</div>
            <Select
              value={createDocType}
              onChange={(v) => {
                setCreateDocType(v)
                if (v === 'news') fetchNewsArticles()
              }}
              style={{ width: '100%' }}
              options={[
                { value: 'upload', label: '上传文档' },
                { value: 'text', label: '输入文本' },
                { value: 'news', label: '从热点新闻创建' },
              ]}
            />
          </div>

          <Divider />

          <Alert
            message="上传仅保存原文，不涉及分片与解析"
            description="分片属于数据集构建环节（生成测试数据时按需处理）；PDF 等复杂文档请使用「文档解析」页的 minerU 解析流程，解析结果自动归属当前数据集。"
            type="info"
            showIcon
            style={{ marginBottom: 8 }}
          />

          <Divider />

          {/* 上传文档 */}
          {createDocType === 'upload' && (
            <div>
              <div style={{ marginBottom: 8, fontWeight: 500 }}>上传文档文件：</div>
              <Upload
                beforeUpload={handleUploadDocument}
                accept=".txt,.md,.pdf"
                showUploadList={false}
              >
                <Button icon={<UploadOutlined />} loading={creatingDoc}>
                  选择文件上传
                </Button>
              </Upload>
              <p style={{ marginTop: 8, color: '#666', fontSize: 12 }}>
                支持 TXT、Markdown、PDF 格式文件
              </p>
            </div>
          )}

          {/* 输入文本 */}
          {createDocType === 'text' && (
            <div>
              <div style={{ marginBottom: 8, fontWeight: 500 }}>文档标题：</div>
              <Input
                value={newDocTitle}
                onChange={(e) => setNewDocTitle(e.target.value)}
                placeholder="可选，默认根据内容长度生成"
              />
              <div style={{ marginTop: 16, marginBottom: 8, fontWeight: 500 }}>文档内容：</div>
              <Input.TextArea
                value={newDocContent}
                onChange={(e) => setNewDocContent(e.target.value)}
                rows={8}
                placeholder="请输入文档内容..."
              />
              <div style={{ marginTop: 16 }}>
                <Button
                  type="primary"
                  onClick={handleCreateFromText}
                  loading={creatingDoc}
                  disabled={!newDocContent}
                >
                  创建文档
                </Button>
              </div>
            </div>
          )}

          {/* 从热点新闻创建 */}
          {createDocType === 'news' && (
            <div>
              <div style={{ marginBottom: 8, fontWeight: 500 }}>选择热点新闻：</div>
              {newsLoading ? (
                <Spin />
              ) : (
                <Select
                  mode="multiple"
                  value={selectedNewsIds}
                  onChange={(v) => setSelectedNewsIds(v)}
                  style={{ width: '100%' }}
                  placeholder="选择要创建文档的新闻文章"
                  maxTagCount={5}
                  options={newsArticles.map(a => ({
                    value: a.id,
                    label: a.title,
                  }))}
                />
              )}
              <p style={{ marginTop: 8, color: '#666', fontSize: 12 }}>
                已选择 {selectedNewsIds.length} 篇新闻
              </p>
              <div style={{ marginTop: 16 }}>
                <Button
                  type="primary"
                  onClick={handleCreateFromNews}
                  loading={creatingDoc}
                  disabled={selectedNewsIds.length === 0}
                >
                  创建文档
                </Button>
              </div>
            </div>
          )}
        </Space>
      </Modal>

      {/* 文档详情弹窗 */}
      <Modal
        title="文档详情"
        open={docDetailVisible}
        onCancel={() => setDocDetailVisible(false)}
        footer={null}
        width={700}
      >
        {selectedDoc && (
          <Descriptions bordered column={2}>
            <Descriptions.Item label="ID">{selectedDoc.id}</Descriptions.Item>
            <Descriptions.Item label="标题">{selectedDoc.title || '无'}</Descriptions.Item>
            <Descriptions.Item label="文件类型">{selectedDoc.file_type || '-'}</Descriptions.Item>
            <Descriptions.Item label="来源">{selectedDoc.source_type || '-'}</Descriptions.Item>
            <Descriptions.Item label="分片数">{selectedDoc.chunk_count || 0}</Descriptions.Item>
            <Descriptions.Item label="内容" span={2}>
              <div style={{ maxHeight: 300, overflow: 'auto', whiteSpace: 'pre-wrap' }}>
                {selectedDoc.content || '无内容'}
              </div>
            </Descriptions.Item>
          </Descriptions>
        )}
      </Modal>

      {/* 文档分片详情弹窗（带位置标注） */}
      <Modal
        title={`文档分片详情 - ${selectedDoc?.title || '未知文档'}`}
        open={docChunksVisible}
        onCancel={() => setDocChunksVisible(false)}
        footer={null}
        width={900}
      >
        {selectedDoc && (
          <div>
            <Alert
              type="info"
              showIcon
              style={{ marginBottom: 16 }}
              message={`文档共 ${docChunksTotal} 个分片，每个分片标注了在原文中的起始和结束位置`}
            />
            <Table
              dataSource={docChunks}
              rowKey="id"
              loading={docChunksLoading}
              pagination={{
                current: docChunksPage,
                pageSize: 20,
                total: docChunksTotal,
                onChange: loadMoreChunks,
              }}
              columns={[
                {
                  title: '序号',
                  dataIndex: 'chunk_index',
                  key: 'chunk_index',
                  width: 60,
                  render: (v: number) => <Tag color="blue">#{v}</Tag>,
                },
                {
                  title: '位置范围',
                  key: 'position',
                  width: 120,
                  render: (_: unknown, record: ChunkInfo) => (
                    <Space>
                      <EnvironmentOutlined style={{ color: '#1890ff' }} />
                      <span>
                        {record.start_char ?? '-'} - {record.end_char ?? '-'}
                      </span>
                      {(record.start_char !== undefined && record.end_char !== undefined) && (
                        <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                          ({record.end_char - record.start_char}字)
                        </Typography.Text>
                      )}
                    </Space>
                  ),
                },
                {
                  title: '内容',
                  dataIndex: 'content',
                  key: 'content',
                  ellipsis: false,
                  render: (v: string) => (
                    <div
                      style={{
                        maxHeight: 150,
                        overflow: 'auto',
                        whiteSpace: 'pre-wrap',
                        background: '#f5f5f5',
                        padding: 8,
                        borderRadius: 4,
                        fontSize: 13,
                      }}
                    >
                      {v}
                    </div>
                  ),
                },
                {
                  title: '操作',
                  key: 'action',
                  width: 80,
                  render: (_: unknown, record: ChunkInfo) => (
                    <Button
                      type="link"
                      size="small"
                      icon={<EyeOutlined />}
                      onClick={() => {
                        setSelectedChunk(record)
                        setChunkDetailVisible(true)
                      }}
                    >
                      详情
                    </Button>
                  ),
                },
              ]}
            />
          </div>
        )}
      </Modal>

      {/* 分片详情弹窗 */}
      <Modal
        title="分片详情"
        open={chunkDetailVisible}
        onCancel={() => setChunkDetailVisible(false)}
        footer={null}
        width={700}
      >
        {selectedChunk && (
          <Descriptions bordered column={2}>
            <Descriptions.Item label="ID">{selectedChunk.id}</Descriptions.Item>
            <Descriptions.Item label="文档">{selectedChunk.document_title || '未知'}</Descriptions.Item>
            <Descriptions.Item label="序号">
              <Tag color="blue">#{selectedChunk.chunk_index}</Tag>
            </Descriptions.Item>
            <Descriptions.Item label="字符范围">
              <Space>
                <EnvironmentOutlined style={{ color: '#1890ff' }} />
                {selectedChunk.start_char && selectedChunk.end_char
                  ? `${selectedChunk.start_char} - ${selectedChunk.end_char} (${selectedChunk.end_char - selectedChunk.start_char}字)`
                  : '-'}
              </Space>
            </Descriptions.Item>
            <Descriptions.Item label="Milvus ID">{selectedChunk.milvus_id || '-'}</Descriptions.Item>
            <Descriptions.Item label="文档ID">{selectedChunk.doc_id}</Descriptions.Item>
            <Descriptions.Item label="内容" span={2}>
              <div style={{ maxHeight: 300, overflow: 'auto', whiteSpace: 'pre-wrap', background: '#f5f5f5', padding: 8, borderRadius: 4 }}>
                {selectedChunk.content}
              </div>
            </Descriptions.Item>
          </Descriptions>
        )}
      </Modal>
    </Card>
  )
}

export default DatasetDetail