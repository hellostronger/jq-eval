# 数据集管理 API 测试
import io
import json
import pytest
from httpx import AsyncClient
from app.models import Model, Dataset


@pytest.mark.asyncio
async def test_list_datasets(client: AsyncClient, sample_dataset: Dataset):
    """测试获取数据集列表"""
    response = await client.get("/api/v1/datasets")
    assert response.status_code == 200
    data = response.json()
    assert len(data) >= 1


@pytest.mark.asyncio
async def test_import_invalid_json_returns_400(client: AsyncClient, sample_dataset: Dataset):
    """导入格式错误的 JSON 应返回 400 可读错误，而不是 500"""
    files = {"file": ("bad.json", io.BytesIO(b"{not valid json"), "application/json")}
    response = await client.post(f"/api/v1/datasets/{sample_dataset.id}/import", files=files)
    assert response.status_code == 400
    assert "文件解析失败" in response.json()["detail"]


@pytest.mark.asyncio
async def test_import_csv_unbound_logger_regression(client: AsyncClient, sample_dataset: Dataset):
    """CSV 导入回归：函数内曾重复给 logger 赋值导致 UnboundLocalError（500）"""
    csv_content = "question,answer,ground_truth\nQ1,A1,G1\nQ2,A2,G2\n"
    files = {"file": ("data.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    response = await client.post(f"/api/v1/datasets/{sample_dataset.id}/import", files=files)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["imported_count"] == 2


@pytest.mark.asyncio
async def test_import_unsupported_filename_returns_400(client: AsyncClient, sample_dataset: Dataset):
    """无扩展名/无 filename 不应 AttributeError 500"""
    files = {"file": ("data.exe", io.BytesIO(b"binary"), "application/octet-stream")}
    response = await client.post(f"/api/v1/datasets/{sample_dataset.id}/import", files=files)
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_download_csv_template_has_bom(client: AsyncClient):
    """CSV 模板必须带 UTF-8 BOM（utf-8-sig）：Windows Excel 不读 HTTP charset 头，
    无 BOM 会按 GBK 解码导致中文乱码"""
    response = await client.get("/api/v1/datasets/templates/csv")
    assert response.status_code == 200
    raw = response.content
    assert raw[:3] == b"\xef\xbb\xbf", "CSV 模板缺少 UTF-8 BOM"
    # BOM 剥离后首字段名应干净（不带 ﻿ 前缀），保证下载→填写→导入闭环
    text = raw.decode("utf-8-sig")
    assert text.splitlines()[0].startswith("question,")


@pytest.mark.asyncio
async def test_import_bom_csv_roundtrip(client: AsyncClient, sample_dataset: Dataset):
    """带 BOM 的 CSV（模板下载后直接回传）应正常导入，字段名不被 BOM 污染"""
    bom_csv = "﻿question,answer,ground_truth\nQ1,A1,G1\n"
    files = {"file": ("t.csv", io.BytesIO(bom_csv.encode("utf-8")), "text/csv")}
    response = await client.post(f"/api/v1/datasets/{sample_dataset.id}/import", files=files)
    assert response.status_code == 200, response.text
    assert response.json()["imported_count"] == 1


@pytest.mark.asyncio
async def test_has_ground_truth_marked_with_answer_only_records(client: AsyncClient, db_session, sample_dataset: Dataset):
    """只含 answer 的记录导入后 has_ground_truth 应置位（与保存回退逻辑同源）"""
    records = [{"question": "Q1", "answer": "A1"}]
    files = {"file": ("d.json", io.BytesIO(json.dumps(records).encode()), "application/json")}
    response = await client.post(f"/api/v1/datasets/{sample_dataset.id}/import", files=files)
    assert response.status_code == 200

    await db_session.refresh(sample_dataset)
    assert sample_dataset.has_ground_truth is True
    assert sample_dataset.record_count == 1


@pytest.mark.asyncio
async def test_record_count_matches_actual_rows_after_manual_drift(
    client: AsyncClient, db_session, sample_dataset: Dataset
):
    """record_count 应按表内实际行数自愈，而不是沿用手工累加的旧值

    回归背景：record_count 曾由各写入点自己 +N/-1，漏调一次或任务重跑就永久偏移
    （列表页显示 12、详情页实际 14 条），且没有任何自愈手段。
    """
    from app.models.dataset import QARecord

    # 模拟历史遗留的漂移：库里 2 条，计数器却写着 99
    first = QARecord(dataset_id=sample_dataset.id, question="Q1", answer="A1")
    db_session.add_all([
        first,
        QARecord(dataset_id=sample_dataset.id, question="Q2", answer="A2"),
    ])
    sample_dataset.record_count = 99
    await db_session.commit()

    # 删除接口内部会刷新统计，触发一次自愈
    response = await client.delete(
        f"/api/v1/datasets/{sample_dataset.id}/qa-records/{first.id}"
    )
    assert response.status_code == 200, response.text

    await db_session.refresh(sample_dataset)
    assert sample_dataset.record_count == 1, "record_count 未按实际行数纠正"


@pytest.mark.asyncio
async def test_record_count_counts_new_record_created_via_api(
    client: AsyncClient, db_session, sample_dataset: Dataset
):
    """新增记录后 record_count 必须包含这条新记录（统计需在 add 之后进行）"""
    response = await client.post(
        f"/api/v1/datasets/{sample_dataset.id}/records",
        json={"question": "新问题", "answer": "新答案"},
    )
    assert response.status_code == 200, response.text

    await db_session.refresh(sample_dataset)
    assert sample_dataset.record_count == 1


@pytest.mark.asyncio
async def test_import_without_ground_truth_does_not_clear_existing_flag(
    client: AsyncClient, db_session, sample_dataset: Dataset
):
    """导入一批不含标准答案的数据，不应把数据集已有的 has_ground_truth 抹成 False

    回归背景：导入任务曾用 `has_ground_truth = any(...)` 覆盖式赋值，
    一条纯 answer 的文件就能让整个数据集被判定为"没有标准答案"。
    """
    sample_dataset.has_ground_truth = True
    await db_session.commit()

    records = [{"question": "Q1", "answer": "A1"}]
    files = {"file": ("d.json", io.BytesIO(json.dumps(records).encode()), "application/json")}
    response = await client.post(
        f"/api/v1/datasets/{sample_dataset.id}/import", files=files
    )
    assert response.status_code == 200, response.text

    await db_session.refresh(sample_dataset)
    assert sample_dataset.has_ground_truth is True, "已有标准答案的数据集被误标为不含标准答案"


@pytest.mark.asyncio
async def test_get_dataset(client: AsyncClient, sample_dataset: Dataset):
    """测试获取数据集详情"""
    response = await client.get(f"/api/v1/datasets/{sample_dataset.id}")
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == str(sample_dataset.id)
    assert data["name"] == sample_dataset.name


@pytest.mark.asyncio
async def test_create_dataset(client: AsyncClient):
    """测试创建数据集"""
    response = await client.post("/api/v1/datasets", json={
        "name": "New Dataset",
        "description": "A new dataset"
    })
    assert response.status_code in [200, 201]
    data = response.json()
    assert data["name"] == "New Dataset"


@pytest.mark.asyncio
async def test_delete_dataset(client: AsyncClient, sample_dataset: Dataset):
    """测试删除数据集"""
    response = await client.delete(f"/api/v1/datasets/{sample_dataset.id}")
    assert response.status_code in [200, 204]


@pytest.mark.asyncio
async def test_generate_dataset_validation(client: AsyncClient, sample_dataset: Dataset):
    """测试生成数据集请求验证 - 缺少必要参数（schema 校验失败为 422）"""
    response = await client.post(f"/api/v1/datasets/{sample_dataset.id}/generate", json={
        "sources": [],
        "test_size": 10
    })
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_generate_dataset_with_invalid_model(client: AsyncClient, sample_dataset: Dataset):
    """测试生成数据集 - 使用无效的模型ID"""
    response = await client.post(f"/api/v1/datasets/{sample_dataset.id}/generate", json={
        "sources": [{"source_type": "text_input", "texts": ["test content"]}],
        "test_size": 10,
        "distributions": {"simple": 0.5, "reasoning": 0.3, "multi_context": 0.2},
        "llm_model_id": "00000000-0000-0000-0000-000000000000",
        "embedding_model_id": "00000000-0000-0000-0000-000000000000"
    })
    assert response.status_code == 400  # 模型不存在