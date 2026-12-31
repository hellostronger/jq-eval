# Kubernetes 部署

本目录是 jq-eval 的 K8s 编排。**中间件（Postgres / Redis / MinIO / Milvus）默认由外部提供**：
生产建议用托管实例或独立的 StatefulSet，本清单只管应用层（backend / worker / frontend），
与仓库里的 `deploy/docker-compose.app.yml`（单机 compose）职责一致。

## 文件

| 文件 | 作用 |
|---|---|
| `namespace.yaml` | 独立命名空间 + Pod Security（baseline/audit restricted） |
| `configmap.yaml` | 非敏感配置（中间件地址、运行模式） |
| `secret.example.yaml` | 敏感配置模板（**含密钥轮换说明**） |
| `backend.yaml` | API Deployment + Service，存活/就绪探针分离、资源限制、只读根文件系统 |
| `worker.yaml` | Celery worker Deployment（与 backend 同镜像同环境） |
| `frontend.yaml` | 前端网关 Deployment + Service |
| `ingress.yaml` | 只对外暴露推理代理路径，管理界面留在集群内 |
| `hpa.yaml` | 按 CPU 自动扩缩，缩容留 5 分钟稳定窗口（评估任务有长尾） |

## 应用

```bash
# 1. 建命名空间与配置
kubectl apply -k deploy/k8s/

# 2. 密钥单独创建（不要提交到仓库）
kubectl -n jq-eval create secret generic jq-eval-secrets \
  --from-literal=POSTGRES_PASSWORD=... \
  --from-literal=REDIS_PASSWORD=... \
  --from-literal=MINIO_ACCESS_KEY=... \
  --from-literal=MINIO_SECRET_KEY=... \
  --from-literal=SECRET_KEY=... \
  --from-literal=JWT_SECRET_KEY=... \
  --from-literal=FIELD_ENCRYPTION_KEY="$(python -c 'from cryptography.fernet import Fernet;print(Fernet.generate_key().decode())')"

# 3. 镜像推送到集群可访问的仓库
docker build -t $REGISTRY/jqeval-backend:latest backend/
docker build -t $REGISTRY/jqeval-frontend:latest frontend/
docker push $REGISTRY/jqeval-backend:latest

# 4. 改 kustomization.yaml 里的 images 指向 $REGISTRY 后再 apply
kubectl apply -k deploy/k8s/
kubectl -n jq-eval rollout status deploy/jqeval-backend
```

## 设计要点（面试可讲）

1. **探针职责分离**：`/api/v1/health` 只探进程（存活），`/api/v1/ready` 探 DB/Redis/MinIO/Milvus（就绪）。
   依赖抖动时 Pod 不重启，只是被摘出负载均衡——重启治不了依赖问题。
2. **管理面与数据面分离**：Ingress 只放行推理代理路径；管理界面（可建模型映射、改密钥）留在集群内，
   对应事故复盘里"管理接口零鉴权 + 公网可达"的整改。
3. **密钥不落 ConfigMap**：敏感项走 Secret，且 `FIELD_ENCRYPTION_KEY` 独立随机生成；
   轮换时旧密钥追加进 `FIELD_ENCRYPTION_KEYS`，旧密文仍可解（密钥环）。
4. **最小权限**：非 root、只读根文件系统、drop ALL capabilities、Pod Security baseline。
