# FastAPI 路由注册顺序回归测试
#
# Starlette 按注册顺序做首个 path-regex 匹配，不做类型回退。
# 曾经的 bug：静态路由（如 DELETE /tags/unbind、GET /training-data-evals/templates）
# 注册在 /{uuid} 动态路由之后，静态路径被动态路由抢先匹配，"unbind"/"templates"
# 解析成 UUID 失败 → 恒 422，对应功能整体失效。
import pytest
from fastapi.routing import APIRoute

from app.api.v1 import api_router


def _method_paths(routes, method):
    """返回 (method, path) 列表，保持注册顺序"""
    out = []
    for r in routes:
        if isinstance(r, APIRoute) and method in r.methods:
            out.append(r.path)
    return out


@pytest.mark.parametrize("prefix,method,static,dynamic", [
    ("/tags", "DELETE", "/unbind", "/{tag_id}"),
    # 内置基准评测集：/builtin 若落在 /{dataset_id} 之后会被 UUID 解析吃掉恒 422
    ("/datasets", "GET", "/builtin", "/{dataset_id}"),
    ("/datasets", "POST", "/builtin/{benchmark_id}/provision", "/{dataset_id}/import"),
    ("/training-data-evals", "GET", "/templates", "/{eval_id}"),
    ("/training-data-evals", "GET", "/quality-rules", "/{eval_id}"),
    ("/training-data-evals", "GET", "/metrics/available", "/{eval_id}"),
    ("/training-data-profiles", "GET", "/ultradata/catalog", "/{profile_id}"),
    ("/training-data-profiles", "GET", "/ultradata/samples", "/{profile_id}"),
    ("/training-data-profiles", "POST", "/ultradata/import", "/{profile_id}/run"),
    # 评测集画像：/compare 是最容易被遮蔽的一个（POST 静态 vs POST /{id}/run 动态）
    ("/eval-set-profiles", "GET", "/samples", "/{profile_id}"),
    ("/eval-set-profiles", "POST", "/samples/import", "/{profile_id}/run"),
    ("/eval-set-profiles", "POST", "/compare", "/{profile_id}/run"),
])
def test_static_route_before_dynamic(prefix, method, static, dynamic):
    routes = api_router.routes
    paths = []
    for r in routes:
        if isinstance(r, APIRoute) and r.path.startswith(prefix):
            if method in r.methods:
                paths.append(r.path[len(prefix):] or "/")
    assert static in paths, f"{method} {prefix}{static} 未注册"
    assert dynamic in paths, f"{method} {prefix}{dynamic} 未注册"
    assert paths.index(static) < paths.index(dynamic), \
        f"{static} 必须在 {dynamic} 之前注册，否则被 UUID 动态路由遮蔽恒 422"
