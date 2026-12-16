import json

from app.main import app


def test_openapi_documents_all_frontend_routes_and_response_models():
    schema = app.openapi()
    paths = schema["paths"]
    expected_routes = {
        "/": "get",
        "/api/v1/health": "get",
        "/api/v1/datasets/upload": "post",
        "/api/v1/datasets": "get",
        "/api/v1/datasets/{dataset_id}/profile": "get",
        "/api/v1/monitoring/drift": "post",
        "/api/v1/monitoring/performance": "post",
        "/api/v1/monitoring/report": "post",
        "/api/v1/monitoring/health": "get",
        "/api/v1/experiments/recommendations": "post",
    }

    for path, method in expected_routes.items():
        assert method in paths[path]
        operation = paths[path][method]
        assert "200" in operation["responses"] or "201" in operation["responses"]
        success_code = "201" if path.endswith("/upload") else "200"
        assert (
            "schema"
            in operation["responses"][success_code]["content"][
                "application/json"
            ]
        )
        if (
            method == "post"
            or "{dataset_id}" in path
            or path == "/api/v1/datasets"
        ):
            assert "422" in operation["responses"]

    assert "400" in paths["/api/v1/datasets/upload"]["post"]["responses"]
    assert "413" in paths["/api/v1/datasets/upload"]["post"]["responses"]
    profile_responses = paths[
        "/api/v1/datasets/{dataset_id}/profile"
    ]["get"]["responses"]
    assert {"400", "404", "413", "500"} <= set(profile_responses)
    assert "503" in paths[
        "/api/v1/experiments/recommendations"
    ]["post"]["responses"]
    json.dumps(schema)
