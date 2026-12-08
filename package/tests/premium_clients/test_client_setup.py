# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


ROOT = "https://account.services.ai.azure.com"
AML = "https://endpoint.region.inference.ml.azure.com/score"
ARM = (
    "/subscriptions/sub/resourceGroups/rg/providers/"
    "Microsoft.MachineLearningServices/workspaces/ws/onlineEndpoints/endpoint"
)


def test_premium_env_setup_root_completion_and_full_route(toolkit, monkeypatch):
    monkeypatch.setenv("CXRREPORTGEN_PREMIUM_ENDPOINT", ROOT)
    monkeypatch.setenv("CXRREPORTGEN_PREMIUM_API_KEY", "setting-key")
    monkeypatch.setenv("CXRREPORTGEN_PREMIUM_DEPLOYMENT_NAME", "deployment")
    spec = importlib.util.spec_from_file_location(
        "fresh_settings", toolkit.settings.__file__
    )
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    monkeypatch.setattr(toolkit.settings, "_constants", fresh._constants)
    client = toolkit.clients.CxrReportGenPremiumClient()
    target = ROOT + "/providers/microsoft/v1/inference"
    assert client.deployment_name == "deployment"
    assert client.endpoint_manager.target == target
    assert client.endpoint_manager.headers == {"Authorization": "Bearer setting-key"}
    full_target = target + "?api-version=2026-01-01"
    deployment_name = " \toverride\x00\r\n\x7f "
    full = toolkit.clients.CxrReportGenPremiumClient(
        full_target,
        object(),
        {"max_tokens": 32},
        {"engine": "pydicom"},
        {"min_max": (0, 100)},
        {"resize_size": (8, 8)},
        {"retries": 2},
        deployment_name=deployment_name,
        api_key="override-key",
    )
    assert full.endpoint_manager.target == full_target
    assert full.deployment_name == deployment_name
    assert full.endpoint_manager.headers == {"Authorization": "Bearer override-key"}
    assert full.params == {"max_tokens": 32}
    assert full.image_reader.engine == "pydicom"
    assert full.image_preprocessor.min_max == (0, 100)
    assert full.image_preprocessor.resize_size == (8, 8)
    with pytest.raises(ValueError, match="full inference URL"):
        toolkit.clients.CxrReportGenClient(ROOT, api_key="key")


@pytest.mark.parametrize("root", [ROOT, ROOT + "/"])
def test_foundry_root_completion_preserves_query_and_fragment(toolkit, root):
    manager = toolkit.managers.ConnectionManager.from_endpoint(
        root + "?api-version=2026-01-01#section",
        api_key="key",
        api_path="/providers/microsoft/v2/embed",
    )
    assert manager.target == (
        ROOT + "/providers/microsoft/v2/embed?api-version=2026-01-01#section"
    )


def test_premium_deployment_defaults_and_overrides(toolkit):
    client_class = toolkit.clients.MedImageInsightPremiumClient
    default_deployment = client_class.DEFAULT_DEPLOYMENT_NAME
    kwargs = {"endpoint_name": ROOT, "api_key": "test-key"}
    assert client_class(**kwargs).deployment_name == default_deployment
    toolkit.settings._constants[client_class.DEPLOYMENT_NAME_SETTING] = ""
    assert client_class(**kwargs).deployment_name == default_deployment
    toolkit.settings._constants[client_class.DEPLOYMENT_NAME_SETTING] = "configured"
    assert client_class(**kwargs).deployment_name == "configured"
    assert (
        client_class(**kwargs, deployment_name="explicit").deployment_name == "explicit"
    )
    with pytest.raises(ValueError, match="DEPLOYMENT_NAME"):
        client_class(**kwargs, deployment_name="")


@pytest.fixture
def ml_client(toolkit, monkeypatch):
    client = Mock()
    client.online_endpoints = Mock(spec_set=["get", "get_keys"])
    client.online_endpoints.get.return_value = SimpleNamespace(
        scoring_uri=AML, auth_mode="key"
    )
    client.online_endpoints.get_keys.return_value = SimpleNamespace(
        primary_key="aml-key"
    )
    constructor = Mock(return_value=client)
    constructor.from_config.return_value = client
    monkeypatch.setattr(toolkit.managers, "MLClient", constructor)
    return constructor, client


def test_aml_id_looks_up_target_and_key_with_user_credential(
    toolkit, monkeypatch, ml_client
):
    constructor, management = ml_client
    monkeypatch.setenv("AZUREML_RUN_ID", "synthetic-run")
    monkeypatch.setenv("AZUREML_SERVICE_ENDPOINT", "https://component.invalid")
    toolkit.settings._constants["MI2_MODEL_API_KEY"] = ""
    credential = object()
    manager = toolkit.clients.MedImageInsightClient(ARM, credential).endpoint_manager
    constructor.assert_called_once_with(
        credential=credential,
        subscription_id="sub",
        resource_group_name="rg",
        workspace_name="ws",
    )
    management.online_endpoints.get.assert_called_once_with(name="endpoint")
    assert manager.target == AML
    assert manager.headers == {"Authorization": "Bearer aml-key"}
    with pytest.raises(ValueError, match="API key"):
        toolkit.clients.MedImageInsightClient(ARM, credential, api_key="")
    management.online_endpoints.get_keys.assert_called_once_with(name="endpoint")
    management.online_endpoints.get.return_value.auth_mode = "aad_token"
    with pytest.raises(ValueError, match="API-key scoring"):
        toolkit.clients.MedImageInsightClient(ARM, credential)


def test_aml_local_name_completes_lookup_with_default_credential(
    toolkit, monkeypatch, ml_client
):
    constructor, management = ml_client
    monkeypatch.setenv("AZUREML_RUN_ID", "synthetic-run")
    credential = object()
    default = Mock(return_value=credential)
    monkeypatch.setattr(toolkit.identity, "DefaultAzureCredential", default)
    monkeypatch.setattr(toolkit.settings, "DISABLE_MANAGED_IDENTITY", True)
    client = toolkit.clients.MedImageInsightClient("existing-name")
    default.assert_called_once_with(exclude_managed_identity_credential=True)
    constructor.from_config.assert_called_once_with(credential)
    management.online_endpoints.get.assert_called_once_with(name="existing-name")
    management.online_endpoints.get_keys.assert_called_once_with(name="existing-name")
    assert client.endpoint_manager.target == AML
    assert client.endpoint_manager.headers == {"Authorization": "Bearer aml-key"}


def test_mip_forwards_options_to_shared_base(toolkit, monkeypatch):
    retry_client = Mock(wraps=toolkit.base.RetryClient)
    monkeypatch.setattr(toolkit.base, "RetryClient", retry_client)
    client = toolkit.clients.MedImageParseClient(
        AML,
        object(),
        "pydicom",
        "ct-lung",
        {"option": 1},
        {"min_max": (0, 100)},
        {"retries": 2},
        api_key="direct-key",
    )
    assert client.create_payload()["params"] == {"option": 1}
    assert client.image_reader.engine == "pydicom"
    assert client.image_preprocessor.min_max == [-1000, 1000]
    assert client.image_preprocessor.resize_size == 1024
    assert client.endpoint_manager.headers == {"Authorization": "Bearer direct-key"}
    retry_client.assert_called_once_with(
        retry_params={"retries": 2}, logger=client.logger
    )


def test_aml_url_preserves_positional_options_without_management_setup(toolkit):
    client = toolkit.clients.MedImageInsightClient(
        AML,
        object(),
        {"option": 1},
        {"engine": "pydicom"},
        {"min_max": (0, 100)},
        {"resize_size": (8, 8)},
        {"retries": 2},
        api_key="direct-key",
    )
    assert client.params == {"option": 1}
    assert client.image_reader.engine == "pydicom"
    assert client.image_preprocessor.resize_size == (8, 8)
    assert client.image_preprocessor.min_max == (0, 100)
    assert "direct-key" not in repr(client.endpoint_manager)
    client.retry_client.submit_payload = Mock(return_value=[])
    assert client.submit(text_list=["text"]) == []
    client.retry_client.submit_payload.assert_called_once_with(
        client.create_payload(text_list=["text"]),
        target=AML,
        headers={"Authorization": "Bearer direct-key"},
    )
