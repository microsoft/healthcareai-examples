# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from unittest.mock import Mock

import pytest


ROOT = "https://account.services.ai.azure.com"
AML = "https://endpoint.region.inference.ml.azure.com/score"


def test_factory_endpoint_settings_exist(toolkit):
    from healthcareai_toolkit.clients.medimage import factory

    for variants in factory._CLIENTS.values():
        for client_class in filter(None, variants.values()):
            assert client_class.ENDPOINT_NAME_SETTING in toolkit.settings.keys()


@pytest.fixture
def factory_classes(toolkit, monkeypatch):
    from healthcareai_toolkit.clients.medimage import factory

    regular = Mock(ENDPOINT_NAME_SETTING="CUSTOM_REGULAR")
    premium = Mock(ENDPOINT_NAME_SETTING="UNRELATED_PREMIUM")
    monkeypatch.setattr(
        factory, "_CLIENTS", {"mi2": {"opensource": regular, "premium": premium}}
    )
    toolkit.settings._constants.update(CUSTOM_REGULAR=None, UNRELATED_PREMIUM=None)
    return regular, premium


def test_factory_class_owned_settings_and_unchanged_kwargs(toolkit, factory_classes):
    regular, premium = factory_classes
    toolkit.settings._constants.update(CUSTOM_REGULAR=AML, UNRELATED_PREMIUM=ROOT)
    kwargs = {
        "endpoint_name": ROOT + "/custom",
        "deployment_name": "my-deployment",
        "credential": object(),
        "api_key": "test-key",
        "arbitrary_option": object(),
    }
    assert toolkit.clients.get_medimage_client("mi2", **kwargs) is premium.return_value
    premium.assert_called_once_with(**kwargs)
    regular.assert_not_called()


@pytest.mark.parametrize(
    "setting,index", [("CUSTOM_REGULAR", 0), ("UNRELATED_PREMIUM", 1)]
)
def test_auto_uses_sole_configured_class(toolkit, factory_classes, setting, index):
    toolkit.settings._constants[setting] = ROOT
    assert (
        toolkit.clients.get_medimage_client("mi2")
        is factory_classes[index].return_value
    )


def test_auto_requires_settings_even_with_explicit_endpoint(toolkit, factory_classes):
    with pytest.raises(
        ValueError, match="You must set UNRELATED_PREMIUM or CUSTOM_REGULAR"
    ):
        toolkit.clients.get_medimage_client("mi2", endpoint_name=AML)
    factory_classes[0].assert_not_called()
    factory_classes[1].assert_not_called()


def test_model_without_premium_uses_opensource_only(
    toolkit, monkeypatch, factory_classes
):
    from healthcareai_toolkit.clients.medimage import factory

    monkeypatch.setitem(factory._CLIENTS["mi2"], "premium", None)
    with pytest.raises(ValueError, match="^You must set CUSTOM_REGULAR\\.$"):
        toolkit.clients.get_medimage_client("mi2")
    with pytest.raises(
        ValueError, match="^model 'mi2' with variant 'premium' not supported$"
    ):
        toolkit.clients.get_medimage_client("mi2", "premium")
    toolkit.settings._constants["CUSTOM_REGULAR"] = ROOT
    assert toolkit.clients.get_medimage_client("mi2") is factory_classes[0].return_value


def test_explicit_variant_uses_kwargs_without_settings(toolkit, monkeypatch):
    monkeypatch.setattr(toolkit.settings, "get", toolkit.forbidden)
    deployment_name = " \tdeployment\x00\r\n\x7f "
    premium = toolkit.clients.get_medimage_client(
        "mi2",
        "premium",
        endpoint_name=AML,
        api_key="key",
        deployment_name=deployment_name,
    )
    assert premium.create_payload(text_list=["text"]) == {
        "model": deployment_name,
        "texts": ["text"],
    }
    opensource = toolkit.clients.get_medimage_client(
        "cxrreportgen", "opensource", endpoint_name=ROOT + "/score", api_key="key"
    )
    assert opensource.endpoint_manager.target == ROOT + "/score"


def test_invalid_preferred_class_does_not_fallback_but_explicit_opensource_works(
    toolkit,
):
    toolkit.settings._constants.update(
        MI2_MODEL_ENDPOINT=AML,
        MI2_MODEL_API_KEY="regular-key",
        MI2_PREMIUM_ENDPOINT=ROOT,
        MI2_PREMIUM_API_KEY="",
        MI2_PREMIUM_DEPLOYMENT_NAME="deployment",
    )
    with pytest.raises(ValueError, match="API key"):
        toolkit.clients.get_medimage_client("mi2")
    opensource = toolkit.clients.get_medimage_client("mi2", "opensource")
    assert opensource.endpoint_manager.headers == {
        "Authorization": "Bearer regular-key"
    }


def test_factory_rejects_unknown_model_and_variant(toolkit):
    with pytest.raises(ValueError, match="^model not supported$"):
        toolkit.clients.get_medimage_client("unknown")
    with pytest.raises(ValueError, match="variant"):
        toolkit.clients.get_medimage_client("mi2", "auto")
    with pytest.raises(ValueError, match="variant"):
        toolkit.clients.get_medimage_client("mi2", "regular")
