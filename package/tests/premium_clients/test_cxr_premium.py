# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import base64
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image


ROOT = "https://account.services.ai.azure.com"


@pytest.fixture
def cxr(toolkit):
    return toolkit.clients.CxrReportGenPremiumClient(
        ROOT,
        api_key="key",
        deployment_name="cxr-deployment",
    )


def test_cxr_minimal_prior_payload_and_decode(cxr, image, toolkit, monkeypatch):
    monkeypatch.setitem(
        toolkit.clients.CxrReportGenClient.default_normalization,
        "percentiles",
        (0.1, 0.9),
    )
    assert cxr.default_normalization == {"percentiles": (0.01, 0.99)}
    minimal = cxr.create_payload(image)
    encoded = minimal["current_image"]
    assert minimal == {"model": "cxr-deployment", "current_image": encoded}
    assert not encoded.startswith("data:")
    with Image.open(BytesIO(base64.b64decode(encoded))) as result:
        assert result.format == "PNG"
        assert result.size == (24, 16)
        assert np.asarray(result).max() > np.asarray(result).min()
    cxr.params = {
        "max_tokens": 512,
        "temperature": 0.2,
        "text_normalize_strip": "prior",
    }
    payload = cxr.create_payload(
        frontal_image=image,
        indication="Cough",
        technique="AP frontal",
        comparison="Prior study",
        prior_image=image,
        prior_report="Prior findings",
    )
    assert payload == {
        **minimal,
        "indication": "Cough",
        "technique": "AP frontal",
        "comparison": "Prior study",
        "prior_image": encoded,
        "prior_report": "Prior findings",
        **cxr.params,
    }
    response = {
        "findings": "Draft findings",
        "model": "served-model",
        "usage": {"total_tokens": 12},
    }
    assert cxr.decode_response(response) == [{**response, "output": "Draft findings"}]
    cxr.retry_client.submit_payload = Mock(return_value=response)
    assert cxr.submit(
        frontal_image=image, prior_image=image, prior_report=("Prior findings",)
    ) == [{**response, "output": "Draft findings"}]
    submitted = cxr.retry_client.submit_payload.call_args.args[0]
    assert submitted["current_image"] == encoded
    assert submitted["prior_image"] == encoded
    assert submitted["prior_report"] == "Prior findings"


def test_cxr_rejects_multiple_studies_and_unsupported_context(cxr, image, monkeypatch):
    monkeypatch.setattr(
        cxr,
        "_read_and_encode_choice",
        Mock(side_effect=AssertionError("must not process")),
    )
    monkeypatch.setattr(
        cxr,
        "create_payload",
        Mock(side_effect=AssertionError("must not build payload")),
    )
    cxr.retry_client.submit_payload = Mock()
    with pytest.raises(ValueError, match="one study"):
        cxr.submit(frontal_image=[image, image])
    with pytest.raises(ValueError, match="indication.*one study"):
        cxr.submit(frontal_image=image, indication=["first", "second"])
    with pytest.raises(ValueError, match="prior_image.*one study"):
        cxr.submit(
            frontal_image=image,
            prior_image=[image, image],
            prior_report=["first", "second"],
        )
    with pytest.raises(ValueError, match="frontal_image is required"):
        cxr.submit()
    with pytest.raises(ValueError, match="together"):
        cxr.submit(frontal_image=image, prior_image=image)
    with pytest.raises(ValueError, match="lateral_image"):
        cxr.submit(frontal_image=image, lateral_image=image)
    with pytest.raises(ValueError, match="indication"):
        cxr.submit(frontal_image=image, indication="")
    cxr.params = {"model": "override"}
    with pytest.raises(ValueError, match="params"):
        cxr.submit(frontal_image=image)
    cxr.create_payload.assert_not_called()
    cxr._read_and_encode_choice.assert_not_called()
    cxr.retry_client.submit_payload.assert_not_called()


def test_cxr_submitter_sends_singletons_and_rejects_larger_batches(cxr, image):
    cxr.retry_client.submit_payload = Mock()
    with pytest.raises(ValueError, match="batch_size=1"):
        cxr.create_submitter(n_jobs=1, batch_size=2).submit(
            frontal_image=[image, image]
        )
    cxr.retry_client.submit_payload.assert_not_called()

    def response(payload, **kwargs):
        assert isinstance(payload["current_image"], str)
        assert "input_data" not in payload
        return {"findings": payload["indication"], "model": "served-model", "usage": {}}

    cxr.retry_client.submit_payload = Mock(side_effect=response)
    indexes, rows = cxr.create_submitter(n_jobs=1).submit(
        frontal_image=[image, image],
        indication=["first", "second"],
        prior_image=[None, image],
        prior_report=[None, "prior findings"],
    )
    assert indexes == [0, 1]
    assert [row["output"] for row in rows] == ["first", "second"]
    assert cxr.retry_client.submit_payload.call_count == 2
    payloads = [call.args[0] for call in cxr.retry_client.submit_payload.call_args_list]
    assert "prior_image" not in payloads[0]
    assert "prior_report" not in payloads[0]
    assert "prior_image" in payloads[1]
    assert payloads[1]["prior_report"] == "prior findings"


def test_regular_cxr_keeps_original_scoring_schema(toolkit, image):
    endpoint = "https://account.services.ai.azure.com/score"
    cxr = toolkit.clients.CxrReportGenClient(endpoint, api_key="test-key")
    payload = cxr.create_payload(image, "", "")
    assert payload["input_data"]["columns"] == [
        "frontal_image",
        "indication",
        "technique",
        "comparison",
    ]
    assert payload["input_data"]["data"][0][1:] == ["", "", "None"]
    assert payload["params"] == {}
    assert cxr.decode_response([{"output": '["findings"]'}]) == [
        {"output": ["findings"]}
    ]
    cxr.retry_client.submit_payload = Mock(return_value=[{"output": '["findings"]'}])
    assert cxr.submit(frontal_image=image, indication="", technique="") == [
        {"output": ["findings"]}
    ]
    assert cxr.retry_client.submit_payload.call_args.args[0] == payload
