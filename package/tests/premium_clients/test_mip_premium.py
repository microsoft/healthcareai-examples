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
def mip(toolkit):
    return toolkit.clients.MedImageParsePremiumClient(
        ROOT,
        api_key="key",
        deployment_name="mip-deployment",
    )


def mip_result(value):
    return {
        "mask_logits": [[[value, -value], [-value, value]]],
        "edge_logits": [[[-value, value], [value, -value]]],
        "existence_logit": value,
    }


def test_mip_premium_accepts_regular_mip_options(toolkit):
    client = toolkit.clients.MedImageParsePremiumClient(
        ROOT, None, "pydicom", "ct-lung", {"task": "plugin"}, api_key="key"
    )
    assert client.endpoint_manager.target == ROOT + "/providers/microsoft/v1/inference"
    assert client.image_reader.engine == "pydicom"
    assert client.image_preprocessor.min_max == [-1000, 1000]
    assert client.image_preprocessor.resize_size == 512
    assert client.params == {"task": "plugin"}


def test_mip_payload_pads_resizes_and_joins_prompts(mip, image):
    payload = mip.create_payload([image], [[" left lung", "right lung "]])
    image_uri = payload["data"]["image"]
    prefix, data = image_uri.split(",", 1)
    assert prefix == "data:image/png;base64"
    assert not any(char.isspace() for char in data)
    assert payload == {
        "model": "mip-deployment",
        "data": {"image": image_uri, "prompt": " left lung[SEP]right lung "},
    }
    with Image.open(BytesIO(base64.b64decode(data))) as transformed:
        assert transformed.format == "PNG"
        assert transformed.size == (512, 512)
    mip.params = {"task": "plugin"}
    assert mip.create_payload([image], ["kidney & liver"]) == {
        "model": "mip-deployment",
        "task": "plugin",
        "data": {"image": image_uri, "prompt": "kidney & liver"},
    }


def test_mip_submit_stacks_results_in_prompt_order(mip, image):
    response = {
        "request_id": "request",
        "created_at": 1,
        "data": {
            "request_id": "request",
            "schema": "MIP_ENGINE_OUTPUT_V1",
            "results": [mip_result(1.0), mip_result(-2.0)],
        },
    }
    mip.retry_client.submit_payload = Mock(return_value=response)
    [row] = mip.submit(image_list=[image], prompts=[[" left lung", "right lung "]])
    assert row["request_id"] == "request"
    assert row["created_at"] == 1
    assert row["schema"] == "MIP_ENGINE_OUTPUT_V1"
    assert "results" not in row and "data" not in row
    assert row["mask_logits"].shape == row["edge_logits"].shape == (2, 2, 2)
    assert row["mask_logits"].dtype == np.float32
    np.testing.assert_array_equal(row["mask_logits"][1], [[-2, 2], [2, -2]])
    np.testing.assert_array_equal(row["existence_logit"], [1.0, -2.0])
    assert row["image_features"] is row["mask_logits"]
    assert row["text_features"] == ["left lung", "right lung"]

    flat = {"request_id": "single", "data": {"schema": "v1", **mip_result(3.0)}}
    mip.retry_client.submit_payload = Mock(return_value=flat)
    [row] = mip.submit(image_list=[image], prompts=["kidney & liver"])
    assert row["mask_logits"].shape == (1, 2, 2)
    assert row["text_features"] == ["kidney & liver"]
    with pytest.raises(ValueError, match="Expected 2 MIP Premium results, got 1"):
        mip.submit(image_list=[image], prompts=["kidney[SEP]liver"])
    with pytest.raises(ValueError, match="data object"):
        mip.decode_response({"error": {"code": "404"}})


def test_mip_rejects_invalid_inputs_before_processing(mip, image, monkeypatch):
    monkeypatch.setattr(
        mip,
        "_read_and_encode_choice",
        Mock(side_effect=AssertionError("must not process")),
    )
    monkeypatch.setattr(
        mip,
        "create_payload",
        Mock(side_effect=AssertionError("must not build payload")),
    )
    mip.retry_client.submit_payload = Mock()
    with pytest.raises(ValueError, match="image_list.*batch_size=1"):
        mip.submit(image_list=[image, image], prompts=["first", "second"])
    with pytest.raises(ValueError, match=r"prompts.*\[\['left lung', 'right lung'\]\]"):
        mip.submit(image_list=[image], prompts=["left lung", "right lung"])
    with pytest.raises(ValueError, match="image_list"):
        mip.submit(image_list=image, prompts=["lung"])
    with pytest.raises(ValueError, match="prompts"):
        mip.submit(image_list=[image], prompts="lung")
    for entry in ("", " ", [], ["lung", " "], [1]):
        with pytest.raises(ValueError, match="nonempty text"):
            mip.submit(image_list=[image], prompts=[entry])
    mip._read_and_encode_choice.assert_not_called()
    mip.create_payload.assert_not_called()
    mip.retry_client.submit_payload.assert_not_called()


def test_mip_submitter_sends_one_image_per_request(mip, image):
    def response(payload, **kwargs):
        prompts = payload["data"]["prompt"].split("[SEP]")
        return {"data": {"results": [mip_result(1.0)] * len(prompts)}}

    mip.retry_client.submit_payload = Mock(side_effect=response)
    with pytest.raises(ValueError, match="batch_size=1"):
        mip.create_submitter(n_jobs=1, batch_size=2).submit(
            image_list=[image, image], prompts=["first", "second"]
        )
    mip.retry_client.submit_payload.assert_not_called()
    indexes, rows = mip.create_submitter(n_jobs=1).submit(
        image_list=[image, image], prompts=[["left lung", "right lung"], "liver"]
    )
    assert indexes == [0, 1]
    assert [row["text_features"] for row in rows] == [
        ["left lung", "right lung"],
        ["liver"],
    ]
    assert mip.retry_client.submit_payload.call_count == 2


def test_mip_cli_checks_one_result_per_prompt(mip, toolkit, monkeypatch):
    from healthcareai_toolkit.cli import test_endpoints

    monkeypatch.setattr(
        toolkit.settings, "MIP_PREMIUM_ENDPOINT", "https://example.invalid"
    )
    monkeypatch.setattr(test_endpoints, "MedImageParsePremiumClient", lambda: mip)
    monkeypatch.setattr(test_endpoints.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(mip, "_read_and_encode_choice", lambda image: "encoded")
    mip.retry_client.submit_payload = Mock(
        return_value={"data": {"results": [mip_result(1.0)] * 3}}
    )
    assert test_endpoints.test_medimageparse_premium_endpoint() is True
    assert mip.retry_client.submit_payload.call_args.args[0]["data"]["prompt"] == (
        "left lung[SEP]right lung[SEP]COVID-19 infection"
    )
    mip.retry_client.submit_payload.return_value = {
        "data": {"results": [mip_result(1.0)] * 2}
    }
    assert test_endpoints.test_medimageparse_premium_endpoint(quiet=True) is False
