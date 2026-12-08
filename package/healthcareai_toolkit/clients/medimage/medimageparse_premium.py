# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import numpy as np

from healthcareai_toolkit import settings

from .medimageparse import MedImageParseClient

PROMPT_SEPARATOR = "[SEP]"


class MedImageParsePremiumClient(MedImageParseClient):
    """Segment one 2D image with one or more text prompts per request.

    Uses the regular image_list/prompts argument names, constructor options, and
    special normalizations. Each argument takes one entry in a list or tuple, so
    the shared ParallelSubmitter needs batch_size=1. A prompt entry is a string
    sent unchanged or a list of prompts joined with [SEP]; "&" is prompt text,
    not a separator. Images are padded to square, resized to the 512 x 512
    service input, and sent as a PNG data URI. params pass through to the
    request for service validation.
    Returns [{request_id, created_at, schema, ..., mask_logits, edge_logits,
    existence_logit, image_features, text_features}]. Per-prompt results are
    stacked in prompt order: mask_logits and edge_logits are (n, 128, 128) and
    existence_logit is (n,). image_features aliases mask_logits (logit > 0 is
    foreground); text_features lists the prompts. The client does not threshold,
    gate on existence, or resize the logits.
    """

    ENDPOINT_NAME_SETTING = "MIP_PREMIUM_ENDPOINT"
    API_KEY_SETTING = "MIP_PREMIUM_API_KEY"
    DEPLOYMENT_NAME_SETTING = "MIP_PREMIUM_DEPLOYMENT_NAME"
    DEFAULT_DEPLOYMENT_NAME = "MedImageParse-Premium"
    API_PATH = "/providers/microsoft/v1/inference"
    default_normalization = {"percentiles": (0.005, 0.995)}
    default_transform = {"pad_to_square": True, "resize_size": 512}

    def __init__(self, *args, deployment_name=None, **kwargs):
        if deployment_name is None:
            deployment_name = (
                settings.get(self.DEPLOYMENT_NAME_SETTING)
                or self.DEFAULT_DEPLOYMENT_NAME
            )
        if deployment_name is None or deployment_name == "":
            raise ValueError(
                f"Set {self.DEPLOYMENT_NAME_SETTING} or pass deployment_name."
            )
        self.deployment_name = deployment_name
        super().__init__(*args, **kwargs)

    def _validate_kwargs(self, image_list=None, prompts=None):
        for name, value in (("image_list", image_list), ("prompts", prompts)):
            if not isinstance(value, (list, tuple)) or len(value) != 1:
                raise ValueError(
                    f"{name}: MIP Premium accepts one image and one prompt entry per "
                    "request; use batch_size=1. For several targets, pass one entry "
                    "such as prompts=[['left lung', 'right lung']]."
                )
        prompt = prompts[0]
        parts = [prompt] if isinstance(prompt, str) else prompt
        if (
            not isinstance(parts, (list, tuple))
            or not parts
            or any(not isinstance(part, str) or not part.strip() for part in parts)
        ):
            raise ValueError(
                "prompts: the entry must be nonempty text or a list of nonempty text."
            )

    def create_payload(self, image_list, prompts):
        prompt = prompts[0]
        if not isinstance(prompt, str):
            prompt = PROMPT_SEPARATOR.join(prompt)
        encoded = "".join(self._read_and_encode_choice(image_list[0]).split())
        return {
            "model": self.deployment_name,
            **self.params,
            "data": {"image": f"data:image/png;base64,{encoded}", "prompt": prompt},
        }

    def submit(self, image_list=None, prompts=None):
        """Submit one image and prompt entry; label results with the sent prompts."""
        self._validate_kwargs(image_list=image_list, prompts=prompts)
        payload = self.create_payload(image_list=image_list, prompts=prompts)
        response = self._submit_payload(payload)
        sent_prompts = [
            part.strip() for part in payload["data"]["prompt"].split(PROMPT_SEPARATOR)
        ]
        return self.decode_response(response, prompts=sent_prompts)

    def decode_response(self, response, prompts=None):
        data = response.get("data") if isinstance(response, dict) else None
        if not isinstance(data, dict):
            raise ValueError("Expected a data object in the MIP Premium response.")
        results = data.get("results", [data])
        if prompts is not None and len(results) != len(prompts):
            raise ValueError(
                f"Expected {len(prompts)} MIP Premium results, got {len(results)}."
            )
        result_keys = {"results", "mask_logits", "edge_logits", "existence_logit"}
        row = {
            **{key: value for key, value in response.items() if key != "data"},
            **{key: value for key, value in data.items() if key not in result_keys},
        }
        for key in ("mask_logits", "edge_logits"):
            row[key] = np.stack(
                [
                    np.squeeze(np.asarray(result[key], dtype=np.float32), axis=0)
                    for result in results
                ]
            )
        row["existence_logit"] = np.asarray(
            [result["existence_logit"] for result in results], dtype=np.float32
        )
        row["image_features"] = row["mask_logits"]
        if prompts is not None:
            row["text_features"] = list(prompts)
        return [row]
