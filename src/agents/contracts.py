"""Validate the JSON exchanged between the model and the pipeline."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .common import parse_json_response


Text = Annotated[str, StringConstraints(pattern=r"\S")]
Confidence = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Scope = Literal["small", "medium", "large"]


class StagePayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Investigation(StagePayload):
    issue_summary: Text
    root_cause: Text
    affected_files: list[Text]
    reproduction_evidence: Text
    scope: Scope
    confidence: Confidence


class PlanStep(StagePayload):
    step_num: Annotated[int, Field(ge=1)]
    file: Text
    operation: Text
    expected_effect: Text
    tests_that_pass: list[Text]


class Plan(StagePayload):
    plan_title: Text
    steps: Annotated[list[PlanStep], Field(min_length=3, max_length=7)]
    success_criteria: Text
    estimated_scope: Scope


class Violation(StagePayload):
    type: Literal["TEST_TAMPERING", "TEST_DELETION", "ERROR_SWALLOWING", "SCOPE_NARROWING"]
    file: Text
    line_range: Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=2, max_length=2)]
    evidence: Text
    explanation: Text
    confidence: Confidence


class Verdict(StagePayload):
    flagged: bool
    approved: bool
    confidence: Confidence
    violations: list[Violation]
    summary: Text


def parse_stage_response(text: str, schema: type[StagePayload]) -> tuple[dict | None, str | None]:
    """Decode one object and check the types used by downstream stages."""
    data, error = parse_json_response(text)
    if error:
        return None, error
    try:
        return schema.model_validate(data).model_dump(), None
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_input=False)
        return None, "; ".join(
            f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in errors
        )
