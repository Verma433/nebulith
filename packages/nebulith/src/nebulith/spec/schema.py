from typing import Any, override

from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core import core_schema

from nebulith.spec.job import API_VERSION, TrainingJob

JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
SECTION_SCHEMAS = frozenset({"model", "model-fields", "definition-ref", "definitions"})


class _SpecSchema(GenerateJsonSchema):
    """Publishes factory defaults of unions and collections, so editors can show them."""

    @override
    def default_schema(self, schema: core_schema.WithDefaultSchema) -> JsonSchemaValue:
        factory = schema.get("default_factory")
        takes_data = schema.get("default_factory_takes_data", False)
        if factory is None or takes_data or schema["schema"]["type"] in SECTION_SCHEMAS:
            return super().default_schema(schema)
        resolved: dict[str, Any] = {k: v for k, v in schema.items() if k != "default_factory"}
        resolved["default"] = factory()  # type: ignore[call-arg]
        return super().default_schema(resolved)  # type: ignore[arg-type]


def job_spec_schema() -> dict[str, Any]:
    schema = TrainingJob.model_json_schema(
        by_alias=True, mode="validation", schema_generator=_SpecSchema
    )
    return {
        "$schema": JSON_SCHEMA_DIALECT,
        "$id": f"urn:{API_VERSION.replace('/', ':')}:training-job",
        **schema,
    }
