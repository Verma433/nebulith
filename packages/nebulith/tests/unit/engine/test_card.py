from datetime import UTC, datetime

from nebulith.engine.card import CardFacts, final_metrics, model_card
from nebulith.protocol import Provenance
from nebulith.protocol.provenance import DatasetDigest, ModelProvenance, SoftwareVersions
from nebulith.spec import TrainingJob, with_changes


def _provenance() -> Provenance:
    return Provenance(
        recorded_at=datetime.now(UTC),
        spec_sha256="0" * 64,
        seed=42,
        data_seed=42,
        full_determinism=False,
        datasets=[
            DatasetDigest(
                split="train", index=0, path="/data/train.jsonl", format="jsonl", sha256="ab" * 32
            )
        ],
        model=ModelProvenance(source="hf", name="meta-llama/Llama-3.1-8B", commit="c0ffee"),
        software=SoftwareVersions(nebulith="0.3.0", python="3.12", platform="linux"),
    )


def test_final_metrics_keep_the_last_value_of_each_headline_metric() -> None:
    history = [{"loss": 2.0, "step": 1}, {"loss": 1.5, "eval_loss": 1.7}, {"train_loss": 1.6}]
    assert final_metrics(history) == {"loss": 1.5, "eval_loss": 1.7, "train_loss": 1.6}


def test_the_card_describes_base_data_configuration_results_and_license(job: TrainingJob) -> None:
    licensed = with_changes(job, {"output.license": "apache-2.0", "metadata.tags": ["support"]})
    facts = CardFacts(
        kind="adapter",
        provenance=_provenance(),
        metrics={"eval_loss": 1.2, "eval_qa_exact_match": 0.75},
        train_rows=1200,
    )

    card = model_card(licensed, facts)

    assert card.startswith("---\nbase_model: ")
    assert "library_name: peft" in card
    assert "license: apache-2.0" in card
    assert "  - support" in card
    assert "at revision `c0ffee`" in card
    assert "| train.jsonl | jsonl | `" + "ab" * 32 + "` |" in card
    assert "1,200 training examples." in card
    assert "| eval_qa_exact_match | 0.75 |" in card
    assert "Released under `apache-2.0`." in card


def test_without_a_license_the_card_points_to_the_base_model(job: TrainingJob) -> None:
    card = model_card(job, CardFacts(kind="model"))

    assert "license:" not in card.split("---")[1]
    assert "the base model's license applies" in card
    assert "## Results" not in card


def test_media_models_load_with_their_auto_class_and_processor(job: TrainingJob) -> None:
    facts = CardFacts(kind="merged", provenance=_provenance(), metrics={}, train_rows=4)
    audio = with_changes(job, {"model.architecture": "multimodal", "data.schema": "chat"})
    speech = with_changes(job, {"model.architecture": "speech", "data.schema": "transcription"})

    audio_card, speech_card = model_card(audio, facts), model_card(speech, facts)

    assert "AutoModelForMultimodalLM.from_pretrained" in audio_card
    assert "AutoModelForSpeechSeq2Seq.from_pretrained" in speech_card
    assert "AutoProcessor.from_pretrained" in speech_card
